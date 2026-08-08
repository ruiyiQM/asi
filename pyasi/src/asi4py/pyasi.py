from ctypes import cdll, CDLL, RTLD_GLOBAL
from ctypes import POINTER, byref, c_int, c_int64, c_int32, c_bool, c_char_p, c_double, c_void_p, CFUNCTYPE, py_object, cast, byref, Structure
import ctypes

'''
CDLL(MPI.__file__, mode=RTLD_GLOBAL) is a workaround for a few MPICH bugs, including 
the bug with non-working MPI_IN_PLACE and 2-stage ELPA solver
https://bitbucket.org/mpi4py/mpi4py/issues/162/mpi4py-initialization-breaks-fortran
https://lists.mpich.org/pipermail/discuss/2020-July/006018.html
'''
from mpi4py import MPI
CDLL(MPI.__file__, mode=RTLD_GLOBAL)

import numpy as np
from numpy.ctypeslib import ndpointer

import sys
from pathlib import Path
import os, shutil
from ase import units
try:
  from scalapack4py import ScaLAPACK4py
except ImportError:
  # Serial ASI providers exchange contiguous matrices and do not require
  # ScaLAPACK. Distributed BLACS descriptors remain unsupported without it.
  ScaLAPACK4py = None

try:
  libdl = cdll.LoadLibrary('libdl.so')
except OSError:
  try:
    libdl = cdll.LoadLibrary('libdl.dylib')
  except OSError:
    libdl = None

class ASI_matrix_descr(Structure):
  _fields_ = [("matrix_type", c_int), ("storage_type", c_int)]

legacy_dmhs_callback = CFUNCTYPE(None, c_void_p, c_int, c_int, POINTER(c_int), POINTER(c_double))
legacy_set_dmhs_callback = CFUNCTYPE(c_int, c_void_p, c_int, c_int, POINTER(c_int), POINTER(c_double))
dmhs_callback = CFUNCTYPE(None, c_void_p, c_int, c_int, POINTER(c_int), POINTER(c_double), POINTER(ASI_matrix_descr))
set_dmhs_callback = CFUNCTYPE(c_int, c_void_p, c_int, c_int, POINTER(c_int), POINTER(c_double), POINTER(ASI_matrix_descr))
esp_callback = CFUNCTYPE(None, c_void_p, c_int, POINTER(c_double), POINTER(c_double), POINTER(c_double))   # void(*)(void *aux_ptr, int n, const double *coords, double *potential, double *potential_grad)

def ltriang2herm_inplace(X, uplo='L'):
  indices_func = {'L': np.triu_indices, 'U': np.tril_indices}[uplo]
  diag_shift = {'L': 1, 'U': -1}[uplo]
  indices = indices_func(X.shape[0], diag_shift)
  X[indices] = X.T[indices].conj()

def triang2herm_inplace(X, uplo='L'):
  """Backward-compatible name used by EmbASI callback modules."""
  return ltriang2herm_inplace(X, uplo)

def triang_packed2full_hermit(data, n, is_real, uplo):
  n_triang = n * (n + 1) // 2
  if is_real:
    packed = np.ctypeslib.as_array(data, shape=(n_triang,))
  else:
    packed = np.ctypeslib.as_array(data, shape=(2 * n_triang,)).view(np.complex128)
  full = np.zeros((n, n), dtype=packed.dtype)
  index = 0
  if uplo == 'L':
    for column in range(n):
      for row in range(column, n):
        full[row, column] = packed[index]
        index += 1
  elif uplo == 'U':
    for column in range(n):
      for row in range(column + 1):
        full[row, column] = packed[index]
        index += 1
  else:
    raise ValueError(f"Unsupported triangular storage selector {uplo}")
  if uplo == 'L':
    i_upper = np.triu_indices(n, 1)
    full[i_upper] = full.T[i_upper].conj()
  else:
    i_lower = np.tril_indices(n, -1)
    full[i_lower] = full.T[i_lower].conj()
  return full

def matrix_asi_to_numpy(asi, descr, data, matrix_descr_ptr):
  """Convert an ASI matrix callback payload to a NumPy matrix.

  ASI 1.3 added a matrix descriptor and packed triangular storage.  Legacy
  ASI 1.0/1.2 libraries use a dense five-argument callback; callers pass a
  ``None`` descriptor in that case and the dense ScaLAPACK path is retained.
  """
  if matrix_descr_ptr is None or matrix_descr_ptr.contents.storage_type == 0:
    if asi.scalapack is not None:
      return asi.scalapack.gather_numpy(descr, data, asi.matrix_shape)
    if bool(descr):
      raise RuntimeError("A BLACS matrix descriptor requires a ScaLAPACK-enabled ASI library")
    size = asi.n_basis * asi.n_basis
    if asi.is_hamiltonian_real:
      array = np.ctypeslib.as_array(data, shape=(size,))
    else:
      array = np.ctypeslib.as_array(data, shape=(2 * size,)).view(np.complex128)
    return array.reshape(asi.matrix_shape, order='F')
  if matrix_descr_ptr.contents.storage_type in {1, 2}:
    uplo = {1: 'L', 2: 'U'}[matrix_descr_ptr.contents.storage_type]
    return triang_packed2full_hermit(data, asi.n_basis, asi.is_hamiltonian_real, uplo)
  raise ValueError(f"Unsupported ASI matrix storage type {matrix_descr_ptr.contents.storage_type}")

def default_saving_callback(aux, iK, iS, descr, data, matrix_descr_ptr=None):
  try:
    asi, storage_dict, cnt_dict, label = cast(aux, py_object).value
    data = matrix_asi_to_numpy(asi, descr, data, matrix_descr_ptr)
    if data is not None:
      storage_dict[(iK, iS)] = data.copy()
      if asi.implementation == "DFTB+":
        ltriang2herm_inplace(storage_dict[(iK, iS)])
    cnt_dict[(iK, iS)] = cnt_dict.get((iK, iS), 0) + 1
  except Exception as eee:
    print (f"Something happened in ASI default_saving_callback {label}: {eee}\nAborting...")
    MPI.COMM_WORLD.Abort(1)

def default_loading_callback(aux, iK, iS, descr, data, matrix_descr_ptr=None):
  try:
    asi, storage_dict, label = cast(aux, py_object).value
    if asi.scalapack is None:
      if bool(descr):
        raise RuntimeError("A BLACS matrix descriptor requires a ScaLAPACK-enabled ASI library")
      m = storage_dict[(iK, iS)]
      assert (asi.n_basis == m.shape[0]) and (asi.n_basis == m.shape[1]), \
                       f"m.shape=={m.shape} != asi.n_basis=={asi.n_basis}"
      source = np.asarray(m, dtype=asi.hamiltonian_dtype).reshape(-1, order='F')
      if np.iscomplexobj(source):
        source = source.view(np.float64)
      target = np.ctypeslib.as_array(data, shape=(source.size,))
      target[:] = source
      return 1
    m = storage_dict[(iK, iS)] if asi.scalapack.is_root(descr) else None
    assert m is None or (asi.n_basis == m.shape[0]) and (asi.n_basis == m.shape[1]), \
                     f"m.shape=={m.shape} != asi.n_basis=={asi.n_basis}"
    asi.scalapack.scatter_numpy(m, descr, data)
    return 1
  except Exception as eee:
    print (f"Something happened in ASI default_loading_callback {label}: {eee}\nAborting...")
    print ("m is None = ", m is None)
    traceback = eee.__traceback__
    while traceback:
        print(f"{traceback.tb_frame.f_code.co_filename} : {traceback.tb_lineno}")
        traceback = traceback.tb_next
    MPI.COMM_WORLD.Abort(1)

class ASIlib:
  '''
    Python wrapper for dynamically loaded library with ASI API implementation
  '''
  def __init__(self, lib_file: str, initializer, mpi_comm=None, atoms=None, work_dir='asi.temp', logfile='asi.log'):
    '''
      Constructor for ASI library wrapper. Library itself is NOT loaded here.
      
      Parameters
      ----------
        lib_file : str 
          Path to the ASI-implementing shared object library
        initializer : function 
          Function or callable object that is supposed to create input files for the library in `work_dir`
        mpi_comm : int 
          MPI communicator, if is `None`, then `mpi4py.MPI.COMM_WORLD` will be used
        atoms : ase.Atoms
          ASE Atoms object for calculations. An internal copy will be created
        work_dir : str
          Working dir for `ASI_init()`, `ASI_run()`, and `ASI_finalize()` calls
        logfile : str 
          Log file for the ASI library
    '''
    self.lib_file = Path(lib_file).resolve()
    self.initializer = initializer
    if mpi_comm is not None:
      self.mpi_comm = mpi_comm
    else:
      from mpi4py import MPI
      self.mpi_comm = MPI.COMM_WORLD
    self.atoms = atoms.copy() if atoms is not None else None
    self.work_dir = Path(work_dir).resolve()
    self.work_dir.mkdir(parents=True, exist_ok=True)
    self.logfile = logfile
    self._modern_matrix_api = False
    self._legacy_matrix_descr = ASI_matrix_descr()
    self._diabatic_state = 0
    self._n_diabatic_states = 1

  def __enter__(self):
    return self.init()

  def __exit__(self, type, value, traceback):
    #Exception handling here
    #print ("__exit__: ", type, value, traceback)
    self.close()  

  def _make_export_callback(self, callback):
    if callback in (None, 0):
      callback_type = dmhs_callback if self._modern_matrix_api else legacy_dmhs_callback
      return callback_type()
    if self._modern_matrix_api:
      return dmhs_callback(callback)

    def legacy_adapter(aux, iK, iS, descr, data):
      return callback(aux, iK, iS, descr, data, ctypes.pointer(self._legacy_matrix_descr))

    return legacy_dmhs_callback(legacy_adapter)

  def _make_set_callback(self, callback):
    if callback in (None, 0):
      callback_type = set_dmhs_callback if self._modern_matrix_api else legacy_set_dmhs_callback
      return callback_type()
    if self._modern_matrix_api:
      return set_dmhs_callback(callback)

    def legacy_adapter(aux, iK, iS, descr, data):
      return callback(aux, iK, iS, descr, data, ctypes.pointer(self._legacy_matrix_descr))

    return legacy_set_dmhs_callback(legacy_adapter)

  @staticmethod
  def _aux_ptr(aux):
    return c_void_p.from_buffer(py_object(aux))

  def init(self):
    """
      Calls `self.initializer` (see __init__ argument of the same name), 
      load the ASI-implementing shared object library using `ctypes.CDLL`, and
      calls `ASI_init()`. All of the above is performed in `self.work_dir` as a current directory.
      
       No ASI calls are should be attempted before that function call.
    """
    curdir = os.getcwd()
    try:
      os.chdir(self.work_dir)
      
      if self.mpi_comm.Get_rank() == 0:
        self.initializer(self)
    
      # Load the FHI-aims library
      # mode=RTLD_GLOBAL is necessary to get rid of the error with MKL:
      # 		`INTEL MKL ERROR: /opt/intel/oneapi/mkl/2021.4.0/lib/intel64/libmkl_avx512.so.1: undefined symbol: mkl_sparse_optimize_bsr_trsm_i8.`
      # Details: https://bugs.launchpad.net/ubuntu/+source/intel-mkl/+bug/1947626
      self.lib = CDLL(self.lib_file, mode=RTLD_GLOBAL)
      try:
        self.scalapack = None if ScaLAPACK4py is None else ScaLAPACK4py(self.lib)
      except (AttributeError, OSError):
        # A serial provider may exchange contiguous dense matrices without
        # exporting BLACS/ScaLAPACK symbols. Distributed descriptors remain a
        # hard error in the callback conversion functions above.
        self.scalapack = None
      self._modern_matrix_api = hasattr(self.lib, "ASI_get_basis_func_descr") \
          or hasattr(self.lib, "ASI_register_set_hamiltonian_callback")

      self.lib.ASI_n_atoms.restype = c_int
      self.lib.ASI_energy.restype = c_double
      self.lib.ASI_forces.restype = POINTER(c_double)
      if hasattr(self.lib, "ASI_stress"):
        self.lib.ASI_stress.restype = POINTER(c_double)
      self.lib.ASI_atomic_charges.restype = POINTER(c_double)
      self.lib.ASI_atomic_charges.argtypes  = [c_int,]
      self.lib.ASI_calc_esp.argtypes = [c_int, ndpointer(dtype=np.float64), ndpointer(dtype=np.float64), ndpointer(dtype=np.float64)]
      callback_type = dmhs_callback if self._modern_matrix_api else legacy_dmhs_callback
      set_callback_type = set_dmhs_callback if self._modern_matrix_api else legacy_set_dmhs_callback
      self.lib.ASI_register_dm_callback.argtypes = [callback_type, c_void_p]
      self.lib.ASI_register_overlap_callback.argtypes = [callback_type, c_void_p]
      self.lib.ASI_register_hamiltonian_callback.argtypes = [callback_type, c_void_p]
      if hasattr(self.lib, "ASI_register_dm_init_callback"):
        self.lib.ASI_register_dm_init_callback.argtypes = [set_callback_type, c_void_p]
      for optional_set_callback in ("ASI_register_set_overlap_callback",
                                    "ASI_register_set_hamiltonian_callback",
                                    "ASI_register_modify_hamiltonian_callback"):
        if hasattr(self.lib, optional_set_callback):
          getattr(self.lib, optional_set_callback).argtypes = [set_callback_type, c_void_p]
      self.lib.ASI_register_external_potential.argtypes = [esp_callback, c_void_p];
      self.lib.ASI_is_hamiltonian_real.restype = c_bool
      self.lib.ASI_get_basis_size.restype = c_int
      if hasattr(self.lib, "ASI_get_k_points"):
        self.lib.ASI_get_k_points.restype = POINTER(c_double)
        self.lib.ASI_get_k_points.argtypes = []
      if hasattr(self.lib, "ASI_get_basis_func_descr"):
        self.lib.ASI_get_basis_func_descr.restype = POINTER(c_int)
        self.lib.ASI_get_basis_func_descr.argtypes = [c_int,]
      if hasattr(self.lib, "ASI_is_scf_converged"):
        self.lib.ASI_is_scf_converged.restype = c_bool
        self.lib.ASI_is_scf_converged.argtypes = []
      if hasattr(self.lib, "ASI_set_diabatic_state"):
        self.lib.ASI_set_diabatic_state.restype = c_int
        self.lib.ASI_set_diabatic_state.argtypes = [c_int,]
      if hasattr(self.lib, "ASI_get_diabatic_state"):
        self.lib.ASI_get_diabatic_state.restype = c_int
        self.lib.ASI_get_diabatic_state.argtypes = []
      if hasattr(self.lib, "ASI_get_n_diabatic_states"):
        self.lib.ASI_get_n_diabatic_states.restype = c_int
        self.lib.ASI_get_n_diabatic_states.argtypes = []
      self.lib.ASI_get_nspin.restype = c_int
      self.lib.ASI_get_nkpts.restype = c_int
      self.lib.ASI_get_n_local_ks.restype = c_int
      self.lib.ASI_get_local_ks.restype = c_int
      self.lib.ASI_get_local_ks.argtypes = [ndpointer(dtype=np.int32),]
      self.lib.ASI_is_hamiltonian_real.restype = c_bool
      
      input_filename = {1:"dummy", 2:"dftb_in.hsd", 3:"INPUT"}[self.lib.ASI_flavour()]
      self.lib.ASI_init(input_filename.encode('UTF-8'), self.logfile.encode('UTF-8'), c_int(self.mpi_comm.py2f()))
      if self._diabatic_state != 0:
        self.set_diabatic_state(self._diabatic_state)
      if (self.lib.ASI_flavour() == 2):
        self.set_geometry() # DFTB+ ignores geometry from input files if used via API
      return self
    finally:
      os.chdir(curdir)
  
  def close(self):
    '''
      Calls `ASI_finalize()`. No ASI calls are should be attempted after that function call.
    '''
    if not hasattr(self, 'lib'):
      return
    curdir = os.getcwd()
    try:
      os.chdir(self.work_dir)
      self.lib.ASI_finalize()
      handle = self.lib._handle
      del self.lib
      if self.mpi_comm.Get_rank() == 0:
        logfile = Path(self.logfile)
        if logfile.is_file():
          with logfile.open('rb') as source, Path('total.log').open('ab') as target:
            shutil.copyfileobj(source, target)
    finally:
      os.chdir(curdir)
    
  def run(self):
    """
      Run calculation
      
      Calls `ASI_run()`
    """
    curdir = os.getcwd()
    try:
      os.chdir(self.work_dir)
      self.lib.ASI_run()
    except Exception as err:
      print(f"Exception, {err}")
    finally:
      os.chdir(curdir)

  def register_DM_init(self, dm_init_callback, dm_init_aux):
    """
      Register callback function to be called on Density Matrix initilaization before SCF loop
      
      Calls `ASI_register_dm_init_callback()`

      Parameters
      ----------
      dm_init_callback : dmhs_callback
        Callback function
      dm_init_aux : Object
        Auxiliary object for the callback
    """
    if not hasattr(self.lib, "ASI_register_dm_init_callback"):
      if dm_init_callback in (None, 0):
        self.dm_init_callback = None
        return
      raise NotImplementedError("ASI implementation does not provide DM initialization callbacks")
    self.dm_init_callback = self._make_set_callback(dm_init_callback)
    self.dm_init_aux = dm_init_aux
    self.lib.ASI_register_dm_init_callback(self.dm_init_callback, self._aux_ptr(self.dm_init_aux))

  def register_overlap_callback(self, overlap_callback, overlap_aux):
    """
      Register callback function to be called on overlap matrix calculation
      
      Calls `ASI_register_overlap_callback()`

      Parameters
      ----------
      overlap_callback : dmhs_callback
        Callback function
      overlap_aux : Object
        Auxiliary object for the callback
    """
    self.overlap_callback = self._make_export_callback(overlap_callback)
    self.overlap_aux = overlap_aux
    self.lib.ASI_register_overlap_callback(self.overlap_callback, self._aux_ptr(self.overlap_aux))

  def register_hamiltonian_callback(self, hamiltonian_callback, hamiltonian_aux):
    """
      Register callback function to be called on hamiltonian matrix calculation
      
      Calls `ASI_register_hamiltonian_callback()`

      Parameters
      ----------
      hamiltonian_callback : dmhs_callback
        Callback function
      hamiltonian_aux : Object
        Auxiliary object for the callback
    """
    self.hamiltonian_callback = self._make_export_callback(hamiltonian_callback)
    self.hamiltonian_aux = hamiltonian_aux
    self.lib.ASI_register_hamiltonian_callback(self.hamiltonian_callback, self._aux_ptr(self.hamiltonian_aux))

  def register_set_overlap_callback(self, set_overlap_callback, set_overlap_aux):
    """Register an optional ASI callback that initializes overlap matrices."""
    symbol = "ASI_register_set_overlap_callback"
    if not hasattr(self.lib, symbol):
      if set_overlap_callback in (None, 0):
        self.set_overlap_callback = None
        return
      raise NotImplementedError(f"ASI implementation does not provide {symbol}")
    self.set_overlap_callback = self._make_set_callback(set_overlap_callback)
    self.set_overlap_aux = set_overlap_aux
    getattr(self.lib, symbol)(self.set_overlap_callback, self._aux_ptr(self.set_overlap_aux))

  def register_set_hamiltonian_callback(self, set_hamiltonian_callback, set_hamiltonian_aux):
    """Register an optional ASI callback that initializes Hamiltonians."""
    symbol = "ASI_register_set_hamiltonian_callback"
    if not hasattr(self.lib, symbol):
      if set_hamiltonian_callback in (None, 0):
        self.set_hamiltonian_callback = None
        return
      raise NotImplementedError(f"ASI implementation does not provide {symbol}")
    self.set_hamiltonian_callback = self._make_set_callback(set_hamiltonian_callback)
    self.set_hamiltonian_aux = set_hamiltonian_aux
    getattr(self.lib, symbol)(self.set_hamiltonian_callback, self._aux_ptr(self.set_hamiltonian_aux))

  def register_modify_hamiltonian_callback(self, modify_hamiltonian_callback, modify_hamiltonian_aux):
    """Register an optional ASI callback that modifies each Hamiltonian."""
    symbol = "ASI_register_modify_hamiltonian_callback"
    if not hasattr(self.lib, symbol):
      if modify_hamiltonian_callback in (None, 0):
        self.modify_hamiltonian_callback = None
        return
      raise NotImplementedError(f"ASI implementation does not provide {symbol}")
    self.modify_hamiltonian_callback = self._make_set_callback(modify_hamiltonian_callback)
    self.modify_hamiltonian_aux = modify_hamiltonian_aux
    getattr(self.lib, symbol)(self.modify_hamiltonian_callback, self._aux_ptr(self.modify_hamiltonian_aux))

  def register_dm_callback(self, dm_callback, dm_aux):
    """
      Register callback function to be called on Density Matrix calculation
      
      Calls `ASI_register_dm_callback()`

      Parameters
      ----------
      dm_callback : dmhs_callback
        Callback function
      dm_aux : Object
        Auxiliary object for the callback
    """
    self.dm_callback = self._make_export_callback(dm_callback)
    self.dm_aux = dm_aux
    self.lib.ASI_register_dm_callback(self.dm_callback, self._aux_ptr(self.dm_aux))

  def register_external_potential(self, ext_pot_func, ext_pot_aux_obj):
    """
      Register callback function for evaliation of external electrostatic potential
      
      Calls `ASI_register_external_potential()`

      Parameters
      ----------
      ext_pot_func : esp_callback
        Callback function
      ext_pot_aux_obj : Object
        Auxiliary object for the callback
    """
    self.ext_pot_func = esp_callback(ext_pot_func)
    self.ext_pot_aux_obj = ext_pot_aux_obj
    self.lib.ASI_register_external_potential(self.ext_pot_func, c_void_p.from_buffer(py_object(self.ext_pot_aux_obj)))

  def calc_esp(self, coords):
    """
      Compute electrostatic potential (ESP) and its gradient in arbitrary points
      
      Calls `ASI_calc_esp()`

      Parameters
      ----------
      coords : c_double[n, 3]
        Coordinates of points to compute ESP and its gradient
      
      Returns
      -------
      esp : c_double[n]
        ESP in corresponding points
      esp_grad : c_double[n, 3]
        ESP gradient in corresponding points
    """
    n = len(coords)
    esp = np.zeros((n,), dtype=c_double)
    esp_grad = np.zeros((n,3), dtype=c_double)
    self.lib.ASI_calc_esp(c_int(n), coords.ravel(), esp, esp_grad) 
    return esp, esp_grad

  @property
  def flavour(self):
    """
      int: ID of ASI implementation flavour
      
      Calls `ASI_flavour()`
    """
    return self.lib.ASI_flavour()
  
  @property
  def implementation(self):
    """
      str: Name of ASI implementation
      
      Calls `ASI_flavour()`
    """
    return {1:"FHI-AIMS", 2:"DFTB+", 3:"ABACUS"}[self.flavour]

  @property
  def n_atoms(self):
    """
      int: Number of atoms of the system

      Calls `ASI_n_atoms()`
    """
    return self.lib.ASI_n_atoms()

  @property
  def n_basis(self):
    """
      int: Number of basis functions

      Calls `ASI_get_basis_size()`
    """
    return self.lib.ASI_get_basis_size()

  @property
  def matrix_shape(self):
    return (self.n_basis, self.n_basis) if self.is_hamiltonian_real \
        else (self.n_basis, self.n_basis, 2)

  @property
  def hamiltonian_dtype(self):
    return np.float64 if self.is_hamiltonian_real else np.complex128

  @property
  def basis_atoms(self):
    if self.n_basis == 0:
      return np.empty((0,), dtype=np.int32)
    if not hasattr(self.lib, "ASI_get_basis_func_descr"):
      raise NotImplementedError("ASI implementation does not expose basis-function descriptors")
    result = []
    for index in range(self.n_basis):
      descriptor = self.lib.ASI_get_basis_func_descr(index)
      if not descriptor:
        raise RuntimeError("ASI_get_basis_func_descr returned NULL")
      result.append(descriptor[2])
    return np.asarray(result, dtype=np.int32)

  @property
  def n_spin(self):
    """
      int: Number of spin channels

      Calls `ASI_get_nspin()`
    """
    return self.lib.ASI_get_nspin()

  @property
  def n_kpts(self):
    """
      int: Number of k-points

      Calls `ASI_get_nkpts()`
    """
    return self.lib.ASI_get_nkpts()

  @property
  def k_points(self):
    """Return reciprocal-space k-points, or ``None`` for legacy ASI libraries."""
    if not hasattr(self.lib, "ASI_get_k_points"):
      return None
    points = self.lib.ASI_get_k_points()
    if not points:
      return None
    return np.ctypeslib.as_array(points, shape=(self.n_kpts, 3)).copy()

  @property
  def n_local_ks(self):
    """
      int: Number of pairs (k-point, spin-chanel-index) processed by current MPI process

      Calls `ASI_get_n_local_ks()`
    """
    return self.lib.ASI_get_n_local_ks()

  @property
  def local_ks(self):
    """
      int[n_local_ks * 2]: List of pairs (k-point, spin-chanel-index) processed by current MPI process

      Calls `ASI_get_local_ks()`
    """
    n = self.n_local_ks
    res = np.zeros((n*2,), dtype=c_int32)
    n2 =  self.lib.ASI_get_local_ks(res)
    assert n == n2
    return res

  @property
  def is_hamiltonian_real(self):
    """
      bool: `True`  if Hamiltonian of current system is real. `False` if Hamiltonian of current system is complex.
      
      Calls `ASI_is_hamiltonian_real()`
    """
    return self.lib.ASI_is_hamiltonian_real()

  @property
  def is_scf_converged(self):
    """Return SCF convergence when exposed by ASI 1.3.11+, else ``None``."""
    if not hasattr(self.lib, "ASI_is_scf_converged"):
      return None
    return bool(self.lib.ASI_is_scf_converged())

  @property
  def total_forces(self):
    """
      c_double[n_atoms, 3 ]: Total forces acting on system atoms.
      
      Calls `ASI_forces()`
    """
    forces_ptr = self.lib.ASI_forces()
    if forces_ptr:
      return np.ctypeslib.as_array(forces_ptr, shape=(self.n_atoms, 3))
    else:
      return None

  @property
  def stress(self):
    """
      c_double[3, 3 ]: Stress tensor of the periodic system
      
      Calls `ASI_stress()`
    """
    stress_ptr = self.lib.ASI_stress()
    if stress_ptr:
      return np.ctypeslib.as_array(stress_ptr, shape=(3, 3))
    else:
      return None

  @property
  def atomic_charges(self):
    """
      c_double[n_atoms]: Atomic charges. Default partitioning scheme is implementation-dependent
      
      Calls `ASI_atomic_charges(-1)` (`-1` for default partitioning scheme)
    """
    chg_ptr = self.lib.ASI_atomic_charges(-1)
    if chg_ptr:
      return np.ctypeslib.as_array(chg_ptr, shape=(self.n_atoms,)).copy()
    else:
      return None

  @property
  def total_energy(self):
    """
      c_double: Total energy of the system
      
      Calls `ASI_energy()`
    """
    return self.lib.ASI_energy()
  
  def set_geometry(self):
    coords_ptr = (self.atoms.positions / units.Bohr).ctypes.data_as(c_void_p)
    if any(self.atoms.pbc):
      lattice_ptr = (self.atoms.cell.ravel() / units.Bohr).ctypes.data_as(c_void_p)
      self.lib.ASI_set_geometry(coords_ptr, len(self.atoms), lattice_ptr)
    else:
      self.lib.ASI_set_atom_coords(coords_ptr, len(self.atoms))

  def set_diabatic_state(self, state_index):
    """Select a zero-based diabatic PES branch for the next ``ASI_run``."""
    state_index = int(state_index)
    if state_index < 0:
      raise ValueError("diabatic state index must be non-negative")
    if not hasattr(self, 'lib'):
      self._diabatic_state = state_index
      return
    if not hasattr(self.lib, "ASI_set_diabatic_state"):
      if state_index != 0:
        raise NotImplementedError("ASI implementation does not expose diabatic PES state selection")
      self._diabatic_state = 0
      return
    result = self.lib.ASI_set_diabatic_state(c_int(state_index))
    if result == -2:
      raise ValueError("requested diabatic state is outside the provider state range")
    if result != 0:
      raise RuntimeError(f"ASI_set_diabatic_state failed with status {result}")
    self._diabatic_state = state_index

  @property
  def diabatic_state(self):
    if hasattr(self, 'lib') and hasattr(self.lib, "ASI_get_diabatic_state"):
      return self.lib.ASI_get_diabatic_state()
    return self._diabatic_state

  @property
  def n_diabatic_states(self):
    if hasattr(self, 'lib') and hasattr(self.lib, "ASI_get_n_diabatic_states"):
      return self.lib.ASI_get_n_diabatic_states()
    return self._n_diabatic_states

  @property
  def keep_density_matrix(self):
    """
      bool : Flag to save Density Matrix in `self.dm_storage` dict and count number
        of the matrix calculations in `self.dm_calc_cnt` dict.
        
        Dictionaries are indexed by (k-point, spin-chanel-index) pairs.
    """
    return bool(getattr(self, 'dm_callback', None))

  @keep_density_matrix.setter
  def keep_density_matrix(self, value):
    assert value, 'callback unsetting not implemented'
    if self.keep_density_matrix:
      return

    self.dm_storage = {}
    self.dm_calc_cnt = {}
    self.register_dm_callback(default_saving_callback, (self, self.dm_storage, self.dm_calc_cnt, 'DM calc'))

  @property
  def keep_hamiltonian(self):
    """
      bool : Flag to save Hamiltonian matrix in `self.hamiltonian_storage` dict and count number
        of the matrix calculations in `self.hamiltonian_calc_cnt` dict.
        
        Dictionaries are indexed by (k-point, spin-chanel-index) pairs.
    """
    return bool(getattr(self, 'hamiltonian_callback', None))

  @keep_hamiltonian.setter
  def keep_hamiltonian(self, value):
    assert value, 'callback unsetting not implemented'
    if self.keep_hamiltonian:
      return

    self.hamiltonian_storage = {}
    self.hamiltonian_calc_cnt = {}
    self.register_hamiltonian_callback(default_saving_callback, (self, self.hamiltonian_storage, self.hamiltonian_calc_cnt, 'H calc'))

  @property
  def keep_overlap(self):
    """
      bool : Flag to save overlap matrix in `self.overlap_storage` dict and count number
        of the matrix calculations in `self.overlap_calc_cnt` dict.

        Dictionaries are indexed by (k-point, spin-chanel-index) pairs.
    """
    return bool(getattr(self, 'overlap_callback', None))

  @keep_overlap.setter
  def keep_overlap(self, value):
    assert value, 'callback unsetting not implemented'
    if self.keep_overlap:
      return

    self.overlap_storage = {}
    self.overlap_calc_cnt = {}
    self.register_overlap_callback(default_saving_callback, (self, self.overlap_storage, self.overlap_calc_cnt, 'S calc'))

  @property
  def init_density_matrix(self):
    """
      bool / c_double[n_basis, n_basis] : Set with a density matrix t be used for SCF loop initialization.
      Reading that property returns True if the density matrix initialization is enabled
    """
    return bool(getattr(self, 'dm_init_callback', None))
 
  @init_density_matrix.setter
  def init_density_matrix(self, value):
    self.dm_init_storage = value
    self.register_DM_init(default_loading_callback, (self, self.dm_init_storage, 'DM init'))

  @property
  def set_hamiltonian(self):
    return bool(getattr(self, 'set_hamiltonian_callback', None))

  @set_hamiltonian.setter
  def set_hamiltonian(self, value):
    self.set_H_storage = value
    self.register_set_hamiltonian_callback(default_loading_callback,
                                           (self, self.set_H_storage, 'Set H'))

  @property
  def modify_hamiltonian(self):
    return bool(getattr(self, 'modify_hamiltonian_callback', None))

  @modify_hamiltonian.setter
  def modify_hamiltonian(self, value):
    self.modify_H_storage = value
    self.register_modify_hamiltonian_callback(default_loading_callback,
                                              (self, self.modify_H_storage, 'Modify H'))
