from ctypes import c_double, c_void_p, pointer, py_object
from types import SimpleNamespace

import numpy as np

from asi4py.pyasi import ASI_matrix_descr, default_loading_callback, matrix_asi_to_numpy


def test_serial_dense_matrix_does_not_require_scalapack_symbols():
    # ASI dense matrices use the same column-major layout as BLACS.
    raw = (c_double * 4)(1.0, 3.0, 2.0, 4.0)
    asi = SimpleNamespace(
        scalapack=None,
        n_basis=2,
        is_hamiltonian_real=True,
        matrix_shape=(2, 2),
    )
    matrix_descr = ASI_matrix_descr(matrix_type=0, storage_type=0)

    matrix = matrix_asi_to_numpy(asi, None, raw, pointer(matrix_descr))

    assert np.allclose(matrix, [[1.0, 2.0], [3.0, 4.0]])


def test_serial_set_callback_writes_column_major_matrix_and_acknowledges_it():
    raw = (c_double * 4)()
    asi = SimpleNamespace(
        scalapack=None,
        n_basis=2,
        hamiltonian_dtype=np.float64,
    )
    source = np.array([[1.0, 2.0], [3.0, 4.0]])
    payload = py_object((asi, {(1, 1): source}, "load"))
    auxiliary = c_void_p.from_buffer(payload)
    matrix_descr = ASI_matrix_descr(matrix_type=1, storage_type=0)

    accepted = default_loading_callback(
        auxiliary, 1, 1, None, raw, pointer(matrix_descr)
    )

    assert accepted == 1
    assert np.allclose(list(raw), [1.0, 3.0, 2.0, 4.0])
