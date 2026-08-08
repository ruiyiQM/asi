# Atomic Similation Interface (ASI) API

Atomic Simulation Interface (ASI) is a native C-style API that includes functions for export and import of data structures that are used in electronic structure calculations and for classical molecular dynamics simulations. ASI aims to be a uniform, generic and efficient interface for connecting various computational chemistry and materials science codes in multiscale simulation workflows, such as QM/MM, QM/ML, QM/QM. ASI specifies functions, data types and calling conventions for export and import of density matrices, overlap and Hamiltonian matrices, electrostatic potential, atomic coordinates, charges, total energy and forces. 

## ASI API specification

ASI API is specified as a C header file [`asi.h`][1]. Codes implementing ASI API must provide linkable library with definitions of functions from [`asi.h`][1]. Depending on particular usage of the implementaions, some functions can be ommited or implemented as stubs, if they are not going to used. To use Python ASI wrapper it is necessary to have all functions from `asi.h` defined, but of course stub definitions can be used.

[**ASI API specification**][1].

[1]: https://pvst.gitlab.io/asi/asi_8h.html

## Supported in:

* [DFTB+](https://dftbplus.org/): [in separate branch](https://github.com/PavelStishenko/dftbplus/tree/api-dm-3). Milestone release: `22.2`.
* [FHI-aims](https://fhi-aims.org/): in the main branch.

The Python wrapper also recognizes the ABACUS implementation flavour (`3`).
It uses the ASI 1.3+ matrix-descriptor and set/modify-Hamiltonian callbacks
when those symbols are available, while retaining the legacy five-argument
callback path for ASI 1.0/1.2 libraries.
For ASI 1.3.11+ it also exposes `is_scf_converged`; `k_points` is available
when the implementation exports `ASI_get_k_points`. The ABACUS provider bridge
is a host-side extension and is not required by the standard Python wrapper.
For ABACUS providers, call `ASIlib.set_diabatic_state(i)` (zero-based) before
`run()` to evaluate one diabatic PES branch; energy and forces are returned
through the existing `total_energy` and `total_forces` properties. Coupling
and nonadiabatic-derivative quantities are intentionally outside this API.

The ABACUS process-backed provider uses a synchronous SCF bridge: set
`ABACUS_ASI_COMMAND`, use one MPI task and a real Gamma-LCAO `INPUT`, and leave
the ASI state index at zero. FODFT charge localization is encoded independently
in each fragment INPUT, not by changing the ASI state index. The wrapper accepts
the provider's contiguous column-major matrices without requiring exported
BLACS symbols. A registered initial-DM callback is consumed before ABACUS builds
the first SCF potential. H/S export and modify/set-H callbacks execute after
each Gamma-LCAO Hamiltonian assembly and before diagonalization; the resulting
density matrix is exported before charge mixing. ASI matrix units remain
Hartree while ABACUS converts its internal Rydberg Hamiltonian at the bridge.

The bridge transports AO matrices, not derivatives of those matrices with
respect to nuclear coordinates. An embedding energy can therefore be
self-consistent while the ordinary ABACUS analytic force still omits the
embedding-operator derivative. Use finite-difference embedded energies until a
force/gradient callback is implemented.

`scalapack4py` is optional for serial dense-matrix providers. Install the
`asi4py[distributed]` extra when a provider returns BLACS descriptors.


## Building

### FHI-aims

FHI-aims has embedded support of ASI API. Just build latest version of FHI-aims as a shared library and use with your code.


### DFTB+

1. Download and build DFTB+ from [the branch with ASI API](https://github.com/PavelStishenko/dftbplus/tree/api-dm-3) with shared library support.

2. Set environment variables `DFTBP_INCLUDE` and `DFTBP_LIB_DIR` to folders with DFTB+ C-headers and libraries.

3. Optionally export environment variables `INSTALL_PREFIX` and `BUILD_PATH` to set installation and building locations.

4. Run `make && make install` from the root of the working copy of this repository. 

5. The shared library implementing ASI API for DFTB+ will be in `${INSTALL_PREFIX}/lib`.

## Testing

Use `Makefile` in `tests` folder to build native tests. Set environment variables in the header of `tests/Makefile` to link with proper ASI API implementaions.

To run tests go to `tests/testcases` and run `run_dftbp_tests.sh` or `run_aims_tests.sh` to run test.

## Usage

See `tests/src` for examples of usage in native code.

See `tests/python` for examples of usage in Python scripts.
