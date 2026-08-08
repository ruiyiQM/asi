from ase import Atoms, units
from ase.calculators.calculator import Calculator
import numpy as np

from asi4py.asecalc import ASI_ASE_calculator


class FakeASI:
    def __init__(self):
        self.total_energy = -1.0
        self.total_forces = np.array([[1.0, 0.0, 0.0]])
        self.stress = None
        self.diabatic_state = 0

    def set_geometry(self):
        pass

    def run(self):
        pass

    def close(self):
        pass


def test_energy_request_caches_provider_forces_from_the_same_run():
    calculator = ASI_ASE_calculator.__new__(ASI_ASE_calculator)
    Calculator.__init__(calculator)
    calculator.atoms = None
    calculator.asi = FakeASI()
    atoms = Atoms('H')

    calculator.calculate(atoms, properties=['energy'], system_changes=[])

    assert calculator.results['energy'] == -units.Hartree
    assert np.allclose(calculator.results['forces'], [[units.Hartree / units.Bohr, 0.0, 0.0]])
