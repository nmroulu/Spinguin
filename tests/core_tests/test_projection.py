"""
Tests for the representation of superoperators in a chosen set of operators.
"""

import unittest

import numpy as np
import scipy.sparse as sp

import spinguin as sg


def _dense(array: np.ndarray | sp.csc_array) -> np.ndarray:
    """
    Convert a Spinguin array to a dense array.

    Parameters
    ----------
    array : ndarray or csc_array
        Array in the configured storage format.

    Returns
    -------
    ndarray
        Dense array.
    """
    return array.toarray() if sp.issparse(array) else np.asarray(array)


def _pair(
    max_spin_order: int=2,
    thermalization: bool=False,
) -> sg.SpinSystem:
    """
    Build a 1H-13C pair with a scalar coupling and Redfield relaxation.

    Parameters
    ----------
    max_spin_order : int, default=2
        Maximum spin order of the basis set.
    thermalization : bool, default=False
        Whether the relaxation superoperator is thermalised.

    Returns
    -------
    spin_system : SpinSystem
        The spin system with its basis built.
    """
    sg.parameters.default()
    sg.parameters.temperature = 298
    spin_system = sg.SpinSystem(["1H", "13C"])
    spin_system.basis.max_spin_order = max_spin_order
    spin_system.basis.build()
    spin_system.J_couplings = [[0, 0], [222.0, 0]]
    spin_system.xyz = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.095]]
    spin_system.relaxation.theory = "redfield"
    spin_system.relaxation.tau_c = 3.24e-12
    spin_system.relaxation.thermalization = thermalization
    return spin_system


class TestProjectSuperoperator(unittest.TestCase):
    """
    Test project_superoperator against the action of the superoperator on state vectors.
    """

    def test_equations_of_motion(self):
        """
        Test both quantities for unnormalised, non-orthogonal and non-Hermitian operators.
        """

        spin_system = _pair()
        L = sg.liouvillian(
            H=sg.hamiltonian(spin_system, B=1e-6),
            R=sg.relaxation(spin_system, B=1e-6),
        )
        operators = ["I(z,0)", "I(z,0) + I(z,1)", "I(+,0)*I(-,1)", "I(x,0)*I(x,1)"]
        V = np.column_stack([_dense(sg.state(spin_system, operator)) for operator in operators])
        G = V.conj().T @ V

        # Take a state inside the set and find the rates of both quantities directly.
        amplitudes = np.array([0.3, -0.2, 0.5 + 0.1j, 0.7])
        rate = _dense(L @ (V @ amplitudes))
        expected = {
            "amplitude": (amplitudes, np.linalg.solve(G, V.conj().T @ rate)),
            "expectation": (G @ amplitudes, V.conj().T @ rate),
        }

        for quantity, (values, derivative) in expected.items():
            matrix, _ = sg.project_superoperator(spin_system, L, operators, quantity=quantity)
            self.assertTrue(np.allclose(matrix @ values, derivative))

    def test_leakage(self):
        """
        Test that the J coupling closes the vector model and that relaxation opens it.
        """

        spin_system = _pair()
        A_1 = sg.state(spin_system, "I(x,0)*I(x,1) + I(y,0)*I(y,1)")
        A_2 = (sg.state(spin_system, "I(z,0)") - sg.state(spin_system, "I(z,1)")) / 2
        A_3 = sg.state(spin_system, "I(x,0)*I(y,1) - I(y,0)*I(x,1)")
        H = sg.hamiltonian(spin_system, interactions=["J_coupling"], B=0)
        R = sg.relaxation(spin_system, B=0)

        _, leakage = sg.project_superoperator(spin_system, -1j*H, [A_1, A_2, A_3])
        self.assertTrue(np.allclose(leakage, 0))

        # Relaxation takes A_1 to I_z S_z, and the leakage is the size of that coupling.
        for quantity in ["amplitude", "expectation"]:
            _, leakage = sg.project_superoperator(spin_system, -R, [A_1, A_2, A_3], quantity=quantity)
            matrix, closed = sg.project_superoperator(
                spin_system,
                -R,
                [A_1, "I(z,0)*I(z,1)"],
                quantity="amplitude",
            )
            norm_ratio = 0.5 / np.sqrt(0.5)
            self.assertTrue(np.allclose(closed, 0))
            self.assertAlmostEqual(leakage[0], abs(matrix[1, 0])*norm_ratio)
            self.assertTrue(np.allclose(leakage[1:], 0))

    def test_truncated_basis(self):
        """
        Test that operators outside the basis set are not seen.
        """

        for max_spin_order, expected in [(2, 2*np.pi*222.0), (1, 0.0)]:
            spin_system = _pair(max_spin_order=max_spin_order)
            H = sg.hamiltonian(spin_system, interactions=["J_coupling"], B=0)
            _, leakage = sg.project_superoperator(spin_system, H, ["I(z,0) - I(z,1)"])
            self.assertAlmostEqual(leakage[0], expected)

    def test_thermalisation(self):
        """
        Test that the column of the unit operator holds the drive towards equilibrium.
        """

        spin_system = _pair(thermalization=True)
        R = sg.relaxation(spin_system, B=2)
        operators = ["", "I(z,0)", "I(z,1)"]
        equilibrium = sg.equilibrium_state(spin_system, B=2)
        values = np.array([sg.measure(spin_system, equilibrium, operator) for operator in operators])

        # The equilibrium expectation values are stationary only with the unit operator in the set.
        matrix, _ = sg.project_superoperator(spin_system, -R, operators)
        drive = np.abs(matrix[1:, 0]).max()
        self.assertGreater(drive, 0)
        self.assertLess(np.abs(matrix @ values)[1:].max(), 1e-3*drive*abs(values[0]))

    def test_storage_formats(self):
        """
        Test that sparse and dense input give the same result.
        """

        spin_system = _pair()
        R = sg.relaxation(spin_system, B=0)
        operators = ["I(z,0)", "I(z,1)"]
        sparse = sg.project_superoperator(spin_system, sp.csc_array(R), operators)
        vectors = [_dense(sg.state(spin_system, operator)) for operator in operators]
        dense = sg.project_superoperator(spin_system, _dense(R), vectors)
        self.assertTrue(np.allclose(sparse[0], dense[0]))
        self.assertTrue(np.allclose(sparse[1], dense[1]))

    def test_errors(self):
        """
        Test that an unknown quantity and a dependent set are rejected.
        """

        spin_system = _pair()
        R = sg.relaxation(spin_system, B=0)
        with self.assertRaises(ValueError):
            sg.project_superoperator(spin_system, R, ["I(z,0)"], quantity="norm")
        with self.assertRaises(ValueError):
            sg.project_superoperator(spin_system, R, ["I(z,0)", "I(z,1)", "I(z,0) + I(z,1)"])


if __name__ == "__main__":
    unittest.main()
