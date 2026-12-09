"""
Tests for the Hilbert-space Hamiltonian in the Spinguin core.
"""

import unittest

import numpy as np
import spinguin as sg
from ._helpers import build_spin_system


class TestHamiltonianHilbert(unittest.TestCase):

    def setUp(self):
        sg.parameters.default()
        sg.parameters.magnetic_field = 1.0

    def test_zeeman_single_spin(self):
        """
        Test the levels of one spin-1/2 nucleus against the Larmor frequency and the sign convention.
        """

        # Diagonalise the Zeeman Hamiltonian of a single proton at 1 T.
        ss = sg.SpinSystem(["1H"])
        ss.chemical_shifts = [0]
        H = sg.hamiltonian_hilbert(ss, B=1.0)
        energies, states = np.linalg.eigh(H)

        # The levels are at plus and minus half of the Larmor frequency, with m = +1/2 lower for a positive gamma.
        nu = abs(sg.resonance_frequency("1H", B=1.0, unit="Hz"))
        self.assertTrue(np.allclose(energies / (2 * np.pi), [-nu / 2, nu / 2], rtol=1e-12))

        # The ground state is m = +1/2, the first state of the product basis.
        self.assertTrue(np.isclose(abs(states[0, 0]), 1))

    def test_zero_field_two_spins(self):
        """
        Test the zero-field levels of two coupled protons: a triplet at J/4 and a singlet at -3J/4.
        """

        ss = sg.SpinSystem(["1H", "1H"])
        ss.chemical_shifts = [0, 0]
        ss.J_couplings = [[0, 0], [10, 0]]
        H = sg.hamiltonian_hilbert(ss, B=0)

        # Check that the matrix is Hermitian and that the levels in Hz are those of the singlet and the triplet.
        self.assertTrue(np.allclose(H, H.conj().T))
        self.assertTrue(np.allclose(np.linalg.eigvalsh(H) / (2 * np.pi), [-7.5, 2.5, 2.5, 2.5]))

    def test_field_direction_invariance(self):
        """
        Test that the energies depend on the magnitude of the field and not on its direction.
        """

        ss = sg.SpinSystem(["1H", "1H", "14N"])
        ss.chemical_shifts = [4, 6, 150]
        ss.J_couplings = [[0, 0, 0], [8, 0, 0], [2, 3, 0]]

        # Compare the field along z with the same magnitude along x and along a diagonal.
        E_z = np.linalg.eigvalsh(sg.hamiltonian_hilbert(ss, B=5e-3))
        E_x = np.linalg.eigvalsh(sg.hamiltonian_hilbert(ss, B=[5e-3, 0, 0]))
        E_d = np.linalg.eigvalsh(sg.hamiltonian_hilbert(ss, B=[3e-3, 0, 4e-3]))
        self.assertTrue(np.allclose(E_z, E_x))
        self.assertTrue(np.allclose(E_z, E_d))

    def test_agrees_with_liouville_hamiltonian(self):
        """
        Test that the differences of the levels are the eigenvalues of the commutation superoperator.
        """

        # Build a three-spin system with a full basis.
        ss = build_spin_system(["1H", "1H", "14N"], 3)
        ss.chemical_shifts = [4, 6, 150]
        ss.J_couplings = [[0, 0, 0], [8, 0, 0], [2, 3, 0]]

        # Compare the eigenvalues of the commutation superoperator at a low field and at zero field.
        for B in (7e-3, 0.0):
            sg.parameters.sparse_superoperator = False
            H_comm = sg.hamiltonian(ss, B=B)
            eigenvalues = np.sort(np.linalg.eigvals(H_comm).real)
            E = np.linalg.eigvalsh(sg.hamiltonian_hilbert(ss, B=B))
            differences = np.sort((E[:, None] - E[None, :]).ravel())
            self.assertTrue(np.allclose(eigenvalues, differences, atol=1e-6))

    def test_interactions_and_errors(self):
        """
        Test the selection of the interactions and the error handling.
        """

        ss = sg.SpinSystem(["1H", "1H"])
        ss.chemical_shifts = [1, 2]
        ss.J_couplings = [[0, 0], [10, 0]]

        # Without the J coupling the levels follow from the shifts only.
        H = sg.hamiltonian_hilbert(ss, interactions=["zeeman", "chemical_shift"], B=1.0)
        nu = sg.resonance_frequencies(ss, B=1.0) / (2 * np.pi)
        expected = np.sort([-nu.sum() / 2, -(nu[0] - nu[1]) / 2, (nu[0] - nu[1]) / 2, nu.sum() / 2])
        self.assertTrue(np.allclose(np.linalg.eigvalsh(H) / (2 * np.pi), expected))

        # A duplicate interaction is rejected.
        with self.assertRaises(ValueError):
            sg.hamiltonian_hilbert(ss, interactions=["zeeman", "zeeman"], B=1.0)


if __name__ == "__main__":
    unittest.main()
