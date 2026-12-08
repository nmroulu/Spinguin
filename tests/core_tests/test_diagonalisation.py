"""
Tests for the diagonalisation of the Hilbert-space Hamiltonian in the Spinguin core.
"""

import unittest

import numpy as np
import spinguin as sg
from ._helpers import build_spin_system


class TestDiagonalisation(unittest.TestCase):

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
        levels = sg.diagonalise(ss, B=1.0)

        # The levels are at plus and minus half of the Larmor frequency, with m = +1/2 lower for a positive gamma.
        nu = abs(sg.resonance_frequency("1H", B=1.0, unit="Hz"))
        self.assertTrue(np.allclose(levels.energies, [-nu / 2, nu / 2], rtol=1e-12))

        # The ground state is m = +1/2, the first state of the product basis.
        self.assertTrue(np.isclose(abs(levels.states[0, 0]), 1))
        self.assertTrue(np.allclose(levels.m_values, [[0.5], [-0.5]]))

    def test_zero_field_two_spins(self):
        """
        Test the zero-field levels of two coupled protons: a triplet at J/4 and a singlet at -3J/4.
        """

        # Diagonalise the J-coupling Hamiltonian at zero field.
        ss = sg.SpinSystem(["1H", "1H"])
        ss.chemical_shifts = [0, 0]
        ss.J_couplings = [[0, 0], [10, 0]]
        levels = sg.diagonalise(ss, B=0)

        # Check the energies in Hz.
        self.assertTrue(np.allclose(levels.energies, [-7.5, 2.5, 2.5, 2.5]))

        # Check the rad/s unit.
        levels_rad = sg.diagonalise(ss, B=0, unit="rad/s")
        self.assertTrue(np.allclose(levels_rad.energies, 2 * np.pi * levels.energies))

    def test_transition_frequencies(self):
        """
        Test the transition-frequency matrix of the zero-field levels.
        """

        ss = sg.SpinSystem(["1H", "1H"])
        ss.chemical_shifts = [0, 0]
        ss.J_couplings = [[0, 0], [10, 0]]
        levels = sg.diagonalise(ss, B=0)

        # The singlet-triplet transition is J, and the matrix is antisymmetric.
        freq = levels.transition_frequencies
        self.assertEqual(freq.shape, (4, 4))
        self.assertTrue(np.isclose(freq[0, 1], 10))
        self.assertTrue(np.allclose(freq, -freq.T))

    def test_eigenvectors(self):
        """
        Test that the eigenstates are orthonormal and satisfy the eigenvalue equation at a tilted field.
        """

        # Build a three-spin system with shifts and couplings.
        ss = sg.SpinSystem(["1H", "1H", "14N"])
        ss.chemical_shifts = [4, 6, 150]
        ss.J_couplings = [[0, 0, 0], [8, 0, 0], [2, 3, 0]]

        # Diagonalise at a field that has components along x and z.
        B = [3e-3, 0, 4e-3]
        levels = sg.diagonalise(ss, B=B, unit="rad/s")
        H = sg._core._diagonalisation._hamiltonian_hilbert(ss, ["zeeman", "chemical_shift", "J_coupling"], B)

        # Check orthonormality, the eigenvalue equation and the field vector.
        V = levels.states
        self.assertTrue(np.allclose(V.conj().T @ V, np.eye(12)))
        self.assertTrue(np.allclose(H @ V, V * levels.energies))
        self.assertTrue(np.allclose(levels.B, B))

    def test_field_direction_invariance(self):
        """
        Test that the energies depend on the magnitude of the field and not on its direction.
        """

        ss = sg.SpinSystem(["1H", "1H", "14N"])
        ss.chemical_shifts = [4, 6, 150]
        ss.J_couplings = [[0, 0, 0], [8, 0, 0], [2, 3, 0]]

        # Compare the field along z with the same magnitude along x and along a diagonal.
        E_z = sg.diagonalise(ss, B=5e-3).energies
        E_x = sg.diagonalise(ss, B=[5e-3, 0, 0]).energies
        E_d = sg.diagonalise(ss, B=[3e-3, 0, 4e-3]).energies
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
            E = sg.diagonalise(ss, B=B, unit="rad/s").energies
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
        levels = sg.diagonalise(ss, interactions=["zeeman", "chemical_shift"], B=1.0)
        nu = sg.resonance_frequencies(ss, B=1.0) / (2 * np.pi)
        expected = np.sort([-nu.sum() / 2, -(nu[0] - nu[1]) / 2, (nu[0] - nu[1]) / 2, nu.sum() / 2])
        self.assertTrue(np.allclose(levels.energies, expected))

        # An invalid unit and a duplicate interaction are rejected.
        with self.assertRaises(ValueError):
            sg.diagonalise(ss, B=1.0, unit="eV")
        with self.assertRaises(ValueError):
            sg.diagonalise(ss, interactions=["zeeman", "zeeman"], B=1.0)
