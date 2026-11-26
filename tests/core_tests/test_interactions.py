"""
Tests for NMR interactions.
"""

import unittest

import numpy as np

import spinguin as sg

class TestInteractions(unittest.TestCase):
    """
    Tests for various NMR interactions.
    """

    def test_dd_constants(self):
        """
        Test the dipole-dipole (DD) relaxation constant calculation.
        Compares calculated values against tabulated values from the reference:
        Apperley, Harris & Hodgkinson: Solid-state NMR: Basic principles and
        practice.
        """

        # Create test spin systems
        ss1 = sg.SpinSystem(["13C", "13C"])
        ss2 = sg.SpinSystem(["13C", "1H"])
        ss3 = sg.SpinSystem(["13C", "15N"])

        # Assign Cartesian coordinates
        ss1.xyz = [
            [0.00, 0.00, 0.00],
            [1.53, 0.00, 0.00]
        ]
        ss2.xyz = [
            [0.00, 0.00, 0.00],
            [0.00, 1.06, 0.00]
        ]
        ss3.xyz = [
            [0.00, 0.00, 0.00],
            [0.00, 0.00, 1.47]
        ]

        # Calculate DD constants and convert to Hz
        dd_13C_13C = abs(sg.dd_constants(ss1)[1, 0] / (2*np.pi))
        dd_13C_1H = abs(sg.dd_constants(ss2)[1, 0] / (2*np.pi))
        dd_13C_15N = abs(sg.dd_constants(ss3)[1, 0] / (2*np.pi))

        # Compare with tabulated values (in Hz)
        self.assertTrue(np.allclose(2.12e3, dd_13C_13C, rtol=0.01))
        self.assertTrue(np.allclose(25.44e3, dd_13C_1H, rtol=0.01))
        self.assertTrue(np.allclose(0.97e3, dd_13C_15N, rtol=0.01))

    def test_shielding_intr_tensors(self):
        """
        Test the sign and magnitude of the shielding interaction tensors. According to H = -gamma I.(1 - sigma).B, an
        isotropic shielding sigma shifts the resonance frequency in the same way as the chemical shift -sigma.
        """
        # Set the global simulation parameters
        sg.parameters.default()
        sg.parameters.magnetic_field = 9.4

        # Create spins with positive and negative gyromagnetic ratios
        isotopes = ["1H", "15N"]
        ss = sg.SpinSystem(isotopes)

        # Assign isotropic shielding tensors (in ppm)
        sigma = 100
        ss.shielding = np.array([sigma*np.eye(3), sigma*np.eye(3)])
        tensors = sg.shielding_intr_tensors(ss)

        # Compare with the frequency change caused by the chemical shift -sigma
        for spin, isotope in enumerate(isotopes):
            shifted = sg.resonance_frequency(isotope, delta=-sigma, unit="rad/s")
            bare = sg.resonance_frequency(isotope, unit="rad/s")
            self.assertTrue(np.allclose(tensors[spin], (shifted - bare)*np.eye(3)))