"""
Tests for state propagation utilities.
"""

import unittest

import numpy as np

import spinguin as sg
from ._helpers import build_spin_system


class TestPropagation(unittest.TestCase):
    """
    Test state propagation.
    """

    def test_pulse(self):
        """
        Test the behavior of pulses on spin states.
        """
        # Reset parameters to defaults
        sg.parameters.default()

        # Build the spin system used in the test.
        ss = build_spin_system(["1H", "1H", "14N"], 2)

        # Create the initial basis states used in the pulse checks.
        rho_x = sg.state(ss, "I(x,0)")
        rho_y = sg.state(ss, "I(y,0)")
        rho_z = sg.state(ss, "I(z,0)")
        rho_xz = sg.state(ss, "I(x,0)*I(z,1)")
        rho_yz = sg.state(ss, "I(y,0)*I(z,1)")

        # Test with dense and sparse backends.
        for sparse in [False, True]:
            sg.parameters.sparse_operator = sparse

            # Create the pulse propagators.
            pul_90_x = sg.pulse(ss, "I(x,0)", angle=90)
            pul_90_y = sg.pulse(ss, "I(y,0)", angle=90)
            pul_90_z = sg.pulse(ss, "I(z,0)", angle=90)
            pul_180_x = sg.pulse(ss, "I(x,0)", angle=180)
            pul_180_y = sg.pulse(ss, "I(y,0)", angle=180)
            pul_180_z = sg.pulse(ss, "I(z,0)", angle=180)
            with self.assertWarns(Warning):
                pul_180_zz = sg.pulse(ss, "I(z,0)*I(z,1)", angle=180)

            # Verify the propagated states.
            self.assertTrue(np.allclose(-rho_y, pul_90_x @ rho_z))
            self.assertTrue(np.allclose(rho_x, pul_90_y @ rho_z))
            self.assertTrue(np.allclose(rho_z, pul_90_z @ rho_z))
            self.assertTrue(np.allclose(-rho_z, pul_180_x @ rho_z))
            self.assertTrue(np.allclose(-rho_z, pul_180_y @ rho_z))
            self.assertTrue(np.allclose(rho_z, pul_180_z @ rho_z))
            self.assertTrue(np.allclose(2 * rho_yz, pul_180_zz @ rho_x))
            self.assertTrue(np.allclose(-rho_x, pul_180_zz @ (2 * rho_yz)))
            self.assertTrue(np.allclose(-2 * rho_yz, pul_180_zz @ (-rho_x)))
            self.assertTrue(np.allclose(rho_x, pul_180_zz @ (-2 * rho_yz)))
            self.assertTrue(np.allclose(-2 * rho_xz, pul_180_zz @ rho_y))
            self.assertTrue(np.allclose(-rho_y, pul_180_zz @ (-2 * rho_xz)))
            self.assertTrue(np.allclose(2 * rho_xz, pul_180_zz @ (-rho_y)))
            self.assertTrue(np.allclose(rho_y, pul_180_zz @ (2 * rho_xz)))

    def test_frame_diagonal(self):
        """
        Test the diagonal of the frame Hamiltonian and the transformation of a propagator to the rotating frame
        against the Zeeman and chemical-shift Hamiltonian.
        """
        from scipy.linalg import expm
        from spinguin._core._propagation import _frame_diagonal

        # Set the global parameters and build a heteronuclear spin system.
        sg.parameters.default()
        sg.parameters.magnetic_field = 9.4
        ss = build_spin_system(["1H", "1H", "13C", "15N"], 3)

        # Build the reference Hamiltonian of the frame, at the centre shifts of the spins.
        centers = np.array([2.0, 2.0, 40.0, 0.0])
        ss.chemical_shifts = centers
        H_frame = sg.hamiltonian(ss, ["zeeman", "chemical_shift"]).toarray()

        # The frame Hamiltonian is diagonal and its diagonal is given by the projections of the basis states.
        omega = _frame_diagonal(ss, centers)
        self.assertTrue(np.allclose(H_frame, np.diag(np.diag(H_frame))))
        self.assertTrue(np.allclose(omega, np.diag(H_frame).real, rtol=1e-12, atol=1e-3))

        # The propagator in the rotating frame agrees with the exponential of the frame Hamiltonian.
        ss.chemical_shifts = [1.0, 3.0, 50.0, 120.0]
        rng = np.random.default_rng(0)
        P = rng.standard_normal((ss.basis.dim, ss.basis.dim))
        t = 1e-5
        P_rot = sg.propagator_to_rotframe(ss, P, t, {"1H": 2.0, "13C": 40.0})
        self.assertTrue(np.allclose(P_rot, expm(1j * H_frame * t) @ P))
