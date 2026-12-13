"""
Tests for the line list and the resolvent spectrum.
"""

import unittest

import numpy as np
import scipy.sparse as sp
import spinguin as sg


class TestSpectrumLines(unittest.TestCase):

    def setUp(self):
        sg.parameters.default()
        sg.parameters.verbose = False

    @staticmethod
    def _spin_system(isotopes: list, J_couplings: list, chemical_shifts: list) -> sg.SpinSystem:
        """
        Create a spin system with the full basis set.
        """
        ss = sg.SpinSystem(isotopes)
        ss.chemical_shifts = chemical_shifts
        ss.J_couplings = J_couplings
        ss.basis.max_spin_order = len(isotopes)
        ss.basis.build()

        return ss

    def _compare_with_simulation(self, ss: sg.SpinSystem, field: tuple):
        """
        Compare the signal of the line list with that of an acquisition.
        """
        weights = {f"I(x,{n})": 1.0 + n for n in range(ss.nspins)}
        weights["I(y,0)"] = 0.5

        # Start from a state with populations and coherences.
        rho = sg.state(ss, "I(z,0)") + 0.3 * sg.state(ss, "I(y,1)") + 0.2 * sg.state(ss, "I(x,0)*I(z,1)")
        detected = sum(weight * sg.state(ss, string) for string, weight in weights.items())

        # Propagate the state without relaxation and record the signal.
        P = sg.propagator(sg.liouvillian(H=sg.hamiltonian(ss, B=field)), 1e-3)
        signal = []
        rho_t = rho
        for _ in range(50):
            signal.append((detected.conj().T @ rho_t).trace())
            rho_t = P @ rho_t
        time = 1e-3 * np.arange(50)

        # The lines and the constant part give the signal.
        frequencies, amplitudes, pairs = sg.transition_lines(ss, rho, weights, B=field)
        lines = np.real(np.exp(2j * np.pi * np.outer(time, frequencies)) @ amplitudes)
        constant = np.real(signal) - lines
        self.assertTrue(np.allclose(constant, constant[0], atol=1e-8))
        self.assertTrue(np.all(np.diff(frequencies) > 0))
        self.assertTrue(np.all(frequencies > 0))
        self.assertEqual(len(frequencies), len(pairs))
        self.assertGreater(np.abs(amplitudes).max(), 1e-3)

        # An acquisition of the experiment engine follows the same convention.
        experiment = sg.Experiment(sg.Initial(state="I(z,0)", field=field), sg.Acquire("I(z,1)", 1e-3, 50))
        result = sg.simulate(ss, experiment)
        frequencies, amplitudes, _ = sg.transition_lines(ss, sg.state(ss, "I(z,0)"), "I(z,1)", B=field)
        lines = np.real(np.exp(2j * np.pi * np.outer(time, frequencies)) @ amplitudes)
        constant = np.real(result.signal) - lines
        self.assertTrue(np.allclose(constant, constant[0], atol=1e-8))

    def test_lines_two_spins_tilted_field(self):
        """
        Test the line list of two spins in a field that is not along z.
        """
        ss = self._spin_system(["13C", "1H"], [[0, 0], [222.0, 0]], [0, 0])
        self._compare_with_simulation(ss, (2e-6, 1e-6, 3e-6))

    def test_lines_three_spins_zero_field(self):
        """
        Test the line list at zero field, where the levels are degenerate and equal frequencies are summed.
        """
        ss = self._spin_system(["13C", "1H", "1H"], [[0, 0, 0], [140.0, 0, 0], [140.0, -12.0, 0]], [0, 0, 0])
        self._compare_with_simulation(ss, (0, 0, 0))
        _, _, pairs = sg.transition_lines(ss, sg.state(ss, "I(z,0)"), "I(z,0)", B=0)
        self.assertGreater(max(len(group) for group in pairs), 1)

    def test_lines_without_splittings(self):
        """
        Test that a spin system whose levels are all degenerate has no lines.
        """
        ss = self._spin_system(["1H"], [[0]], [0])
        frequencies, amplitudes, pairs = sg.transition_lines(ss, sg.state(ss, "I(x,0)"), "I(x,0)", B=0)
        self.assertEqual(len(frequencies), 0)
        self.assertEqual(len(amplitudes), 0)
        self.assertEqual(pairs, [])

    def test_non_hermitian_detection_raises(self):
        """
        Test that a ladder operator is refused as a detection operator.
        """
        ss = self._spin_system(["1H"], [[0]], [0])
        with self.assertRaises(ValueError):
            sg.transition_lines(ss, sg.state(ss, "I(x,0)"), "I(+,0)", B=1e-6)

    def test_resolvent_matches_fourier_transform(self):
        """
        Test the resolvent against the Fourier transform of a long free induction decay.
        """
        ss = self._spin_system(["13C", "1H"], [[0, 0], [222.0, 0]], [0, 0])
        ss.relaxation.theory = "phenomenological"
        ss.relaxation.T1 = np.array([0.3, 0.4])
        ss.relaxation.T2 = np.array([0.2, 0.3])
        ss.relaxation.thermalization = False
        field = 1e-6
        L = sg.liouvillian(H=sg.hamiltonian(ss, B=field), R=sg.relaxation(ss, B=field))
        rho = sg.state(ss, "I(x,0)") + sg.state(ss, "I(z,1)")
        detection = sg.state(ss, "I(x,0)") + 4 * sg.state(ss, "I(x,1)")

        # Simulate the decay until it has vanished.
        dt = 2e-4
        P = sg.propagator(L, dt)
        signal = np.empty(30000, dtype=complex)
        rho_t = rho
        for k in range(signal.size):
            signal[k] = (detection.conj().T @ rho_t).trace()
            rho_t = P @ rho_t
        frequencies, transform = sg.fourier_transform(signal, dt)
        window = np.abs(frequencies) < 300
        frequencies = frequencies[window]
        transform = transform[window] - dt * signal[0] / 2

        # The two agree up to the error of the sampling.
        spectrum = sg.resolvent_spectrum(L, rho, detection, frequencies)
        self.assertTrue(np.allclose(spectrum, transform, atol=2e-3 * np.abs(spectrum).max()))

        # A sparse Liouvillian gives the same spectrum, and zero frequency is allowed despite the unit state.
        sparse = sg.resolvent_spectrum(sp.csc_array(L), rho, detection, [0.0, 10.0])
        dense = sg.resolvent_spectrum(L.toarray() if sp.issparse(L) else L, rho, detection, [0.0, 10.0])
        self.assertTrue(np.allclose(sparse, dense))
        self.assertTrue(np.all(np.isfinite(sparse)))


if __name__ == "__main__":
    unittest.main()
