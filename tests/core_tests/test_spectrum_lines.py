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

    def test_nutation_of_one_spin(self):
        """
        Test the nutation curve of a single spin against the rotation about the field of the pulse.
        """
        ss = self._spin_system(["1H"], [[0]], [0])
        gamma = abs(sg.gamma("1H", "rad/s"))
        pulse_field = 1e-5
        lengths, frequencies, amplitudes, pairs = sg.nutation_lines(
            ss,
            sg.state(ss, "I(z,0)"),
            (pulse_field, 0, 0),
            step=1e-5,
            npoints=40,
            detection="I(x,0)",
            B=(0, 0, 1e-6),
            interactions=["zeeman"],
        )

        # The magnetisation along z is turned about x, and its transverse part is a line at the Larmor frequency.
        self.assertEqual(amplitudes.shape, (40, 1))
        self.assertTrue(np.allclose(lengths, 1e-5 * np.arange(40)))
        self.assertTrue(np.allclose(frequencies, gamma * 1e-6 / (2 * np.pi)))
        self.assertEqual(pairs, [[(0, 1)]])
        self.assertTrue(np.allclose(np.abs(amplitudes[:, 0]), 0.5 * np.abs(np.sin(gamma * pulse_field * lengths))))

    def test_nutation_follows_pairs_and_adds_unresolved_lines(self):
        """
        Test that the nutation curves are the lines of the propagated states, that unresolved lines are added and that
        relaxation and the interactions of the pulse change the curves.
        """
        ss = self._spin_system(["13C", "1H"], [[0, 0], [222.0, 0]], [0, 0])
        rho = sg.state(ss, "I(z,0)") + 0.4 * sg.state(ss, "I(z,1)")
        detection = {"I(x,0)": 0.25, "I(x,1)": 1.0}
        pulse_field = (0, 0, 2.3e-5)
        field = (0, 1e-7, 0)
        interactions = ["zeeman", "J_coupling"]
        step = 2e-5
        options = dict(detection=detection, B=field, interactions=interactions)

        # Each curve is the line list of the state that is propagated by hand.
        lengths, frequencies, amplitudes, pairs = sg.nutation_lines(ss, rho, pulse_field, step, 12, **options)
        propagator = sg.propagator(sg.liouvillian(H=sg.hamiltonian(ss, interactions, B=pulse_field)), step)
        rho_k = rho
        for k in range(12):
            frequencies_k, amplitudes_k, pairs_k = sg.transition_lines(ss, rho_k, **options)
            self.assertTrue(np.allclose(amplitudes[k], amplitudes_k))
            rho_k = propagator @ rho_k
        self.assertEqual(pairs, pairs_k)
        self.assertTrue(np.allclose(frequencies, frequencies_k))

        # The two lines of the nZF pair, 23 mHz apart, are one line if the tolerance is larger than their distance.
        self.assertEqual(len(frequencies), 6)
        merged = sg.nutation_lines(ss, rho, pulse_field, step, 12, tolerance=0.05, **options)
        self.assertEqual(len(merged[1]), 5)
        low = np.flatnonzero(frequencies < 3)
        self.assertEqual(len(low), 2)
        self.assertEqual(sorted(merged[3][0]), sorted(pair for k in low for pair in pairs[k]))
        self.assertEqual(sorted(len(group) for group in merged[3]), [1, 1, 1, 1, 2])
        self.assertTrue(np.allclose(merged[2][:, 0], amplitudes[:, low].sum(axis=1)))
        self.assertGreater(np.abs(merged[2][-1, 0]), 0.5)

        # Relaxation during the pulse lowers the curves, and the coupling during the pulse changes them.
        ss.relaxation.theory = "phenomenological"
        ss.relaxation.T1 = np.array([2e-4, 2e-4])
        ss.relaxation.T2 = np.array([2e-4, 2e-4])
        ss.relaxation.thermalization = False
        R = sg.relaxation(ss, B=pulse_field)
        relaxed = sg.nutation_lines(ss, rho, pulse_field, step, 12, R=R, **options)[2]
        self.assertLess(np.abs(relaxed[-1]).sum(), 0.9 * np.abs(amplitudes[-1]).sum())
        without_J = sg.nutation_lines(ss, rho, pulse_field, step, 12, pulse_interactions=["zeeman"], **options)[2]
        self.assertFalse(np.allclose(without_J, amplitudes))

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
