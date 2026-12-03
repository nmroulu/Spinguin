"""
Tests for the description and simulation of experiments.
"""

import unittest

import numpy as np
import scipy.constants as const
import spinguin as sg
from spinguin._core._experiment import _frame_frequencies, _to_rotating_frame
from ._helpers import build_spin_system


class TestExperiment(unittest.TestCase):

    def test_dc_pulse_isotope_dependent_angles(self):
        """
        Test a dc pulse at zero field against the analytic rotation, where each isotope rotates by its own angle.
        """

        # Set the global parameters and build two uncoupled spins of different isotopes.
        sg.parameters.default()
        sg.parameters.verbose = False
        ss = build_spin_system(["1H", "13C"], 2)

        # Choose a dc pulse that rotates the proton by 90 degrees about x.
        tp = 1e-3
        B_pulse = (np.pi / 2) / (abs(sg.gamma("1H", "rad/s")) * tp)

        # Prepare Iz of both spins, apply the dc pulse and measure at zero field.
        exp = sg.Experiment(
            sg.Initial("I(z,0)+I(z,1)"),
            sg.SetField((0, 0, 0)),
            sg.SetField((B_pulse, 0, 0)),
            sg.Delay(tp),
            sg.SetField((0, 0, 0)),
            sg.Acquire("I(z,0)", dwell=1e-3, npoints=2),
        )
        rho_0 = sg.state(ss, "I(z,0)+I(z,1)")
        norm = sg.measure(ss, rho_0, "I(z,0)")
        result = sg.simulate(ss, exp)
        self.assertAlmostEqual(result.signal[0].real / norm, 0, places=8)

        # Measure the transverse and longitudinal components of both spins in the same way.
        for spin, isotope in enumerate(["1H", "13C"]):

            # The rotation angle of the spin about x follows from its gyromagnetic ratio, H = omega I_x with
            # omega = -gamma B, so that Iz -> Iz cos(omega t) and Iy -> -Iz sin(omega t).
            omega_t = -sg.gamma(isotope, "rad/s") * B_pulse * tp
            exp_z = sg.Experiment(*exp.elements[:-1], sg.Acquire(f"I(z,{spin})", dwell=1e-3, npoints=1))
            exp_y = sg.Experiment(*exp.elements[:-1], sg.Acquire(f"I(y,{spin})", dwell=1e-3, npoints=1))
            self.assertAlmostEqual(sg.simulate(ss, exp_z).signal[0].real / norm, np.cos(omega_t), places=8)
            self.assertAlmostEqual(sg.simulate(ss, exp_y).signal[0].real / norm, -np.sin(omega_t), places=8)

    def test_sudden_drop_against_hilbert_space(self):
        """
        Test the evolution after a sudden field drop from thermal equilibrium against a Hilbert-space calculation.
        """

        # Set the global parameters and build a coupled heteronuclear spin pair.
        sg.parameters.default()
        sg.parameters.verbose = False
        sg.parameters.temperature = 300
        B_0 = 2.0
        J = 140
        ss = build_spin_system(["1H", "13C"], 2)
        ss.J_couplings = [[0, 0], [J, 0]]

        # Drop the field to a small value along a tilted direction and observe the polarisation of the proton.
        B_low = np.array([30e-9, 0, 50e-9])
        dwell = 1e-3
        npoints = 60
        exp = sg.Experiment(
            sg.Initial(field=B_0),
            sg.SetField(B_low),
            sg.Acquire("I(z,0)", dwell=dwell, npoints=npoints),
        )
        result = sg.simulate(ss, exp)

        # Build the spin operators and Hamiltonians in Hilbert space.
        pauli = [
            np.array([[0, 1], [1, 0]]) / 2,
            np.array([[0, -1j], [1j, 0]]) / 2,
            np.array([[1, 0], [0, -1]]) / 2,
        ]
        I = [[np.kron(op, np.eye(2)) for op in pauli], [np.kron(np.eye(2), op) for op in pauli]]
        gammas = ss.gammas

        def hamiltonian(B):
            H = sum(-gammas[k] * B[a] * I[k][a] for k in range(2) for a in range(3))
            return H + 2 * np.pi * J * sum(I[0][a] @ I[1][a] for a in range(3))

        # The initial state is the Boltzmann state at the polarising field.
        H_0 = hamiltonian([0, 0, B_0])
        beta = const.hbar / (const.k * 300)
        w, v = np.linalg.eigh(H_0)
        rho_0 = v @ np.diag(np.exp(-beta * w)) @ v.conj().T
        rho_0 = rho_0 / np.trace(rho_0)

        # Evolve at the low field and measure the proton polarisation.
        w, v = np.linalg.eigh(hamiltonian(B_low))
        reference = []
        for n in range(npoints):
            U = v @ np.diag(np.exp(-1j * w * dwell * n)) @ v.conj().T
            reference.append(np.trace(I[0][2] @ U @ rho_0 @ U.conj().T).real)
        reference = np.array(reference)

        # The signal agrees with the Hilbert-space result, up to the normalisation of the measurement.
        scale = result.signal[0].real / reference[0]
        np.testing.assert_allclose(result.signal.real / scale, reference, rtol=0, atol=1e-6 * np.abs(reference).max())

    def test_matches_pulse_and_acquire(self):
        """
        Test that the rotating-frame experiment reproduces the pulse-and-acquire sequence at high field.
        """

        # Set the global parameters and build a coupled proton pair with relaxation.
        sg.parameters.default()
        sg.parameters.verbose = False
        sg.parameters.magnetic_field = 9.4
        sg.parameters.temperature = 295
        ss = build_spin_system(["1H", "1H"], 2)
        ss.chemical_shifts = [2.0, 3.0]
        ss.J_couplings = [[0, 0], [7, 0]]
        ss.relaxation.theory = "phenomenological"
        ss.relaxation.T1 = [5.0, 5.0]
        ss.relaxation.T2 = [0.5, 0.5]
        ss.relaxation.thermalization = True

        # Simulate with the existing sequence and with the experiment description.
        npoints = 256
        dwell = 1e-3
        fid_ref = sg.sequences.pulse_and_acquire(ss, "1H", 2.5, npoints, dwell, 90)
        exp = sg.Experiment(
            sg.Initial(),
            sg.Rotate("1H", 90, phase=90),
            sg.Acquire("I(-,0)+I(-,1)", dwell=dwell, npoints=npoints),
            frame={"1H": 2.5},
        )
        result = sg.simulate(ss, exp)

        # The two agree, because the frame is applied exactly in both.
        np.testing.assert_allclose(result.signal, fid_ref, rtol=0, atol=1e-6 * np.abs(fid_ref).max())

    def test_static_field_and_elements(self):
        """
        Test the report of the static field, the flattening of blocks and the checks of the elements.
        """

        # A constant field is reported, and a changing one is not.
        sg.parameters.default()
        sg.parameters.verbose = False
        constant = sg.Experiment(sg.Initial(field=1.0), sg.Delay(1e-3), sg.Acquire("I(z,0)", 1e-3, 2))
        self.assertTrue(np.array_equal(constant.static_field, [0, 0, 1.0]))
        changing = sg.Experiment(sg.Initial(field=1.0), sg.SetField(0), sg.Delay(1e-3))
        self.assertIsNone(changing.static_field)

        # The default field is the global field.
        sg.parameters.magnetic_field = 2.0
        default = sg.Experiment(sg.Delay(1e-3))
        self.assertTrue(np.array_equal(default.static_field, [0, 0, 2.0]))

        # The thermal equilibrium is the initial state if none is given, and the initial state can only be first.
        self.assertIsInstance(sg.Experiment(sg.Delay(1e-3)).elements[0], sg.Initial)
        with self.assertRaises(ValueError):
            sg.Experiment(sg.Delay(1e-3), sg.Initial("I(z,0)"))

        # Lists and repetitions are flattened in order.
        block = [sg.Delay(1e-3), sg.Delay(2e-3)]
        flat = sg.Experiment(block, sg.Repeat(3, block))
        self.assertEqual([step.duration for step in flat.elements[1:]], [1e-3, 2e-3] * 4)

        # A drive needs the amplitude, a frame, and an unknown element is rejected.
        with self.assertRaises(ValueError):
            sg.Drive("1H")
        with self.assertRaises(ValueError):
            sg.Experiment("not an element")
        ss = build_spin_system(["1H"], 1)
        with self.assertRaises(ValueError):
            sg.simulate(ss, sg.Experiment(sg.Initial("I(z,0)"), sg.Pulse("1H", 90, nu1=1e3)))

    def test_finite_pulse_equals_ideal_rotation_on_resonance(self):
        """
        Test that a finite on-resonance pulse equals the ideal rotation, and that the nutation follows nu1.
        """

        # Set the global parameters and build a single proton at 9.4 T.
        sg.parameters.default()
        sg.parameters.verbose = False
        sg.parameters.magnetic_field = 9.4
        sg.parameters.temperature = 295
        ss = build_spin_system(["1H"], 1)
        ss.chemical_shifts = [2.0]
        acquire = sg.Acquire("I(-,0)", dwell=1e-3, npoints=8)

        # A 90 degree pulse of 20 kHz on resonance, with the phase of the ideal rotation, gives the same signal.
        finite = sg.Experiment(sg.Initial(), sg.Pulse("1H", 90, nu1=20e3, phase=90), acquire, frame={"1H": 2.0})
        ideal = sg.Experiment(sg.Initial(), sg.Rotate("1H", 90, phase=90), acquire, frame={"1H": 2.0})
        signal_finite = sg.simulate(ss, finite).signal
        signal_ideal = sg.simulate(ss, ideal).signal
        np.testing.assert_allclose(signal_finite, signal_ideal, rtol=0, atol=1e-6 * np.abs(signal_ideal).max())

        # The duration of a pulse is the flip angle divided by 360 nu1.
        self.assertAlmostEqual(sg.Pulse("1H", 90, nu1=20e3).duration, 12.5e-6)

        # A 180 degree pulse inverts the longitudinal polarisation, which is read through a 90 degree pulse.
        inverted = sg.Experiment(
            sg.Initial(), sg.Pulse("1H", 180, nu1=20e3), sg.Rotate("1H", 90, phase=90), acquire, frame={"1H": 2.0}
        )
        signal_inverted = sg.simulate(ss, inverted).signal
        np.testing.assert_allclose(signal_inverted, -signal_ideal, rtol=1e-6, atol=1e-9 * np.abs(signal_ideal).max())

    def test_drive_selectivity_warning(self):
        """
        Test that a drive that is strong compared to the offset of another isotope gives a warning.
        """

        # Build a proton and a carbon at a low field, where the offset between them is small.
        sg.parameters.default()
        sg.parameters.verbose = False
        sg.parameters.magnetic_field = 1e-4
        sg.parameters.temperature = 295
        ss = build_spin_system(["1H", "13C"], 2)
        exp = sg.Experiment(sg.Initial("I(z,0)"), sg.Pulse("1H", 90, nu1=1e3), frame={"1H": 0.0, "13C": 0.0})
        with self.assertWarns(UserWarning):
            sg.simulate(ss, exp)

    def test_acquire_list_of_observables(self):
        """
        Test that a list of observables gives one row for each operator, equal to the separate acquisitions.
        """

        # Build a coupled pair at zero field and prepare Iz of the first spin.
        sg.parameters.default()
        sg.parameters.verbose = False
        ss = build_spin_system(["1H", "13C"], 2)
        ss.J_couplings = [[0, 0], [140, 0]]
        observables = ["I(z,0)", "I(z,1)", "I(x,0)"]

        # Acquire the three observables together and separately.
        together = sg.simulate(
            ss, sg.Experiment(sg.Initial("I(z,0)", field=0), sg.Acquire(observables, 1e-3, 20))
        ).signal
        self.assertEqual(together.shape, (3, 20))
        for row, observable in enumerate(observables):
            alone = sg.simulate(
                ss, sg.Experiment(sg.Initial("I(z,0)", field=0), sg.Acquire(observable, 1e-3, 20))
            ).signal
            np.testing.assert_allclose(together[row], alone, rtol=0, atol=1e-12)

    def test_heteronuclear_rotating_frame_against_laboratory_frame(self):
        """
        Test that the demodulated signal of a heteronuclear system in the rotating frame equals the laboratory-frame
        signal demodulated with the carrier phase, so that the frame is an exact change of variables.
        """

        # Build a 13C-1H pair at 1 T with a J coupling, without relaxation.
        sg.parameters.default()
        sg.parameters.verbose = False
        sg.parameters.magnetic_field = 1.0
        sg.parameters.temperature = 295
        ss = build_spin_system(["13C", "1H"], 2)
        ss.chemical_shifts = [1.0, 2.0]
        ss.J_couplings = [[0, 0], [140, 0]]

        # Simulate an ideal pulse on the carbon in both frames, with a dwell time that resolves the laboratory signal.
        dwell = 1e-8
        npoints = 400
        centre = 1.5
        lab = sg.simulate(ss, sg.Experiment(sg.Initial(), sg.Rotate("13C", 90, phase=90),
                                            sg.Acquire("I(-,0)", dwell, npoints))).signal
        rot = sg.simulate(ss, sg.Experiment(sg.Initial(), sg.Rotate("13C", 90, phase=90),
                                            sg.Acquire("I(-,0)", dwell, npoints), frame={"13C": centre})).signal

        # The frequency of the carrier is the resonance frequency at the centre shift.
        omega_c = sg.resonance_frequency("13C", delta=centre, unit="rad/s")
        t = dwell * np.arange(npoints)
        np.testing.assert_allclose(rot, lab * np.exp(-1j * omega_c * t), rtol=0, atol=1e-9 * np.abs(lab).max())

    def test_audit_checks(self):
        """
        Test the checks of the elements, the frame and the describe text without a field.
        """

        # A drive needs a positive duration, and the unit of the frame is checked.
        sg.parameters.default()
        sg.parameters.verbose = False
        with self.assertRaises(ValueError):
            sg.Step(0.0, sg.Drive("1H", nu1=1e3))
        with self.assertRaises(ValueError):
            sg.Experiment(sg.Delay(1e-3), unit="rad")

        # The description does not fail when no field is set anywhere.
        self.assertIn("not set", sg.Experiment(sg.Delay(1e-3)).describe())

        # A rotating frame needs its isotopes in the spin system and a constant field.
        sg.parameters.magnetic_field = 1.0
        sg.parameters.temperature = 295
        ss = build_spin_system(["1H"], 1)
        with self.assertRaises(ValueError):
            sg.simulate(ss, sg.Experiment(sg.Initial(), sg.Acquire("I(-,0)", 1e-3, 2), frame={"13C": 0.0}))
        changing = sg.Experiment(sg.Initial(), sg.SetField(2.0), sg.Acquire("I(-,0)", 1e-3, 2), frame={"1H": 0.0})
        with self.assertRaises(ValueError):
            sg.simulate(ss, changing)

    def test_rotated_relaxation_needs_invariant_basis(self):
        """
        Test that a relaxation superoperator is not rotated in a basis truncated by coherence order.
        """

        # Build a proton pair with a basis truncated to zero-quantum coherence.
        sg.parameters.default()
        sg.parameters.verbose = False
        sg.parameters.temperature = 295
        ss = build_spin_system(["1H", "1H"], 2)
        ss.relaxation.theory = "phenomenological"
        ss.relaxation.T1 = [1.0, 1.0]
        ss.relaxation.T2 = [0.5, 0.5]
        ss.relaxation.thermalization = False
        L = sg.liouvillian(sg.hamiltonian(ss, B=1.0), sg.relaxation(ss, B=1.0))
        ss.basis.truncate_by_coherence([0], L)

        # A field along z is fine, and a tilted field is refused.
        sg.relaxation(ss, B=[0, 0, 1.0])
        with self.assertRaises(ValueError):
            sg.relaxation(ss, B=[1.0, 0, 1.0])

    def test_off_resonance_nutation(self):
        """
        Test the finite pulse off resonance against the analytic nutation, Mz = (D^2 + w1^2 cos(W t)) / W^2.
        """

        # Build a single proton at 9.4 T and a drive of 5 kHz, with the frame centre 0.5 ppm away from the proton.
        sg.parameters.default()
        sg.parameters.verbose = False
        sg.parameters.magnetic_field = 9.4
        sg.parameters.temperature = 295
        ss = build_spin_system(["1H"], 1)
        ss.chemical_shifts = [2.0]
        centre = 1.5
        offset = abs(sg.gamma("1H", "rad/s")) * 9.4 * (2.0 - centre) * 1e-6
        omega_1 = 2 * np.pi * 5e3
        omega = np.hypot(offset, omega_1)
        norm = sg.measure(ss, sg.state(ss, "I(z,0)"), "I(z,0)")

        # Compare the longitudinal polarisation after pulses of different lengths with the analytic value.
        for duration in [20e-6, 55e-6, 130e-6]:
            experiment = sg.Experiment(
                sg.Initial("I(z,0)"), sg.Step(duration, sg.Drive("1H", nu1=5e3)), sg.Acquire("I(z,0)", 1e-3, 1),
                frame={"1H": centre},
            )
            value = sg.simulate(ss, experiment).signal[0].real / norm
            reference = (offset**2 + omega_1**2 * np.cos(omega * duration)) / omega**2
            self.assertAlmostEqual(value, reference, places=5)

    def test_record_points_follow_the_vector_model(self):
        """
        Test that the recorded states of a rotation and a delay follow the vector model, in the rotating frame.
        """

        # Build a single proton, where the rotating frame is on resonance.
        sg.parameters.default()
        sg.parameters.verbose = False
        sg.parameters.magnetic_field = 9.4
        sg.parameters.temperature = 295
        ss = build_spin_system(["1H"], 1)
        experiment = sg.Experiment(sg.Rotate("1H", 90, phase=0), sg.Delay(1e-3), frame={"1H": 0.0})

        # The initial state and ten states of each element are recorded, and nothing without the argument.
        self.assertEqual(len(sg.simulate(ss, experiment).trajectory), 0)
        result = sg.simulate(ss, experiment, record_points=10)
        self.assertEqual(len(result.trajectory), 21)
        self.assertEqual(len(result.trajectory_times), 21)

        # A rotation of 90 degrees about x takes z to -y in equal steps, and the delay leaves an on-resonance spin.
        components = sg.visualisation.vector_components(
            ss, result.trajectory, ["I(x,0)", "I(y,0)", "I(z,0)"]
        )
        angles = np.radians(9 * np.arange(11))
        np.testing.assert_allclose(components[:11, 1], -components[0, 2] * np.sin(angles), atol=1e-10)
        np.testing.assert_allclose(components[:11, 2], components[0, 2] * np.cos(angles), atol=1e-10)
        np.testing.assert_allclose(components[11:, 1], components[10, 1], atol=1e-8)

    def test_simultaneous_rotations_are_recorded_together(self):
        """
        Test that rotations of different isotopes directly after each other are recorded as one group, in which both
        isotopes turn at the same time.
        """

        # Build a proton and a carbon at a low field and rotate both, by different angles about x.
        sg.parameters.default()
        sg.parameters.verbose = False
        sg.parameters.magnetic_field = 1e-4
        sg.parameters.temperature = 295
        ss = build_spin_system(["1H", "13C"], 2)
        experiment = sg.Experiment(sg.Rotate("1H", 90), sg.Rotate("13C", 60), sg.Delay(1e-3), sg.Rotate("1H", 10))
        result = sg.simulate(ss, experiment, record_points=6)

        # The group takes six points under its first element, and the later rotation of the proton is a group of its
        # own.
        self.assertEqual(list(result.trajectory_elements), [0] + [1] * 6 + [3] * 6 + [4] * 6)
        np.testing.assert_allclose(result.trajectory_progress[:8], [1, 1 / 6, 2 / 6, 3 / 6, 4 / 6, 5 / 6, 1, 1 / 6])

        # In the middle of the group the proton has turned by 45 degrees and the carbon by 30 degrees.
        operators = ["I(y,0)", "I(z,0)"]
        halfway = sg.visualisation.vector_components(ss, [result.trajectory[3]], operators, quantity="amplitude")[0]
        start = sg.visualisation.vector_components(ss, [result.trajectory[0]], operators, quantity="amplitude")[0]
        np.testing.assert_allclose(halfway, [-start[1] * np.sin(np.radians(45)), start[1] * np.cos(np.radians(45))],
                                   atol=1e-10)
        operators = ["I(y,1)", "I(z,1)"]
        halfway = sg.visualisation.vector_components(ss, [result.trajectory[3]], operators, quantity="amplitude")[0]
        start = sg.visualisation.vector_components(ss, [result.trajectory[0]], operators, quantity="amplitude")[0]
        np.testing.assert_allclose(halfway, [-start[1] * np.sin(np.radians(30)), start[1] * np.cos(np.radians(30))],
                                   atol=1e-10)

    def test_recorded_states_end_at_the_final_state_in_the_rotating_frame(self):
        """
        Test that the last recorded state is the final state transformed to the rotating frame, also when the carriers
        are off resonance and the rotation comes after a delay.
        """

        # Build a coupled carbon-proton pair with offsets from the carriers.
        sg.parameters.default()
        sg.parameters.verbose = False
        sg.parameters.magnetic_field = 9.4
        sg.parameters.temperature = 295
        ss = build_spin_system(["13C", "1H"], 2)
        ss.chemical_shifts = [1.8, 2.0]
        ss.J_couplings = [[0, 0], [140, 0]]
        frame = {"1H": 1.9, "13C": 1.5}

        # Compare an experiment that ends with a drive and one that ends with a rotation after a delay.
        omega = _frame_frequencies(ss, 9.4, frame, "ppm")
        for last in [sg.Pulse("1H", 90, nu1=50e3), sg.Rotate("13C", 70, phase=120)]:
            experiment = sg.Experiment(
                sg.Rotate("1H", 90, phase=30), sg.Delay(3.3e-3), sg.Rotate("13C", 70, phase=120), sg.Delay(1.1e-3),
                last, frame=frame,
            )
            result = sg.simulate(ss, experiment, record_points=7)
            self.assertEqual(len(result.trajectory), 1 + 7 * 5)

            # Transform the final state to the rotating frame at the total time.
            expected = _to_rotating_frame(result.state, omega, result.trajectory_times[-1])
            np.testing.assert_allclose(
                np.asarray(result.trajectory[-1].todense() if hasattr(result.trajectory[-1], "todense")
                           else result.trajectory[-1]),
                np.asarray(expected.todense() if hasattr(expected, "todense") else expected),
                atol=1e-12,
            )

    def test_finite_pulse_after_delay_in_heteronuclear_system(self):
        """
        Test that the phase of a finite pulse after a delay is consistent with the ideal rotation in a heteronuclear
        system, which checks the bookkeeping of the absolute time of the rotating frame.
        """

        # Build a coupled carbon-proton pair with relaxation and a rotating frame for both isotopes.
        sg.parameters.default()
        sg.parameters.verbose = False
        sg.parameters.magnetic_field = 9.4
        sg.parameters.temperature = 295
        ss = build_spin_system(["13C", "1H"], 2)
        ss.chemical_shifts = [1.8, 2.0]
        ss.J_couplings = [[0, 0], [140, 0]]
        ss.relaxation.theory = "phenomenological"
        ss.relaxation.T1 = [10.0, 10.0]
        ss.relaxation.T2 = [1.0, 1.0]
        ss.relaxation.thermalization = True

        # The proton pulse comes after a delay that is not a multiple of any period.
        signals = []
        for pulse in [sg.Pulse("1H", 90, nu1=100e3, phase=90), sg.Rotate("1H", 90, phase=90)]:
            experiment = sg.Experiment(
                sg.Initial(), sg.Delay(3.3e-3), pulse, sg.Delay(1.1e-3), sg.Rotate("13C", 90, phase=90),
                sg.Acquire("I(-,0)", 1e-3, 64), frame={"1H": 2.0, "13C": 1.8},
            )
            signals.append(sg.simulate(ss, experiment).signal)

        # The 2.5 us pulse differs from the ideal rotation only by the evolution of J during the pulse.
        np.testing.assert_allclose(signals[0], signals[1], rtol=0, atol=1e-4 * np.abs(signals[1]).max())
