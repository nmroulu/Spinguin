"""
Tests for experiments in which the static field changes with time.
"""

import unittest
import warnings

import numpy as np
import spinguin as sg
from ._helpers import build_spin_system

# Fields at the ends of the ramps in T and the J coupling of the spin pair in Hz.
B_START = 1e-4
B_END = 1e-8
J = 222


def _spin_pair(relaxation: bool=False) -> sg.SpinSystem:
    """
    Build a coupled 1H-13C pair, with Redfield relaxation if requested.
    """

    # Set the global parameters and build the coupled pair.
    sg.parameters.default()
    sg.parameters.verbose = False
    sg.parameters.temperature = 298
    spin_system = build_spin_system(["1H", "13C"], 2)
    spin_system.J_couplings = [[0, 0], [J, 0]]

    # Relax the pair by its dipolar coupling.
    if relaxation:
        spin_system.xyz = [[0, 0, 0], [0, 0, 1.1]]
        spin_system.relaxation.theory = "redfield"
        spin_system.relaxation.tau_c = 5e-12
        spin_system.relaxation.thermalization = True

    return spin_system


def _dense(rho) -> np.ndarray:
    """
    Return a state vector as a dense one-dimensional array.
    """
    return np.asarray(rho.toarray() if hasattr(rho, "toarray") else rho).ravel()


def _constant_steps(field_at, duration: float, nsteps: int) -> list:
    """
    Describe a changing field by constant steps at the values of their midpoints.
    """
    dt = duration/nsteps
    return [sg.Step(dt, sg.Field(field_at((k + 0.5)*dt))) for k in range(nsteps)]


class TestChangingField(unittest.TestCase):

    def test_fixed_slices_equal_constant_steps(self):
        """
        Test that a ramp with a given number of slices equals the same number of constant steps.
        """

        # Describe a linear ramp both ways.
        spin_system = _spin_pair()
        duration = 5e-3
        ramp = sg.Experiment(sg.Initial(field=B_START), sg.Ramp(duration, B_END, slices=50))
        field_at = lambda time: B_START + (B_END - B_START)*time/duration
        steps = sg.Experiment(sg.Initial(field=B_START), *_constant_steps(field_at, duration, 50))

        # The final states agree.
        result = sg.simulate(spin_system, ramp)
        reference = sg.simulate(spin_system, steps)
        np.testing.assert_allclose(_dense(result.state), _dense(reference.state), rtol=0, atol=1e-12)
        self.assertEqual(result.slices, [50])

    def test_automatic_slices_reach_the_tolerance(self):
        """
        Test the automatic number of slices against a much finer one, for all shapes and for a function of time.
        """

        spin_system = _spin_pair()
        duration = 5e-3
        field_at = lambda time: B_START + (B_END - B_START)*time/duration
        builders = [
            lambda slices: sg.Ramp(duration, B_END, slices=slices),
            lambda slices: sg.Ramp(duration, B_END, shape="cosine", slices=slices),
            lambda slices: sg.Ramp(duration, B_END, shape="exponential", tau=1e-3, slices=slices),
            lambda slices: sg.Ramp(duration, B_END, shape=lambda u: u**2, slices=slices),
            lambda slices: sg.Step(duration, sg.Field(field_at), slices=slices),
        ]
        for build in builders:
            result = sg.simulate(spin_system, sg.Experiment(sg.Initial(field=B_START), build(None)))
            reference = sg.simulate(spin_system, sg.Experiment(sg.Initial(field=B_START), build(20000)))

            # Compare without the unit operator, relative to the size of the state.
            difference = _dense(result.state)[1:] - _dense(reference.state)[1:]
            self.assertLess(np.linalg.norm(difference)/np.linalg.norm(_dense(reference.state)[1:]), 1e-4)

    def test_held_field_and_records(self):
        """
        Test that a ramp starts from the held field and holds its end, and that the fields are recorded.
        """

        spin_system = _spin_pair()
        experiment = sg.Experiment(
            sg.Initial(field=B_START),
            sg.Ramp(2e-3, 3e-5, slices=20),
            sg.Ramp(2e-3, B_END, start=2e-5, slices=20),
            sg.Delay(1e-3),
        )
        result = sg.simulate(spin_system, experiment, record_points=4)

        # The first ramp starts from the initial field, the second from its own start, and the delay holds the end.
        expected = [B_START]
        expected += list(np.linspace(B_START, 3e-5, 5)[1:])
        expected += list(np.linspace(2e-5, B_END, 5)[1:])
        expected += [B_END]*4
        np.testing.assert_allclose(result.trajectory_fields[:, 2], expected, rtol=1e-12)

        # The experiment has no static field.
        self.assertIsNone(experiment.static_field)
        self.assertIn("changes", experiment.describe())

    def test_rounding_of_a_field_function(self):
        """
        Test that the rounding error of a field function is not held as a field.
        """

        field = sg.Field(lambda time: (2e-6*np.sin(np.pi*time), 0, 1e-6))
        np.testing.assert_array_equal(field.final(1.0), [0, 0, 1e-6])

    def test_interpolated_relaxation(self):
        """
        Test the relaxation of a ramp against constant steps that build their own relaxation superoperators.
        """

        spin_system = _spin_pair(relaxation=True)
        duration = 0.05
        ramp = sg.Experiment(sg.Initial(field=2.0), sg.Ramp(duration, 1e-3, slices=40))
        field_at = lambda time: 2.0 + (1e-3 - 2.0)*time/duration
        steps = sg.Experiment(sg.Initial(field=2.0), *_constant_steps(field_at, duration, 40))
        result = sg.simulate(spin_system, ramp)
        reference = sg.simulate(spin_system, steps)
        difference = _dense(result.state)[1:] - _dense(reference.state)[1:]
        self.assertLess(np.linalg.norm(difference)/np.linalg.norm(_dense(reference.state)[1:]), 1e-5)
        self.assertTrue(any("quasi-static" in text for text in result.approximations))

    def test_warning_for_a_fast_change(self):
        """
        Test the warning when the field changes strongly within the correlation time.
        """

        spin_system = _spin_pair(relaxation=True)
        spin_system.relaxation.tau_c = 1e-7
        experiment = sg.Experiment(sg.Initial(field=2.0), sg.Ramp(1e-6, 0, slices=8))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            sg.simulate(spin_system, experiment)
        self.assertTrue(any("correlation time" in str(warning.message) for warning in caught))

    def test_checks(self):
        """
        Test the checks of the ramp and of a step with a changing field.
        """

        sg.parameters.default()
        sg.parameters.verbose = False
        changing = sg.Field(lambda time: time)
        for construct in (
            lambda: sg.Ramp(1e-3, 0, shape="parabola"),
            lambda: sg.Ramp(1e-3, 0, shape="exponential"),
            lambda: sg.Ramp(1e-3, 0, tau=1e-3),
            lambda: sg.Ramp(1e-3, 0, shape=lambda u: 2*u),
            lambda: sg.Ramp(0, 0),
            lambda: sg.Step(1e-3, changing, sg.Drive("1H", nu1=1e3)),
            lambda: sg.Step(1e-3, sg.Field(1.0), slices=10),
        ):
            with self.assertRaises(ValueError):
                construct()

        # A rotating frame is not defined for a ramp.
        spin_system = _spin_pair()
        experiment = sg.Experiment(sg.Initial(field=1.0), sg.Ramp(1e-3, 2.0), frame={"1H": 0.0})
        with self.assertRaises(ValueError):
            sg.simulate(spin_system, experiment)


if __name__ == "__main__":
    unittest.main()
