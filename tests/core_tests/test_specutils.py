"""
Tests for the spectral utilities and the choice between ppm and Hz for the
frequency axis.
"""

import unittest

import numpy as np

import spinguin as sg
from ._helpers import build_spin_system

class TestSpecutils(unittest.TestCase):
    """
    Test the conversions between ppm and Hz and the spectral axis.
    """

    def test_offset_to_chemical_shift(self):
        """
        Test the conversion of an offset in Hz to ppm against the Larmor
        frequency, for both signs of the gyromagnetic ratio and two fields.
        """
        # Set the global parameters.
        sg.parameters.default()

        for isotope in ["1H", "15N"]:
            for B in [1.0, 9.4]:

                # Compute the offset of 1 ppm in Hz from the gyromagnetic ratio.
                offset = abs(sg.gamma(isotope, "Hz")) * B * 1e-6

                # Check that the offset converts back to 1 ppm.
                delta = sg.offset_to_chemical_shift(offset, isotope, B=B)
                self.assertAlmostEqual(delta, 1.0, places=12)

    def test_spectral_width_to_dwell_time(self):
        """
        Test that a spectral width in Hz gives the dwell time 1/SW and agrees
        with the equivalent width in ppm.
        """
        # Set the global parameters.
        sg.parameters.default()
        sg.parameters.magnetic_field = 9.4

        # Check the dwell time of a spectral width in Hz.
        dt_hz = sg.spectral_width_to_dwell_time(500.0, unit="Hz")
        self.assertAlmostEqual(dt_hz, 1/500.0, places=15)

        # Check that the equivalent width in ppm gives the same dwell time.
        width_ppm = sg.offset_to_chemical_shift(500.0, "13C")
        dt_ppm = sg.spectral_width_to_dwell_time(width_ppm, "13C")
        self.assertAlmostEqual(dt_ppm, dt_hz, places=15)

        # Check that a width in ppm requires the isotope.
        with self.assertRaises(ValueError):
            sg.spectral_width_to_dwell_time(1.0)

        # Check that an invalid unit is rejected.
        with self.assertRaises(ValueError):
            sg.spectral_width_to_dwell_time(500.0, unit="MHz")

    def test_rotating_frame_hz(self):
        """
        Test that rotating frames with centre frequencies in Hz equal those
        with the equivalent centre frequencies in ppm.
        """
        # Set the global parameters.
        sg.parameters.default()
        sg.parameters.magnetic_field = 1.0
        sg.parameters.temperature = 295

        # Make a heteronuclear spin system with shifts and a coupling.
        ss = build_spin_system(["1H", "15N"], 2)
        ss.chemical_shifts = [3.0, -100.0]
        ss.J_couplings = [
            [0,   0],
            [-90, 0],
        ]

        # Build the Liouvillian in the laboratory frame.
        H = sg.hamiltonian(ss)
        L = sg.liouvillian(H)

        # Define the centre frequencies in ppm and their equivalents in Hz.
        centres_ppm = [2.0, -95.0]
        centres_hz = [
            centre * abs(sg.gamma(isotope, "Hz")) * 1e-6
            for isotope, centre in zip(["1H", "15N"], centres_ppm)
        ]

        # Transform the Liouvillian with both units.
        L_ppm = sg.rotating_frame(ss, L, ["1H", "15N"], centres_ppm)
        L_hz = sg.rotating_frame(ss, L, ["1H", "15N"], centres_hz, unit="Hz")

        # Check that the two rotating-frame Liouvillians agree.
        L_ppm = L_ppm.toarray() if hasattr(L_ppm, "toarray") else L_ppm
        L_hz = L_hz.toarray() if hasattr(L_hz, "toarray") else L_hz
        np.testing.assert_allclose(
            L_hz, L_ppm, rtol=0, atol=1e-12*np.abs(L_ppm).max()
        )

    def test_spectral_axis(self):
        """
        Test the peak position on the spectral axis in ppm and in Hz for a
        single spin, for both signs of the gyromagnetic ratio and two fields.
        """
        # Set the global parameters.
        sg.parameters.default()
        sg.parameters.verbose = False
        sg.parameters.temperature = 295

        # Define the chemical shift of the spin and the receiver centre (ppm).
        shift = 2.0
        centre_ppm = 1.0
        npoints = 1024

        for isotope in ["1H", "15N"]:
            for B in [1.0, 9.4]:
                sg.parameters.magnetic_field = B

                # Make a single spin with phenomenological relaxation.
                ss = build_spin_system([isotope], 1)
                ss.chemical_shifts = [shift]
                ss.relaxation.theory = "phenomenological"
                ss.relaxation.T1 = [10.0]
                ss.relaxation.T2 = [0.5]
                ss.relaxation.thermalization = True

                # Convert 1 ppm of the isotope at this field to Hz.
                ppm_in_hz = abs(sg.gamma(isotope, "Hz")) * B * 1e-6

                # Cover four times the offset of the peak from the centre.
                width_hz = 4 * ppm_in_hz * (shift - centre_ppm)
                dt = sg.spectral_width_to_dwell_time(width_hz, unit="Hz")
                grid = 1 / (npoints*dt)

                # Acquire with the receiver centre in ppm and in Hz.
                fid_ppm = sg.sequences.pulse_and_acquire(
                    ss, isotope, centre_ppm, npoints, dt, 90
                )
                fid_hz = sg.sequences.pulse_and_acquire(
                    ss, isotope, centre_ppm*ppm_in_hz, npoints, dt, 90,
                    unit="Hz"
                )

                # Check that both units give the same free induction decay.
                np.testing.assert_allclose(
                    fid_hz, fid_ppm, rtol=0, atol=1e-9*np.abs(fid_ppm).max()
                )

                # Locate the peak in the spectrum.
                freqs, spec = sg.spectrum(fid_ppm, dt)
                k = np.argmax(np.abs(spec))

                # Check the peak position on the ppm axis.
                axis_ppm = sg.spectral_axis(freqs, isotope, centre_ppm)
                self.assertAlmostEqual(
                    axis_ppm[k], shift, delta=grid/ppm_in_hz
                )

                # Check the peak position on the Hz axis.
                axis_hz = sg.spectral_axis(
                    freqs, isotope, centre_ppm*ppm_in_hz, unit="Hz"
                )
                self.assertAlmostEqual(
                    axis_hz[k], shift*ppm_in_hz, delta=grid
                )

        # Check that an invalid unit is rejected.
        with self.assertRaises(ValueError):
            sg.spectral_axis(freqs, "1H", 0.0, unit="MHz")

    def test_spectrum_zero_fill(self):
        """
        Test that zero filling equals padding the signal with zeros, keeps the points of the original frequency grid
        and refuses a length shorter than the signal.
        """
        # Build a decaying complex signal.
        dt = 1e-3
        t = sg.time_axis(128, dt)
        signal = np.exp((2j*np.pi*50 - 20)*t)

        # Compare with the transform of the explicitly padded signal.
        freqs, spec = sg.spectrum(signal, dt, zero_fill=512)
        freqs_ref, spec_ref = sg.spectrum(np.pad(signal, (0, 384)), dt)
        np.testing.assert_allclose(freqs, freqs_ref)
        np.testing.assert_allclose(spec, spec_ref, atol=1e-12)

        # Every fourth point lies on the grid of the unpadded spectrum.
        freqs_short, spec_short = sg.spectrum(signal, dt)
        np.testing.assert_allclose(freqs[::4], freqs_short)
        np.testing.assert_allclose(spec[::4], spec_short, atol=1e-12)

        # Check that a length that would truncate the signal is rejected.
        with self.assertRaises(ValueError):
            sg.spectrum(signal, dt, zero_fill=64)

    def test_zero_field(self):
        """
        Test that the helpers tied to the Larmor frequency refuse zero field, and that the rotating frame in ppm leaves
        the propagator unchanged there.
        """
        # Set the global parameters to zero field.
        sg.parameters.default()
        sg.parameters.verbose = False
        sg.parameters.magnetic_field = 0

        # Build a J-coupled spin pair and its laboratory-frame propagator.
        ss = build_spin_system(["1H", "13C"], 2)
        ss.chemical_shifts = [2.0, 50.0]
        ss.J_couplings = [[0, 0], [140, 0]]
        L = -1j * sg.hamiltonian(ss)
        P = sg.propagator(L, 1e-3)

        # Check that a conversion from Hz to ppm is refused, also for a zero offset.
        for offset in [0.0, 5.0]:
            with self.assertRaises(ValueError):
                sg.offset_to_chemical_shift(offset, "1H")

        # Check that a spectral width is refused in ppm but accepted in Hz.
        with self.assertRaises(ValueError):
            sg.spectral_width_to_dwell_time(1.0, "1H")
        self.assertAlmostEqual(sg.spectral_width_to_dwell_time(500.0, unit="Hz"), 1/500.0, places=15)

        # Check that the spectral axis is refused in both units.
        for unit in ["ppm", "Hz"]:
            with self.assertRaises(ValueError):
                sg.spectral_axis(np.arange(3.0), "1H", 0.0, unit=unit)

        # Check that the rotating-frame Liouvillian is refused in both units.
        for unit in ["ppm", "Hz"]:
            with self.assertRaises(ValueError):
                sg.rotating_frame(ss, L, "1H", 0.0, unit=unit)

        # Check that the propagator transformation is refused in Hz.
        with self.assertRaises(ValueError):
            sg.propagator_to_rotframe(ss, P, 1e-3, {"1H": 0.0}, unit="Hz")

        # Check that the transformation in ppm leaves the propagator unchanged.
        P_rot = sg.propagator_to_rotframe(ss, P, 1e-3, {"1H": 2.0})
        self.assertLess(abs(P_rot - P).max(), 1e-12)
