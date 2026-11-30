"""
Spectral utilities for common NMR post-processing tasks.

This module provides helper functions for resonance-frequency evaluation,
Fourier transformation, chemical-shift conversion, and construction of
uniformly sampled time axes.
"""

from typing import Literal

import numpy as np

from spinguin._core._interactions import resonance_frequency
from spinguin._core._nmr_isotopes import gamma
from spinguin._core._parameters import parameters
from spinguin._core._validation import require


def fourier_transform(
    signal: np.ndarray,
    dt: float,
    normalize: bool=True,
    zero_fill: int | None=None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute the discrete Fourier transform of a time-domain signal.

    The returned frequency axis and transformed signal are both shifted so that
    zero frequency is centred in the output arrays.

    Parameters
    ----------
    signal : ndarray
        Input signal in the time domain.
    dt : float
        Time step between consecutive samples in the signal.
    normalize : bool, default=True
        Whether to normalise the Fourier transform.
    zero_fill : int, default=None
        Total number of points after zero filling, at least the number of points of the signal. The signal is
        padded with zeros before the transform, which interpolates the spectrum onto a finer frequency grid
        without adding resolution. A signal that has not decayed gives oscillations around the lines. By default
        no zeros are added.

    Returns
    -------
    freqs : ndarray
        Frequency axis corresponding to the Fourier-transformed signal.
    fft_signal : ndarray
        Fourier-transformed signal in the frequency domain. If ``normalize``
        is ``True``, the result is scaled by the sampling interval.

    Raises
    ------
    ValueError
        Raised if ``zero_fill`` is smaller than the number of points of the signal.
    """

    # Transform the signal as it is unless zero filling is requested.
    npoints = len(signal) if zero_fill is None else zero_fill

    # Refuse a length that would cut off the end of the signal.
    if npoints < len(signal):
        raise ValueError("'zero_fill' must be at least the number of points of the signal.")

    # Construct the unshifted frequency axis.
    freqs = np.fft.fftfreq(npoints, dt)

    # Evaluate the discrete Fourier transform, padding the end of the signal with zeros.
    fft_signal = np.fft.fft(signal, n=npoints)

    # Apply the sampling-interval normalisation when requested.
    if normalize:
        fft_signal = fft_signal * dt

    # Shift zero frequency to the centre of the arrays.
    freqs = np.fft.fftshift(freqs)
    fft_signal = np.fft.fftshift(fft_signal)

    return freqs, fft_signal


def spectrum(
    signal: np.ndarray,
    dt: float,
    normalize: bool=True,
    part: Literal["real", "imag"]="real",
    zero_fill: int | None=None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return one component of the Fourier-domain spectrum.

    Parameters
    ----------
    signal : ndarray
        Input signal in the time domain.
    dt : float
        Time step between consecutive samples in the signal.
    normalize : bool, default=True
        Whether to normalise the Fourier transform.
    part : {'real', 'imag'}
        Selects which component of the Fourier transform to return.
    zero_fill : int, default=None
        Total number of points after zero filling, at least the number of points of the signal. The signal is
        padded with zeros before the transform, which interpolates the spectrum onto a finer frequency grid
        without adding resolution. A signal that has not decayed gives oscillations around the lines. By default
        no zeros are added.

    Returns
    -------
    freqs : ndarray
        Frequency axis corresponding to the Fourier-transformed signal.
    spectrum_part : ndarray
        Selected real or imaginary component of the Fourier-domain signal.

    Raises
    ------
    ValueError
        Raised if ``part`` is invalid, or if ``zero_fill`` is smaller than the number of points of the signal.
    """

    # Compute the shifted Fourier transform of the input signal.
    freqs, fft_signal = fourier_transform(signal, dt, normalize=normalize, zero_fill=zero_fill)

    # Extract the requested component of the transformed signal.
    if part == "real":
        spectrum_part = np.real(fft_signal)
    elif part == "imag":
        spectrum_part = np.imag(fft_signal)
    else:
        raise ValueError("Invalid value for 'part'. Must be 'real' or 'imag'.")

    return freqs, spectrum_part


def frequency_to_chemical_shift(
    frequency: float | np.ndarray,
    reference_frequency: float,
    spectrometer_frequency: float,
) -> float | np.ndarray:
    """
    Convert frequencies in Hz to chemical shifts in ppm.

    Parameters
    ----------
    frequency : float or ndarray
        Frequency, or an array of frequencies, in Hz.
    reference_frequency : float
        Reference frequency in Hz.
    spectrometer_frequency : float
        Spectrometer frequency in Hz.

    Returns
    -------
    chemical_shift : float or ndarray
        Chemical shift, or an array of chemical shifts, in ppm.
    """
    # Convert the frequency offset to the chemical-shift scale.
    return (frequency - reference_frequency) / spectrometer_frequency * 1e6


def offset_to_chemical_shift(
    offset: float | np.ndarray,
    isotope: str,
    B: float | None=None,
) -> float | np.ndarray:
    """
    Convert frequency offsets in Hz from the reference frequency of an isotope
    to chemical shifts in ppm.

    The offset is measured from the resonance frequency at zero chemical shift,
    and a positive offset corresponds to a positive chemical shift for both
    signs of the gyromagnetic ratio. This is the convention of the Hz option
    of ``spectral_axis``, ``rotating_frame``, ``propagator_to_rotframe`` and
    ``pulse_and_acquire``.

    Parameters
    ----------
    offset : float or ndarray
        Frequency offset, or an array of frequency offsets, in Hz.
    isotope : str
        Nucleus symbol, for example ``'1H'``.
    B : float, default=None
        Magnetic field in T. If not supplied, the value stored in
        ``parameters.magnetic_field`` is used. It must be nonzero.

    Returns
    -------
    chemical_shift : float or ndarray
        Chemical shift, or an array of chemical shifts, in ppm.

    Raises
    ------
    ValueError
        Raised if no magnetic field is supplied and no default value has been
        configured, or if the magnetic field is zero.
    """

    # Evaluate the magnitude of the reference frequency at zero chemical shift.
    reference_frequency = np.abs(resonance_frequency(isotope, B=B))

    # Refuse zero field, where the chemical-shift scale is undefined.
    if reference_frequency == 0:
        raise ValueError("A frequency offset in Hz cannot be converted to ppm at zero magnetic field.")

    # Scale the offset by the reference frequency.
    return frequency_to_chemical_shift(offset, 0, reference_frequency)


def spectral_width_to_dwell_time(
    spectral_width: float,
    isotope: str | None=None,
    B: float | None=None,
    unit: Literal["ppm", "Hz"]="ppm",
) -> float:
    """
    Convert a spectral width in ppm or Hz to a dwell time in seconds.

    Parameters
    ----------
    spectral_width : float
        Spectral width in the unit given by ``unit``.
    isotope : str, default=None
        Nucleus symbol, for example ``'1H'``. Required when ``unit`` is
        ``'ppm'``.
    B : float, default=None
        Magnetic field of the spectrometer in T, used when ``unit`` is
        ``'ppm'``. If not supplied, the magnetic field is obtained from
        ``parameters.magnetic_field``.
    unit : {'ppm', 'Hz'}, default='ppm'
        Unit of the spectral width. A width in Hz is independent of the
        isotope and of the magnetic field.

    Returns
    -------
    dwell_time : float
        Dwell time in seconds.

    Raises
    ------
    ValueError
        Raised if ``unit`` is invalid, if the isotope is missing for a width in
        ppm, if no magnetic field is supplied and no default value has been
        configured, or if the width is in ppm and the magnetic field is zero.
    """

    # Convert the spectral width to Hz.
    if unit == "Hz":
        spectral_width_hz = np.abs(spectral_width)
    elif unit == "ppm":

        # Ensure that the isotope is given for the ppm scale.
        if isotope is None:
            raise ValueError(
                "An isotope is required for a spectral width in ppm."
            )

        # Use the global magnetic field setting if no value is supplied.
        if B is None:
            require(parameters, "magnetic_field", "calculating dwell time")
            B = parameters.magnetic_field

        # Refuse zero field, where a width in ppm has no value in Hz.
        if B == 0:
            raise ValueError("A spectral width in ppm is undefined at zero magnetic field. Give the width in Hz.")

        # Scale the width in ppm by the Larmor frequency of the isotope.
        spectral_width_hz = np.abs(
            spectral_width * 1e-6 * gamma(isotope, "Hz") * B
        )
    else:
        raise ValueError("Invalid value for 'unit'. Must be 'ppm' or 'Hz'.")

    # Invert the spectral width to obtain the dwell time.
    dwell_time = 1 / spectral_width_hz

    return dwell_time


def spectral_axis(
    frequencies: np.ndarray,
    isotope: str,
    center_frequency: float,
    unit: Literal["ppm", "Hz"]="ppm",
    B: float | None=None,
) -> np.ndarray:
    """
    Convert the frequency axis returned by ``spectrum`` into a chemical-shift
    axis in ppm or a frequency-offset axis in Hz.

    The frequencies returned by ``spectrum`` are rotating-frame frequencies,
    whose sign follows that of the Larmor frequency -gamma*B. For an
    isotope with a positive gyromagnetic ratio, such as 1H, a higher chemical
    shift therefore appears at a more negative frequency. The axis returned
    here increases with the chemical shift for both signs of the gyromagnetic
    ratio. In Hz it is the offset from the reference frequency at zero chemical
    shift, as in ``offset_to_chemical_shift``.

    Parameters
    ----------
    frequencies : ndarray
        Frequency axis in Hz returned by ``spectrum``.
    isotope : str
        Observed isotope, for example ``'1H'``.
    center_frequency : float
        Centre frequency of the rotating frame used in the acquisition, in the
        unit given by ``unit``.
    unit : {'ppm', 'Hz'}, default='ppm'
        Unit of ``center_frequency`` and of the returned axis.
    B : float, default=None
        Magnetic field in T. If not supplied, the value stored in
        ``parameters.magnetic_field`` is used. It must be nonzero.

    Returns
    -------
    axis : ndarray
        Chemical-shift axis in ppm or frequency-offset axis in Hz.

    Raises
    ------
    ValueError
        Raised if ``unit`` is invalid, if no magnetic field is supplied and no
        default value has been configured, or if the magnetic field is zero.
    """

    # Evaluate the signed Larmor frequency of the isotope at zero shift.
    larmor_frequency = resonance_frequency(isotope, B=B)

    # Refuse zero field, where the orientation of the axis is undefined.
    if larmor_frequency == 0:
        raise ValueError(
            "The spectral axis is undefined at zero magnetic field. Use the frequencies returned by 'spectrum'."
        )

    # Orient the frequencies so that they increase with the chemical shift.
    offsets = frequencies * np.sign(larmor_frequency)

    # Add the offsets to the centre frequency in the requested unit.
    if unit == "Hz":
        axis = center_frequency + offsets
    elif unit == "ppm":
        axis = center_frequency + frequency_to_chemical_shift(
            offsets, 0, np.abs(larmor_frequency)
        )
    else:
        raise ValueError("Invalid value for 'unit'. Must be 'ppm' or 'Hz'.")

    return axis


def time_axis(
    npoints: int, 
    time_step: float, 
    start_time: float=0
) -> np.ndarray:
    """
    Generate a uniformly spaced time axis.

    Parameters
    ----------
    npoints : int
        Number of points.
    time_step : float
        Time step in seconds.
    start_time : float, default=0
        Starting time of the axis in seconds.

    Returns
    -------
    ndarray
        One-dimensional time axis with ``npoints`` samples, starting at
        ``start_time`` and incrementing by ``time_step``.
    """

    # Construct the uniformly sampled time axis.
    t_axis = np.linspace(start_time, 
                         start_time + npoints * time_step, 
                         npoints, 
                         endpoint=False)

    return t_axis
