"""
Spectra calculated in the frequency domain, without a time-domain simulation.

A free precession signal can be written down directly from its generator. Without relaxation it is a sum of lines at
the differences of the energy levels, whose amplitudes follow from the eigenstates of the Hilbert-space Hamiltonian.
With relaxation or exchange the spectrum is the resolvent of the Liouvillian, which gives lines of any width at any
frequency without a long signal and a Fourier transform.
"""

# Imports
from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from spinguin._core._eigenstates import track_eigenstates
from spinguin._core._hamiltonian import hamiltonian
from spinguin._core._hamiltonian_hilbert import _dense
from spinguin._core._liouvillian import liouvillian
from spinguin._core._operators import operator
from spinguin._core._propagation import propagator
from spinguin._core._states import state_to_zeeman

if TYPE_CHECKING:
    from spinguin._core._spin_system import SpinSystem


def transition_lines(
    spin_system: SpinSystem,
    rho: np.ndarray | sp.csc_array,
    detection: str | dict[str, float],
    B: float | tuple | list | np.ndarray | None=None,
    interactions: list[
        Literal["zeeman", "chemical_shift", "J_coupling"]
    ] = ["zeeman", "chemical_shift", "J_coupling"],
    tolerance: float=1e-5,
) -> tuple[np.ndarray, np.ndarray, list[list[tuple[int, int]]]]:
    """
    Calculate the frequencies and amplitudes of the lines that a state gives in free precession without relaxation.

    Usage::

        frequencies, amplitudes, pairs = sg.transition_lines(
            spin_system,
            rho,
            detection={"I(x,0)": sg.gamma("13C", "rad/s"), "I(x,1)": sg.gamma("1H", "rad/s")},
            B=1e-7,
            interactions=["zeeman", "J_coupling"],
        )

    The signal ``Tr(D rho(t))``, as recorded by an acquisition of ``simulate``, is in the eigenbasis of the Hamiltonian

        ``s(t) = constant + Re sum_lines amplitude * exp(2j pi frequency t)``,

    with ``frequency = (E_j - E_i) / (2 pi)`` and ``amplitude = 2 rho_ij D_ji`` for a pair of states with ``E_j > E_i``.
    The real part of the amplitude is that of the cosine and minus the imaginary part that of the sine, from the moment
    of ``rho``. The constant part (the diagonal elements and the coherences within a degenerate level) is not a line.

    The states ``i`` and ``j`` are numbered as the columns of the eigenstates of ``track_eigenstates`` at the single
    field ``B``, ``sg.track_eigenstates(spin_system, [B], interactions)``, that is, from the lowest energy upwards, and
    ``state_labels`` names them.

    Pairs with frequencies within ``tolerance`` of each other are one line, whose amplitude is the sum over the pairs.
    In a degenerate level the eigenstates are not unique, so the amplitude of a single pair depends on the choice of
    basis, but the sum does not. The line frequency is the mean of those of its pairs.

    Parameters
    ----------
    spin_system : SpinSystem
        Spin system of the state. Its basis set must be built.
    rho : ndarray or csc_array
        State vector at the start of the free precession, for example from ``equilibrium_state`` or ``simulate``.
    detection : str or dict
        Hermitian detection operator ``D``, given as an operator string (see ``operator``) or as a dictionary of
        operator strings and their weights, which are added.
    B : float or array-like of length 3, default=None
        Static magnetic field in T, as in ``hamiltonian_hilbert``.
    interactions : list, default=["zeeman", "chemical_shift", "J_coupling"]
        Interactions in the Hamiltonian, as in ``hamiltonian_hilbert``.
    tolerance : float, default=1e-5
        Largest difference in Hz between frequencies that belong to the same line. Pairs of states whose energies differ
        by less than this give no line.

    Returns
    -------
    frequencies : ndarray
        Frequencies of the lines in Hz, positive and in ascending order.
    amplitudes : ndarray
        Complex amplitude of each line, in the unit of ``Tr(D rho)``. Lines that the state or the detection do not
        excite have a vanishing amplitude and are included.
    pairs : list of list of tuple
        Pairs of states ``(i, j)`` of each line, with ``i`` the state of lower energy.

    Raises
    ------
    ValueError
        Raised if the detection operator is not Hermitian.
    """

    # Find the eigenstates and the grouping of the pairs into lines, then the amplitudes of the state.
    structure = _line_structure(spin_system, detection, B, interactions, tolerance)
    amplitudes = _line_amplitudes(spin_system, rho, structure)

    return structure["frequencies"], amplitudes, structure["pairs"]


def _line_structure(
    spin_system: SpinSystem,
    detection: str | dict[str, float],
    B: float | tuple | list | np.ndarray | None,
    interactions: list,
    tolerance: float,
) -> dict:
    """
    Find the eigenstates in a field and the lines that they give, which do not depend on the state.

    Parameters
    ----------
    spin_system : SpinSystem
        Spin system.
    detection : str or dict
        Hermitian detection operator, see ``transition_lines``.
    B : float or array-like of length 3
        Static magnetic field in T.
    interactions : list
        Interactions in the Hamiltonian.
    tolerance : float
        Largest difference in Hz between frequencies that belong to the same line.

    Returns
    -------
    structure : dict
        Eigenstates ``states``, the detection operator in them ``D_eigen``, the states ``lower`` and ``upper`` of every
        pair, the pairs of each line as index arrays ``groups``, and the ``frequencies`` and ``pairs`` of the lines.

    Raises
    ------
    ValueError
        Raised if the detection operator is not Hermitian.
    """

    # Add up the detection operator.
    weights = {detection: 1} if isinstance(detection, str) else detection
    D = sum(weight * _dense(operator(spin_system, string)) for string, weight in weights.items())

    # The pairs of states cannot be folded into positive frequencies for an operator that is not Hermitian.
    if not np.allclose(D, D.conj().T):
        raise ValueError("The detection operator must be Hermitian, for example 'I(x,0)' with real weights.")

    # Find the eigenstates, numbered as in ``track_eigenstates``, with the limit states at zero field.
    energies, states, _ = track_eigenstates(spin_system, [B], interactions)
    energies = energies[0]
    states = states[0]

    # Collect the pairs of states with their frequencies.
    lower, upper = np.triu_indices(len(energies), k=1)
    pair_frequencies = (energies[upper] - energies[lower]) / (2 * np.pi)

    # Order the pairs by frequency and leave out those within a degenerate level.
    order = np.argsort(pair_frequencies, kind="stable")
    order = order[pair_frequencies[order] > tolerance]

    # Split the ordered pairs into lines where the frequency changes by more than the tolerance.
    breaks = np.flatnonzero(np.diff(pair_frequencies[order]) > tolerance) + 1
    groups = np.split(order, breaks) if order.size > 0 else []

    return dict(
        states=states,
        D_eigen=states.conj().T @ D @ states,
        lower=lower,
        upper=upper,
        groups=groups,
        frequencies=np.array([pair_frequencies[group].mean() for group in groups]),
        pairs=[[(int(lower[k]), int(upper[k])) for k in group] for group in groups],
    )


def _line_amplitudes(
    spin_system: SpinSystem,
    rho: np.ndarray | sp.csc_array,
    structure: dict,
) -> np.ndarray:
    """
    Calculate the complex amplitudes of the lines of a state.

    Parameters
    ----------
    spin_system : SpinSystem
        Spin system of the state.
    rho : ndarray or csc_array
        State vector.
    structure : dict
        Eigenstates and lines of ``_line_structure``.

    Returns
    -------
    amplitudes : ndarray
        Complex amplitude of each line, the sum of ``2 rho_ij D_ji`` over its pairs.
    """

    # Write the state in the eigenbasis, element (i, j) of the amplitudes of the pairs being 2 rho_ij D_ji.
    states = structure["states"]
    rho_eigen = states.conj().T @ _dense(state_to_zeeman(spin_system, rho)) @ states
    pair_amplitudes = 2 * rho_eigen[structure["lower"], structure["upper"]] \
        * structure["D_eigen"][structure["upper"], structure["lower"]]

    # Sum the amplitudes of the pairs of each line.
    return np.array([pair_amplitudes[group].sum() for group in structure["groups"]], dtype=complex)


def nutation_lines(
    spin_system: SpinSystem,
    rho: np.ndarray | sp.csc_array,
    pulse_field: float | tuple | list | np.ndarray,
    step: float,
    npoints: int,
    detection: str | dict[str, float],
    B: float | tuple | list | np.ndarray | None=None,
    interactions: list[
        Literal["zeeman", "chemical_shift", "J_coupling"]
    ] = ["zeeman", "chemical_shift", "J_coupling"],
    pulse_interactions: list[
        Literal["zeeman", "chemical_shift", "J_coupling"]
    ] | None=None,
    R: np.ndarray | sp.csc_array | None=None,
    tolerance: float=1e-5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[list[tuple[int, int]]]]:
    """
    Calculate the amplitudes of the lines against the length of a pulse of a static field, the nutation curves.

    Usage::

        lengths, frequencies, amplitudes, pairs = sg.nutation_lines(
            spin_system,
            rho,
            pulse_field=(0, 0, 23.5e-6),
            step=20e-6,
            npoints=121,
            detection={"I(x,0)": 0.25, "I(x,1)": 1},
            B=(0, 1e-7, 0),
            interactions=["zeeman", "J_coupling"],
            tolerance=0.05,
        )

    The state ``rho`` evolves for the length of the pulse in the field ``pulse_field`` under the Hamiltonian of
    ``pulse_interactions`` and, if given, the relaxation superoperator ``R``. Then the field changes to ``B``, which is
    the field of the acquisition, and the lines of the state in it are those of ``transition_lines``. This is the
    sequence of a dc pulse of a field and a measurement in another field, for example at near-zero field. The change of
    the field is taken as sudden, the state is the same just before and after it.

    The lines, their frequencies and their pairs of levels are fixed by the field ``B``, and do not change with the
    length of the pulse. A line is followed through the curves by its column, which is always the same pair of levels
    (``pairs``, numbered as in ``transition_lines``), never by its position in the order of the frequencies of another
    call. Lines that are not resolved in the experiment are one line of this function if their frequencies differ by
    less than ``tolerance``, and then their complex amplitudes are added, as the signal of a measurement that does not
    resolve them is. Two lines of an nZF pair at 100 nT, 23 mHz apart, are added with ``tolerance=0.05``. Sum
    other columns for other combinations.

    ``pulse_interactions`` can differ from ``interactions``, for example without ``"J_coupling"``, to show the effect of
    the coupling during the pulse. Relaxation during the pulse is included by ``R``, for example
    ``sg.relaxation(spin_system, B=pulse_field)``. Relaxation before and after the pulse is not.

    Parameters
    ----------
    spin_system : SpinSystem
        Spin system of the state. Its basis set must be built.
    rho : ndarray or csc_array
        State vector at the start of the pulse.
    pulse_field : float or array-like of length 3
        Static magnetic field in T during the pulse, as in ``hamiltonian``.
    step : float
        Increase of the length of the pulse from one point to the next, in seconds.
    npoints : int
        Number of pulse lengths, ``0, step, ..., (npoints - 1) * step``.
    detection : str or dict
        Hermitian detection operator, as in ``transition_lines``.
    B : float or array-like of length 3, default=None
        Static magnetic field of the acquisition in T, as in ``transition_lines``.
    interactions : list, default=["zeeman", "chemical_shift", "J_coupling"]
        Interactions of the Hamiltonian in the field of the acquisition and, by default, of the pulse.
    pulse_interactions : list, default=None
        Interactions of the Hamiltonian during the pulse. By default those of ``interactions``.
    R : ndarray or csc_array, default=None
        Relaxation superoperator during the pulse. By default there is no relaxation.
    tolerance : float, default=1e-5
        Largest difference in Hz between frequencies that belong to the same line, as in ``transition_lines``.

    Returns
    -------
    lengths : ndarray
        Lengths of the pulse in seconds.
    frequencies : ndarray
        Frequencies of the lines in Hz, positive and in ascending order.
    amplitudes : ndarray
        Complex amplitudes of shape ``(npoints, n_lines)``, in the unit of ``Tr(D rho)``.
    pairs : list of list of tuple
        Pairs of states ``(i, j)`` of each line, with ``i`` the state of lower energy, as in ``transition_lines``.

    Raises
    ------
    ValueError
        Raised if the detection operator is not Hermitian.
    """

    # Find the lines of the acquisition field, which do not depend on the length of the pulse.
    structure = _line_structure(spin_system, detection, B, interactions, tolerance)

    # Construct the propagator of one step of the pulse.
    if pulse_interactions is None:
        pulse_interactions = interactions
    L = liouvillian(H=hamiltonian(spin_system, pulse_interactions, B=pulse_field), R=R)
    P = propagator(L, step)

    # Read the lines of the state after each length of the pulse.
    amplitudes = []
    for _ in range(npoints):
        amplitudes.append(_line_amplitudes(spin_system, rho, structure))
        rho = P @ rho

    return step * np.arange(npoints), structure["frequencies"], np.array(amplitudes), structure["pairs"]


def resolvent_spectrum(
    L: np.ndarray | sp.csc_array,
    rho: np.ndarray | sp.csc_array,
    detection: np.ndarray | sp.csc_array,
    frequencies: np.ndarray,
) -> np.ndarray:
    """
    Calculate the spectrum of a free precession signal from the resolvent of the Liouvillian.

    Usage::

        L = sg.liouvillian(H=sg.hamiltonian(spin_system, B=1e-7), R=sg.relaxation(spin_system, B=1e-7))
        detection = sg.state(spin_system, "I(x,0)")
        S = sg.resolvent_spectrum(L, rho, detection, frequencies)

    The signal is ``s(t) = d^dagger exp(L t) rho``, which is that of an acquisition of ``simulate`` with the detection
    operator of ``d``, since ``measure`` gives ``Tr(D^dagger rho)``. Its transform is

        ``S(nu) = int_0^inf s(t) exp(-2j pi nu t) dt = -d^dagger (L - 2j pi nu)^-1 rho``.

    This is the convention of ``fourier_transform`` with ``normalize=True``, so a line of the signal
    ``exp(2j pi nu0 t)`` appears at ``nu0``. The discrete transform of a sampled signal that has decayed differs from
    ``S`` by about ``dt * s(0) / 2``, with ``dt`` the sampling interval, and by the aliases of the lines. The real part
    is the absorption line of a signal that starts as a cosine.

    The spectrum is evaluated with one linear solve at each frequency, so it stays valid when the Liouvillian cannot be
    diagonalised (at an exceptional point), and any frequencies can be chosen. A sparse Liouvillian is solved with a
    sparse solver. The integral converges if every mode that contributes to the signal decays, so the Liouvillian
    needs relaxation. A mode that does not decay, such as a population without relaxation, makes the matrix singular at
    its frequency. The unit state, which does not decay, is left out of the solve when it is neither coupled to other
    states nor detected, so that ``nu = 0`` is allowed. With thermalised relaxation the unit state drives the
    equilibrium magnetisation, so it stays in the solve and the matrix is singular at ``nu = 0``.

    Parameters
    ----------
    L : ndarray or csc_array
        Liouvillian superoperator ``-1j*H - R + K``, for example from ``liouvillian``.
    rho : ndarray or csc_array
        State vector at the start of the signal, in the basis of ``L``.
    detection : ndarray or csc_array
        State vector ``d`` of the detection operator in the same basis, for example from ``state``. Weighted sums of
        several give a weighted detection.
    frequencies : array-like
        Frequencies in Hz at which the spectrum is calculated.

    Returns
    -------
    spectrum : ndarray
        Complex spectrum at the frequencies, in the unit of the signal times s.
    """

    # Write the state and the detection as dense one-dimensional vectors.
    rho = _dense(rho).ravel()
    detection = _dense(detection).ravel()

    # Leave out the states that are decoupled from all others and not detected, since they give no signal.
    coupled = abs(L)
    keep = np.flatnonzero((coupled.sum(axis=0) > 0) | (coupled.sum(axis=1) > 0) | (detection != 0))
    sparse = sp.issparse(L)
    L = sp.csc_array(L)[keep, :][:, keep] if sparse else L[np.ix_(keep, keep)]
    rho = rho[keep]
    detection = detection[keep].conj()

    # Solve the linear system at every frequency.
    identity = sp.eye_array(len(keep), format="csc") if sparse else np.eye(len(keep))
    solve = spsolve if sparse else np.linalg.solve
    spectrum = np.array([-detection @ solve(L - 2j * np.pi * nu * identity, rho) for nu in frequencies])

    return spectrum
