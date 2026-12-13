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
from spinguin._core._hamiltonian_hilbert import _dense
from spinguin._core._operators import operator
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

    # Write the state and the detection operator in the eigenbasis.
    rho_eigen = states.conj().T @ _dense(state_to_zeeman(spin_system, rho)) @ states
    D_eigen = states.conj().T @ D @ states

    # Collect the pairs of states with their frequencies and amplitudes, element (i, j) being 2 rho_ij D_ji.
    lower, upper = np.triu_indices(len(energies), k=1)
    pair_frequencies = (energies[upper] - energies[lower]) / (2 * np.pi)
    pair_amplitudes = 2 * rho_eigen[lower, upper] * D_eigen[upper, lower]

    # Order the pairs by frequency and leave out those within a degenerate level.
    order = np.argsort(pair_frequencies, kind="stable")
    order = order[pair_frequencies[order] > tolerance]

    # Split the ordered pairs into lines where the frequency changes by more than the tolerance.
    breaks = np.flatnonzero(np.diff(pair_frequencies[order]) > tolerance) + 1
    groups = np.split(order, breaks) if order.size > 0 else []

    # Sum the amplitudes of the pairs of each line.
    frequencies = np.array([pair_frequencies[group].mean() for group in groups])
    amplitudes = np.array([pair_amplitudes[group].sum() for group in groups], dtype=complex)
    pairs = [[(int(lower[k]), int(upper[k])) for k in group] for group in groups]

    return frequencies, amplitudes, pairs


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

    This is the convention of ``fourier_transform`` with ``normalize=True``, so a line of the signal ``exp(2j pi nu0 t)``
    appears at ``nu0``. The discrete transform of a sampled signal that has decayed differs from ``S`` by about
    ``dt * s(0) / 2``, with ``dt`` the sampling interval, and by the aliases of the lines. The real part is the
    absorption line of a signal that starts as a cosine.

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
