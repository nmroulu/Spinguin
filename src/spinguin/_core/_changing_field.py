"""
Propagation through a static magnetic field that changes with time.

The step is cut into slices in which the field is constant at its value in the middle of the slice. The Hamiltonian is
linear in the field, so its parts are built once and combined for each slice. The relaxation superoperator is that of
the field at the time (quasi-static), which is valid if the field changes little within the correlation time.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import numpy as np
import scipy.linalg
import scipy.sparse as sp

from spinguin._core._hamiltonian import hamiltonian
from spinguin._core._hide_prints import HidePrints
from spinguin._core._la import expm_vec, norm_1
from spinguin._core._nmr_isotopes import gamma
from spinguin._core._parameters import parameters
from spinguin._core._propagation import propagator
from spinguin._core._relaxation import relaxation

if TYPE_CHECKING:
    from spinguin._core._spin_system import SpinSystem

# Largest dimension of the basis for which the exponential of each slice is evaluated with dense matrices, and largest
# norm of the exponent for which a larger system applies the exponential directly to the state.
DENSE_DIMENSION = 64
VECTOR_NORM = 64

# Smallest and largest number of slices when the number is chosen automatically.
MINIMUM_SLICES = 100
MAXIMUM_SLICES = 2**20

# Number of times at which a changing field is examined, for the range of the field and the validity of relaxation.
FIELD_SAMPLES = 2001

# Relative accuracy of the interpolated relaxation superoperator.
RELAXATION_TOLERANCE = 1e-3


def _densify(
    A: np.ndarray | sp.csc_array,
) -> np.ndarray | sp.csc_array:
    """
    Convert a superoperator of a small basis to a dense array, and leave a large one as it is.

    Parameters
    ----------
    A : ndarray or csc_array
        Superoperator.

    Returns
    -------
    ndarray or csc_array
        Superoperator.
    """
    return A.toarray() if sp.issparse(A) and A.shape[0] <= DENSE_DIMENSION else A


def _norm(
    A: np.ndarray | sp.csc_array,
) -> float:
    """
    Frobenius norm of a dense or sparse array.

    Parameters
    ----------
    A : ndarray or csc_array
        Array.

    Returns
    -------
    float
        Norm of the array.
    """
    return np.linalg.norm(A.data if sp.issparse(A) else A)


def _hamiltonian_parts(
    spin_system: SpinSystem,
) -> list:
    """
    Split the Hamiltonian into the part at zero field and the parts per tesla along x, y and z.

    Parameters
    ----------
    spin_system : SpinSystem
        Spin system of the simulation.

    Returns
    -------
    list of ndarray or csc_array
        ``[H_0, H_x, H_y, H_z]``, so that the Hamiltonian at the field B is ``H_0 + B_x H_x + B_y H_y + B_z H_z``.
    """
    with HidePrints():
        parts = [hamiltonian(spin_system, B=(0, 0, 0))]
        parts += [hamiltonian(spin_system, interactions=["zeeman", "chemical_shift"], B=unit) for unit in np.eye(3)]

    return [_densify(part) for part in parts]


def _relaxation_along(
    spin_system: SpinSystem,
    fields: np.ndarray,
) -> tuple[Callable, int | None]:
    """
    Give the relaxation superoperator for any of the fields of a step.

    If the fields lie on a line, as in a ramp or in a field of fixed direction, the superoperator is built at a few
    fields on the line and interpolated linearly between them. Fields are added where the interpolation at the middle of
    an interval is less accurate than ``RELAXATION_TOLERANCE``. The thermalisation is linear in the field, so it is
    reproduced by the interpolation. For other paths, such as a rotating field, the superoperator is built for every
    field.

    Parameters
    ----------
    spin_system : SpinSystem
        Spin system with a selected relaxation theory.
    fields : ndarray
        Sample of the fields of the step in T, one in each row.

    Returns
    -------
    R_of_B : callable
        Function of the field that returns the relaxation superoperator.
    nfields : int or None
        Number of fields at which the superoperator was built for the interpolation, or None if it is built for every
        field.
    """

    def build(B: np.ndarray):
        with HidePrints():
            return _densify(relaxation(spin_system, B=B))

    # The fields lie on a line if their offsets from the first one span one direction only.
    offsets = fields - fields[0]
    _, extents, directions = np.linalg.svd(offsets, full_matrices=False)
    if extents[0] == 0:
        R = build(fields[0])
        return lambda B: R, 1
    if extents[1] > 1e-9*extents[0]:
        return build, None

    # Start from the ends and the middle of the line, and halve the intervals until the interpolation is accurate.
    direction = directions[0]
    positions = offsets @ direction
    low, high = positions.min(), positions.max()
    middle = (low + high)/2
    nodes = {position: build(fields[0] + position*direction) for position in (low, middle, high)}
    pending = [(low, middle, 0), (middle, high, 0)]
    while pending:
        start, end, depth = pending.pop()
        centre = (start + end)/2
        nodes[centre] = build(fields[0] + centre*direction)
        difference = _norm(nodes[centre] - (nodes[start] + nodes[end])/2)
        if difference > RELAXATION_TOLERANCE*_norm(nodes[centre]) and depth < 10:
            pending += [(start, centre, depth + 1), (centre, end, depth + 1)]
    keys = np.array(sorted(nodes))

    def interpolate(B: np.ndarray):
        position = (B - fields[0]) @ direction
        i = np.clip(np.searchsorted(keys, position), 1, len(keys) - 1)
        weight = (position - keys[i - 1])/(keys[i] - keys[i - 1])
        return (1 - weight)*nodes[keys[i - 1]] + weight*nodes[keys[i]]

    return interpolate, len(keys)


def _quasi_static_parameter(
    spin_system: SpinSystem,
    field_at: Callable,
    duration: float,
) -> tuple[float, float]:
    """
    Evaluate how much the field changes within the correlation time of the rotation.

    The relaxation superoperator of the present field is valid if ``eps = |gamma| dB tau_c`` is much smaller than one,
    where ``dB`` is the change of the field within the correlation time ``tau_c`` and ``gamma`` the largest
    gyromagnetic ratio of the spin system. A short jump of the field affects the state little, so what matters is how
    much of the time ``eps`` is large.

    Parameters
    ----------
    spin_system : SpinSystem
        Spin system with the correlation time.
    field_at : callable
        Field in T as a function of the time in seconds from the start of the step.
    duration : float
        Duration of the step in seconds.

    Returns
    -------
    largest : float
        Largest value of ``eps``.
    fraction : float
        Fraction of the times at which ``eps`` exceeds 0.1.
    """
    tau_c = np.max(spin_system.relaxation.tau_c)
    gamma_max = max(abs(gamma(isotope, "rad/s")) for isotope in spin_system.isotopes)
    times = np.linspace(0, max(duration - tau_c, 0), FIELD_SAMPLES)
    eps = np.array([
        gamma_max*tau_c*np.linalg.norm(field_at(min(time + tau_c, duration)) - field_at(time)) for time in times
    ])

    return eps.max(), np.mean(eps > 0.1)


def _apply_exponential(
    L: np.ndarray | sp.csc_array,
    t: float,
    rho: np.ndarray | sp.csc_array,
) -> np.ndarray | sp.csc_array:
    """
    Apply ``exp(L t)`` to a state, by the method that is efficient for the size of the problem.

    Parameters
    ----------
    L : ndarray or csc_array
        Liouvillian.
    t : float
        Time in seconds.
    rho : ndarray or csc_array
        State vector.

    Returns
    -------
    ndarray or csc_array
        Propagated state, of the same kind of array as ``rho``.
    """
    # Dense exponentials are fastest for small bases, and their cost does not grow with the length of the slice.
    if L.shape[0] <= DENSE_DIMENSION:
        P = scipy.linalg.expm((L.toarray() if sp.issparse(L) else L)*t)
        return sp.csc_array(P @ rho.toarray()) if sp.issparse(rho) else P @ rho

    # A large basis applies a small exponent directly to the state and otherwise builds the propagator.
    if norm_1(L*t, ord="col") <= VECTOR_NORM:
        return expm_vec(L*t, rho, parameters.zero_propagator)

    return propagator(L, t) @ rho


def _propagate_changing_field(
    H_parts: list,
    R_of_B: Callable | None,
    field_at: Callable,
    duration: float,
    rho: np.ndarray | sp.csc_array,
    nsegments: int,
    slices: int | None,
    tolerance: float,
) -> tuple[list, int, float | None]:
    """
    Propagate a state through a step in which the static field changes.

    The step has ``nsegments`` equal segments, at the end of which the state is returned, and each segment has equally
    many slices of constant field. Without a given number of slices, the number is doubled until the states at the ends
    of the segments change by less than ``tolerance``. The change is relative to the largest norm of the states without
    the unit operator. A field that oscillates faster than the first slices can resolve may pass this test, so give the
    number of slices for such a field.

    Parameters
    ----------
    H_parts : list
        Parts of the Hamiltonian, see ``_hamiltonian_parts``.
    R_of_B : callable or None
        Relaxation superoperator as a function of the field, or None without relaxation.
    field_at : callable
        Field in T as a function of the time in seconds from the start of the step.
    duration : float
        Duration of the step in seconds.
    rho : ndarray or csc_array
        State at the start of the step.
    nsegments : int
        Number of segments.
    slices : int or None
        Number of slices of the step, rounded up to a multiple of ``nsegments``. None chooses it automatically.
    tolerance : float
        Relative tolerance of the automatic choice.

    Returns
    -------
    states : list
        State at the end of each segment.
    nslices : int
        Number of slices used.
    error : float or None
        Relative change of the states at the last doubling, or None if the number of slices was given.
    """

    def run(per_segment: int) -> list:
        dt = duration/(nsegments*per_segment)
        state = rho
        states = []
        for k in range(nsegments*per_segment):
            B = field_at((k + 0.5)*dt)
            H = H_parts[0] + B[0]*H_parts[1] + B[1]*H_parts[2] + B[2]*H_parts[3]
            L = -1j*H if R_of_B is None else -1j*H - R_of_B(B)
            state = _apply_exponential(L, dt, state)
            if (k + 1) % per_segment == 0:
                states.append(state)
        return states

    def size(state) -> float:
        return np.linalg.norm((state.toarray() if sp.issparse(state) else state)[1:])

    with HidePrints():

        # Use the given number of slices.
        if slices is not None:
            per_segment = int(np.ceil(slices/nsegments))
            return run(per_segment), nsegments*per_segment, None

        # Double the number of slices until the states no longer change.
        per_segment = int(np.ceil(MINIMUM_SLICES/nsegments))
        coarse = run(per_segment)
        while True:
            per_segment *= 2
            fine = run(per_segment)
            scale = max(size(state) for state in [rho] + fine)
            error = 0.0 if scale == 0 else max(size(a - b) for a, b in zip(fine, coarse))/scale
            if error <= tolerance or nsegments*per_segment >= MAXIMUM_SLICES:
                return fine, nsegments*per_segment, error
            coarse = fine
