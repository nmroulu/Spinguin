"""
Simulation of experiments.

The function ``simulate`` runs an ``Experiment`` on a spin system. The elements are applied one at a time by the private
functions of this module. They share the state of the simulation (the state vector, the held field, the time and the
caches of Liouvillians and propagators) through one private ``_Run`` object.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import scipy.sparse as sp

from spinguin._core._changing_field import (
    FIELD_SAMPLES,
    _hamiltonian_parts,
    _propagate_changing_field,
    _quasi_static_parameter,
    _relaxation_along,
)
from spinguin._core._experiment import Acquire, Drive, Experiment, Initial, Result, Rotate, Step, _rotation_groups
from spinguin._core._hamiltonian import hamiltonian, rotating_frame_irradiation_hamiltonian
from spinguin._core._interactions import field_vector, resonance_frequencies, resonance_frequency
from spinguin._core._la import expm
from spinguin._core._liouvillian import liouvillian
from spinguin._core._parameters import parameters
from spinguin._core._propagation import _frame_diagonal, propagator
from spinguin._core._relaxation import relaxation
from spinguin._core._rotframe import rotating_frame
from spinguin._core._specutils import offset_to_chemical_shift
from spinguin._core._states import equilibrium_state, state
from spinguin._core._superoperators import superoperator
from spinguin._core._validation import require

if TYPE_CHECKING:
    from spinguin._core._spin_system import SpinSystem


def _build_liouvillian(
    spin_system: SpinSystem,
    B: np.ndarray,
) -> np.ndarray:
    """
    Build the Liouvillian of the drift at a static field in the laboratory frame.

    Parameters
    ----------
    spin_system : SpinSystem
        Spin system of the simulation.
    B : ndarray
        Static field components along x, y and z in T.

    Returns
    -------
    L : ndarray or csc_array
        Liouvillian of the drift.
    """

    # Build the Hamiltonian and, if a theory is selected, the relaxation superoperator at the field.
    H = hamiltonian(spin_system, B=B)
    R = None if spin_system.relaxation.theory is None else relaxation(spin_system, B=B)

    return liouvillian(H, R)


def _frame_frequencies(
    spin_system: SpinSystem,
    B_z: float,
    frame: dict[str, float],
    unit: str,
) -> np.ndarray:
    """
    Return the diagonal of the frame Hamiltonian, the frequencies in rad/s by which the basis states of the rotating
    frame turn.

    All spins rotate at their Larmor frequency. The isotopes in ``frame`` rotate at the frequency of their reference
    shift and the others at their frequency at zero chemical shift. The frame Hamiltonian is diagonal in the basis.

    Parameters
    ----------
    spin_system : SpinSystem
        Spin system of the simulation.
    B_z : float
        Static field along z in T, which must be positive.
    frame : dict
        Reference frequencies of the rotating frame, ``{isotope: frequency}``.
    unit : str
        Unit of the reference frequencies.

    Returns
    -------
    omega : ndarray
        Frequencies of the basis states in rad/s.

    Raises
    ------
    ValueError
        Raised if the field is not positive, where the rotating frame is undefined.
    """

    # The rotating frame needs a field along +z.
    if B_z <= 0:
        raise ValueError("The rotating frame needs a static field along +z.")

    # Convert the reference frequencies to the chemical-shift scale and assign them to the spins.
    centers = np.zeros(spin_system.nspins)
    for isotope, center in frame.items():
        if unit == "Hz":
            center = offset_to_chemical_shift(center, isotope, B=B_z)
        centers[spin_system.isotopes == isotope] = center

    return _frame_diagonal(spin_system, centers, B=B_z)


def _to_rotating_frame(
    rho: np.ndarray,
    omega: np.ndarray,
    time: float,
    inverse: bool=False,
) -> np.ndarray:
    """
    Transform a state between the laboratory frame and the rotating frame at an absolute time.

    The rotating-frame state is ``exp(i H_frame t)`` applied to the laboratory-frame state.

    Parameters
    ----------
    rho : ndarray or csc_array
        State vector.
    omega : ndarray
        Frequencies of the basis states in rad/s, see ``_frame_frequencies``.
    time : float
        Time since the start of the experiment in seconds.
    inverse : bool, default=False
        If True, transform from the rotating frame to the laboratory frame.

    Returns
    -------
    rho : ndarray or csc_array
        Transformed state.
    """

    # Multiply the basis states by their phase factors.
    sign = -1 if inverse else 1

    return sp.diags_array(np.exp(sign * 1j * omega * time)) @ rho


def _warn_drive_selectivity(
    spin_system: SpinSystem,
    drive: Drive,
    B: np.ndarray,
    frame: dict[str, float],
    unit: str,
) -> None:
    """
    Warn if the drive is not selective for its isotope, which the rotating-wave treatment assumes.

    The drive of the field acts on all spins through their gyromagnetic ratios. Its action on the spins of other
    isotopes is neglected, which is valid if the nutation frequency is much smaller than their offsets from the carrier.

    Parameters
    ----------
    spin_system : SpinSystem
        Spin system of the simulation.
    drive : Drive
        Drive to check.
    B : ndarray
        Static field in T.
    frame : dict
        Reference frequencies of the rotating frame.
    unit : str
        Unit of the reference frequencies.
    """

    # Resolve the carrier frequency of the drive in rad/s.
    center = frame[drive.isotope]
    if unit == "Hz":
        center = offset_to_chemical_shift(center, drive.isotope, B=B[2])
    omega_c = resonance_frequency(drive.isotope, B=B[2], delta=center, unit="rad/s")

    # Find the smallest offset of a spin of another isotope.
    other = spin_system.isotopes != drive.isotope
    if not np.any(other):
        return
    offsets = np.abs(resonance_frequencies(spin_system, B=B[2])[other] - omega_c)

    # Warn if the nutation frequency is not small compared to the offset.
    omega_1 = 2 * np.pi * drive.nu1
    if omega_1 > 0.1 * np.min(offsets):
        warnings.warn(
            f"The nutation frequency of the {drive.isotope} drive is not small compared to the offset of the spins "
            "of other isotopes, so the isotope-selective treatment of the drive is not valid."
        )


def _rotation(
    spin_system: SpinSystem,
    rotation: Rotate,
) -> np.ndarray:
    """
    Build the superoperator of an ideal rotation.

    Parameters
    ----------
    spin_system : SpinSystem
        Spin system of the simulation.
    rotation : Rotate
        Rotation to build.

    Returns
    -------
    U : ndarray or csc_array
        Rotation superoperator acting from the left on a state.
    """

    # Build the generator of the rotation about the axis in the xy plane.
    phase = np.radians(rotation.phase)
    generator = (
        np.cos(phase) * superoperator(spin_system, f"I(x, {rotation.isotope})", "comm")
        + np.sin(phase) * superoperator(spin_system, f"I(y, {rotation.isotope})", "comm")
    )

    return expm(-1j * np.radians(rotation.angle) * generator, parameters.zero_pulse)


@dataclass
class _Run:
    """
    State and caches of a simulation that are shared by the functions that apply the elements.

    Only the functions of this module change it. The caches are keyed by the static field, so that a Liouvillian, a
    frame or a propagator that is needed again is built once.
    """

    spin_system: SpinSystem
    experiment: Experiment
    record_points: int
    tolerance: float
    result: Result = field(default_factory=Result)
    frame: dict | None = None
    unit: str = "ppm"
    full_frame: dict | None = None
    groups: list = field(default_factory=list)

    # Running state: the element number, the state vector in the laboratory frame, the held field and the time.
    index: int = 0
    rho: object = None
    held_field: np.ndarray | None = None
    time_now: float = 0.0

    # Caches of the operators.
    liouvillians: dict = field(default_factory=dict)
    rotating_liouvillians: dict = field(default_factory=dict)
    frame_frequencies: dict = field(default_factory=dict)
    propagators: dict = field(default_factory=dict)
    rotations: dict = field(default_factory=dict)
    field_relaxations: dict = field(default_factory=dict)
    hamiltonian_parts: object = None

    # Notes for the approximations of the result.
    fields_used: set = field(default_factory=set)
    drives_used: bool = False
    quasi_static: float = 0.0

    # Recorded states, see ``Result``.
    fields_recorded: list = field(default_factory=list)
    times_recorded: list = field(default_factory=list)
    elements_recorded: list = field(default_factory=list)
    progress_recorded: list = field(default_factory=list)


def _start_run(
    spin_system: SpinSystem,
    experiment: Experiment,
    record_points: int,
    tolerance: float,
) -> _Run:
    """
    Check the rotating frame of the experiment and prepare the state of the simulation.

    Parameters
    ----------
    spin_system : SpinSystem
        Spin system of the simulation.
    experiment : Experiment
        Experiment to simulate.
    record_points : int
        Number of states to record, see ``simulate``.
    tolerance : float
        Accuracy of the automatic number of slices, see ``simulate``.

    Returns
    -------
    run : _Run
        State of the simulation before the first element.

    Raises
    ------
    ValueError
        Raised if an isotope of the rotating frame is not in the spin system or if the static field changes in an
        experiment with a rotating frame.
    """

    # Check the rotating frame: its isotopes must be in the spin system and its field constant, because the reference
    # frequencies of a spectrometer do not follow a field that changes during the experiment.
    frame = experiment.frame
    if frame is not None:
        for isotope in frame:
            if isotope not in spin_system.isotopes:
                raise ValueError(f"Isotope {isotope} of the rotating frame is not present in the spin system.")
        if experiment.static_field is None:
            raise ValueError("A rotating frame is not defined for an experiment in which the static field changes.")

    # The frame of the drives contains all isotopes, those not given at their frequency at zero chemical shift.
    full_frame = None
    if frame is not None:
        full_frame = {isotope: frame.get(isotope, 0.0) for isotope in dict.fromkeys(spin_system.isotopes)}

    return _Run(
        spin_system=spin_system,
        experiment=experiment,
        record_points=record_points,
        tolerance=tolerance,
        frame=frame,
        unit=experiment.unit,
        full_frame=full_frame,
        groups=_rotation_groups(experiment.elements),
    )


def _record_state(
    run: _Run,
    rho_lab: np.ndarray,
    B: np.ndarray,
    time_point: float,
    progress: float,
) -> None:
    """
    Store a state at a time, in the rotating frame if there is one, with the field at that time.

    Parameters
    ----------
    run : _Run
        State of the simulation.
    rho_lab : ndarray or csc_array
        State in the laboratory frame.
    B : ndarray
        Static field in T at the time.
    time_point : float
        Time since the start of the experiment in seconds.
    progress : float
        Fraction of the present element that has passed.
    """

    # Transform the state to the rotating frame if the experiment has one.
    rho_recorded = rho_lab
    if run.frame is not None:
        rho_recorded = _to_rotating_frame(rho_lab, run.frame_frequencies[tuple(B)], time_point)

    # Store the state with its field, time and place in the experiment.
    run.result.trajectory.append(rho_recorded)
    run.fields_recorded.append(B)
    run.times_recorded.append(time_point)
    run.elements_recorded.append(run.index)
    run.progress_recorded.append(progress)


def _cached_rotation(
    run: _Run,
    isotope: str,
    angle: float,
    phase: float,
) -> np.ndarray:
    """
    Return the superoperator of an ideal rotation, built once for each isotope, angle and phase.

    Parameters
    ----------
    run : _Run
        State of the simulation.
    isotope : str
        Isotope whose spins are rotated.
    angle : float
        Rotation angle in degrees.
    phase : float
        Phase of the rotation axis in degrees.

    Returns
    -------
    U : ndarray or csc_array
        Rotation superoperator.
    """

    # Build the rotation if it is not yet in the cache.
    key = (isotope, angle, phase)
    if key not in run.rotations:
        run.rotations[key] = _rotation(run.spin_system, Rotate(isotope, angle, phase))

    return run.rotations[key]


def _cached_liouvillian(
    run: _Run,
    B: np.ndarray,
    key_B: tuple,
) -> np.ndarray:
    """
    Return the Liouvillian of the drift at a static field, built once for each field.

    Parameters
    ----------
    run : _Run
        State of the simulation.
    B : ndarray
        Static field in T.
    key_B : tuple
        The field as a tuple, the key of the cache.

    Returns
    -------
    L : ndarray or csc_array
        Liouvillian of the drift in the laboratory frame.
    """

    # Build the Liouvillian if it is not yet in the cache.
    if key_B not in run.liouvillians:
        run.liouvillians[key_B] = _build_liouvillian(run.spin_system, B)

    return run.liouvillians[key_B]


def _apply_changing_field(
    run: _Run,
    element: Step,
) -> None:
    """
    Propagate a step in which the static field changes, in slices of constant field, see ``_changing_field``.

    Parameters
    ----------
    run : _Run
        State of the simulation.
    element : Step
        Step with a field that changes.
    """

    # Find the field that is on before the step, which a ramp may start from.
    if run.held_field is None and element.field.needs_held:
        run.held_field = field_vector(None)

    def field_at(time, step=element, held=run.held_field):
        return step.field.at(time, held)

    samples = np.array([field_at(time) for time in np.linspace(0, element.duration, FIELD_SAMPLES)])
    if run.hamiltonian_parts is None:
        run.hamiltonian_parts = _hamiltonian_parts(run.spin_system)

    # Build the relaxation superoperator along the fields of the step and check that it may be quasi-static.
    R_of_B = None
    if run.spin_system.relaxation.theory is not None:
        key = (id(element), None if run.held_field is None else tuple(run.held_field))
        if key not in run.field_relaxations:
            run.field_relaxations[key] = _relaxation_along(run.spin_system, samples)
            if run.field_relaxations[key][1] is None:
                warnings.warn("The field does not move along a line, so the relaxation superoperator is built "
                              "for every slice, which is slow.")
        R_of_B = run.field_relaxations[key][0]
        if run.spin_system.relaxation.theory == "redfield":
            largest, fraction = _quasi_static_parameter(run.spin_system, field_at, element.duration)
            run.quasi_static = max(run.quasi_static, largest)
            if fraction > 0.01:
                warnings.warn(
                    f"The field changes strongly within the correlation time (|gamma| dB tau_c up to "
                    f"{largest:.2g}), so the relaxation superoperator of the present field is not valid."
                )

    # Propagate, with the recorded states at the ends of equal segments of the step. The automatic choice of the
    # slices compares the states at eight or more times, and a given number needs the recorded times only.
    record_points = run.record_points
    nsegments = max(record_points, 1)
    if element.slices is None:
        nsegments *= int(np.ceil(8 / nsegments))
    states, nslices, error = _propagate_changing_field(
        run.hamiltonian_parts, R_of_B, field_at, element.duration, run.rho, nsegments, element.slices, run.tolerance
    )
    if error is not None and error > run.tolerance:
        warnings.warn(f"The slices of {element!r} did not converge: estimated error {error:.2g}.")
    for k in range(1, record_points + 1):
        time_point = element.duration * k / record_points
        _record_state(run, states[k * nsegments // record_points - 1], field_at(time_point),
                      run.time_now + time_point, k / record_points)
    run.rho = states[-1]

    # Hold the final field and note what was done.
    run.fields_used.update(tuple(B_sample) for B_sample in samples[::250])
    run.held_field = element.field.final(element.duration, run.held_field)
    run.time_now += element.duration
    run.result.slices.append(nslices)
    estimate = "as given" if error is None else f"estimated error {error:.1e}"
    run.result.approximations.append(f"{element!r}: {nslices} slices of constant field, {estimate}.")


def _apply_initial(
    run: _Run,
    element: Initial,
    B: np.ndarray,
) -> None:
    """
    Set the initial state to the thermal equilibrium or to an operator, and record it.

    Parameters
    ----------
    run : _Run
        State of the simulation.
    element : Initial
        Initial state of the experiment.
    B : ndarray
        Static field in T.
    """

    # Set the state.
    spin_system = run.spin_system
    run.rho = equilibrium_state(spin_system, B=B) if element.state is None else state(spin_system, element.state)

    # Record it, if states are recorded.
    if run.record_points > 0:
        _record_state(run, run.rho, B, run.time_now, 1.0)


def _apply_rotate(
    run: _Run,
    element: Rotate,
    B: np.ndarray,
    key_B: tuple,
) -> None:
    """
    Apply an ideal rotation, in the rotating frame if there is one.

    Parameters
    ----------
    run : _Run
        State of the simulation.
    element : Rotate
        Rotation to apply.
    B : ndarray
        Static field in T.
    key_B : tuple
        The field as a tuple.
    """

    U = _cached_rotation(run, element.isotope, element.angle, element.phase)
    frame = run.frame
    time_now = run.time_now

    # Record the states of the rotation, once for a group of simultaneous rotations.
    if run.record_points > 0 and run.groups[run.index] == run.index:

        # Rotate all simultaneous rotations of the group together in equal steps of the angle.
        members = [e for j, e in enumerate(run.experiment.elements) if run.groups[j] == run.index]
        omega = None if frame is None else run.frame_frequencies[key_B]
        rho_start = run.rho if frame is None else _to_rotating_frame(run.rho, omega, time_now)
        for k in range(1, run.record_points + 1):
            rho_part = rho_start
            for member in members:
                partial = _cached_rotation(run, member.isotope, member.angle * k / run.record_points, member.phase)
                rho_part = partial @ rho_part
            if frame is not None:
                rho_part = _to_rotating_frame(rho_part, omega, time_now, inverse=True)
            _record_state(run, rho_part, B, time_now, k / run.record_points)

    # Apply the rotation to the state.
    if frame is None:
        run.rho = U @ run.rho
    else:
        omega = run.frame_frequencies[key_B]
        run.rho = _to_rotating_frame(U @ _to_rotating_frame(run.rho, omega, time_now), omega, time_now, inverse=True)
    if "Ideal (instantaneous) rotations." not in run.result.approximations:
        run.result.approximations.append("Ideal (instantaneous) rotations.")


def _evolve_free(
    run: _Run,
    element: Step,
    B: np.ndarray,
    key_B: tuple,
) -> None:
    """
    Evolve the state freely for the duration of a step without drives, exactly in the laboratory frame.

    Parameters
    ----------
    run : _Run
        State of the simulation.
    element : Step
        Step without drives.
    B : ndarray
        Static field in T.
    key_B : tuple
        The field as a tuple.
    """

    # Build the propagator of the step once for each field and duration.
    L = _cached_liouvillian(run, B, key_B)
    key = (key_B, element.duration)
    if key not in run.propagators:
        run.propagators[key] = propagator(L, element.duration)

    # Record the states during the step, if they are recorded.
    if run.record_points > 0:
        step_propagator = propagator(L, element.duration / run.record_points)
        rho_step = run.rho
        for k in range(1, run.record_points + 1):
            rho_step = step_propagator @ rho_step
            _record_state(run, rho_step, B, run.time_now + element.duration * k / run.record_points,
                          k / run.record_points)
    run.rho = run.propagators[key] @ run.rho


def _evolve_driven(
    run: _Run,
    element: Step,
    B: np.ndarray,
    key_B: tuple,
) -> None:
    """
    Evolve the state for the duration of a step with drives, in the rotating frame and in the rotating-wave
    approximation.

    Parameters
    ----------
    run : _Run
        State of the simulation.
    element : Step
        Step with drives.
    B : ndarray
        Static field in T.
    key_B : tuple
        The field as a tuple.

    Raises
    ------
    ValueError
        Raised if a drive is not on an isotope of the rotating frame, or if the experiment has no rotating frame.
    """

    # The drives need the rotating frame and are checked for selectivity.
    spin_system = run.spin_system
    for drive in element.drives:
        if run.frame is None or drive.isotope not in run.frame:
            raise ValueError(
                f"A drive on {drive.isotope} needs a rotating frame that contains {drive.isotope}, "
                "because drives are treated in the rotating-wave approximation."
            )
        _warn_drive_selectivity(spin_system, drive, B, run.frame, run.unit)

    # Build the drift in the rotating frame once for each field.
    L_lab = _cached_liouvillian(run, B, key_B)
    if key_B not in run.rotating_liouvillians:
        run.rotating_liouvillians[key_B] = rotating_frame(
            spin_system, L_lab, list(run.full_frame.keys()), list(run.full_frame.values()), unit=run.unit, B=B[2],
        )

    # Add the drives to the drift and build the propagator once for each field, duration and set of drives.
    key = (key_B, element.duration, tuple((d.isotope, d.B1, d.phase) for d in element.drives))
    omega = run.frame_frequencies[key_B]
    time_now = run.time_now
    if key not in run.propagators or run.record_points > 0:
        L = run.rotating_liouvillians[key_B]
        for drive in element.drives:
            H_rf = rotating_frame_irradiation_hamiltonian(spin_system, drive.isotope, drive.B1, drive.phase)
            L = L - 1j * H_rf
        if key not in run.propagators:
            run.propagators[key] = propagator(L, element.duration)

        # Record the states during the step, if they are recorded.
        if run.record_points > 0:
            step_propagator = propagator(L, element.duration / run.record_points)
            rho_step = _to_rotating_frame(run.rho, omega, time_now)
            for k in range(1, run.record_points + 1):
                rho_step = step_propagator @ rho_step
                time_step = time_now + element.duration * k / run.record_points
                _record_state(run, _to_rotating_frame(rho_step, omega, time_step, inverse=True), B, time_step,
                              k / run.record_points)

    # Propagate the state in the rotating frame and return to the laboratory frame.
    rho_rotating = run.propagators[key] @ _to_rotating_frame(run.rho, omega, time_now)
    run.rho = _to_rotating_frame(rho_rotating, omega, time_now + element.duration, inverse=True)
    run.drives_used = True


def _apply_step(
    run: _Run,
    element: Step,
    B: np.ndarray,
    key_B: tuple,
) -> None:
    """
    Let the system evolve under the drift and the drives for the duration of a step.

    Parameters
    ----------
    run : _Run
        State of the simulation.
    element : Step
        Step whose field, if any, does not change.
    B : ndarray
        Static field in T.
    key_B : tuple
        The field as a tuple.
    """

    # A step of zero duration only sets the field.
    run.fields_used.add(key_B)
    if element.duration == 0:
        return

    # Evolve freely without drives, and in the rotating frame with them.
    if not element.drives:
        _evolve_free(run, element, B, key_B)
    else:
        _evolve_driven(run, element, B, key_B)
    run.time_now += element.duration


def _apply_acquire(
    run: _Run,
    element: Acquire,
    B: np.ndarray,
    key_B: tuple,
) -> None:
    """
    Record the observables during free evolution, demodulated in the rotating frame if there is one.

    Parameters
    ----------
    run : _Run
        State of the simulation.
    element : Acquire
        Acquisition to perform.
    B : ndarray
        Static field in T.
    key_B : tuple
        The field as a tuple.
    """

    # Build the propagator of one dwell time once for each field.
    run.fields_used.add(key_B)
    key = (key_B, element.dwell)
    if key not in run.propagators:
        run.propagators[key] = propagator(_cached_liouvillian(run, B, key_B), element.dwell)
    P = run.propagators[key]

    # Build the conjugated operator vectors of the observables once, so that each point needs only their inner
    # products with the state.
    observables = [element.observable] if isinstance(element.observable, str) else element.observable
    observable_vectors = [state(run.spin_system, observable).conj().T for observable in observables]
    signal = np.zeros((len(observables), element.npoints), dtype=complex)
    recorded = set()
    if run.record_points > 0:
        recorded = set(np.unique(np.round(np.linspace(0, element.npoints - 1, run.record_points)).astype(int)))

    # Measure the observables at each point and let the state evolve by one dwell time.
    for point in range(element.npoints):
        time_point = run.time_now + point * element.dwell
        if point in recorded:
            _record_state(run, run.rho, B, time_point, point / max(element.npoints - 1, 1))
        rho_measured = run.rho
        if run.frame is not None:
            rho_measured = _to_rotating_frame(run.rho, run.frame_frequencies[key_B], time_point)
        for row, observable_vector in enumerate(observable_vectors):
            signal[row, point] = (observable_vector @ rho_measured).trace()
        run.rho = P @ run.rho

    # Store the signal and its time axis.
    if isinstance(element.observable, str):
        signal = signal[0]
    run.result.signals.append(signal)
    run.result.times.append(run.time_now + element.dwell * np.arange(element.npoints))
    run.time_now += element.dwell * element.npoints


def _apply_element(
    run: _Run,
    element: Initial | Step | Rotate | Acquire,
) -> None:
    """
    Apply an element whose static field does not change during it.

    Parameters
    ----------
    run : _Run
        State of the simulation.
    element : Initial or Step or Rotate or Acquire
        Element to apply.
    """

    # Resolve the held field of the elements that need it, using the global field before any field is set.
    needs_field = isinstance(element, (Step, Acquire, Rotate)) or (
        isinstance(element, Initial) and (element.state is None or element.field is not None or run.record_points > 0)
    )
    B = key_B = None
    if needs_field:
        B = field_vector(None) if run.held_field is None else run.held_field
        key_B = tuple(B)

    # Find the frequencies of the rotating frame at the field, where the frame is used. The initial state needs them
    # only to record it.
    uses_frame = isinstance(element, (Rotate, Acquire)) or (
        isinstance(element, Step) and element.duration > 0 and (len(element.drives) > 0 or run.record_points > 0)
    ) or (isinstance(element, Initial) and run.record_points > 0)
    if run.frame is not None and uses_frame and key_B not in run.frame_frequencies:
        run.frame_frequencies[key_B] = _frame_frequencies(run.spin_system, B[2], run.frame, run.unit)

    # Apply the element.
    if isinstance(element, Initial):
        _apply_initial(run, element, B)
    elif isinstance(element, Rotate):
        _apply_rotate(run, element, B, key_B)
    elif isinstance(element, Step):
        _apply_step(run, element, B, key_B)
    elif isinstance(element, Acquire):
        _apply_acquire(run, element, B, key_B)


def _note_approximations(
    run: _Run,
) -> None:
    """
    Record the approximations of the frame, the drives and the relaxation that the experiment used.

    Parameters
    ----------
    run : _Run
        State of the simulation after the last element.
    """

    # The approximations of the frame and the drives.
    approximations = run.result.approximations
    if run.drives_used:
        approximations.append(
            f"Steps with drives in the rotating frame at {run.frame} {run.unit}: secular approximation of "
            f"rotating_frame (order {parameters.rotating_frame_order}), rotating-wave approximation, drive acting "
            "on the spins of the driven isotope only."
        )

    # The approximations of relaxation that depend on the fields of the experiment.
    if run.spin_system.relaxation.theory is not None:
        if len(run.fields_used) > 1:
            approximations.append(
                "Relaxation superoperator of the static field held at each time (quasi-static), also when the field "
                "has just changed."
            )
        if run.quasi_static > 0:
            approximations.append(
                f"Largest |gamma| dB tau_c of a changing field: {run.quasi_static:.1e} (quasi-static if much below 1)."
            )
        if any(B[0] != 0 or B[1] != 0 or B[2] < 0 for B in map(np.array, run.fields_used)):
            approximations.append(
                "Relaxation superoperator built along z and rotated onto the field (isotropic tumbling)."
            )


def simulate(
    spin_system: SpinSystem,
    experiment: Experiment,
    record_points: int=0,
    tolerance: float=1e-4,
) -> Result:
    """
    Simulate an experiment on a spin system.

    The elements are processed in chronological order. The state is kept in the laboratory frame, and the drift
    Liouvillian ``-iH - R`` is built for each distinct static field and reused, as are the propagators of equal steps.
    If the experiment has a rotating frame, the state is transformed to it exactly for the ideal rotations and the
    acquisitions. A step with a drive is propagated in the rotating frame with the secular approximation of
    ``rotating_frame`` and the rotating-wave approximation of the drive. The global ``parameters.magnetic_field`` is
    only the default of the initial field and is never changed.

    A step in which the static field changes is cut into slices of constant field, at the value of the middle of each
    slice, and the relaxation superoperator is that of the field at the time (quasi-static). This is valid if the field
    changes little within the rotational correlation time ``tau_c``, that is, ``|gamma| dB tau_c`` is much smaller
    than one for the change ``dB`` within ``tau_c``. A warning is given if it exceeds 0.1 for more than 1 % of such a
    step. The level splittings of the spin system and the relaxation times do not limit how fast the field may change.
    Processes with a long memory that are treated as relaxation, such as ``relaxation.sr2k``, are an exception.

    Approximations of the treatment are recorded in ``Result.approximations``. Not yet implemented are shaped drives,
    drives in the laboratory frame, chemical exchange during steps and the receiver phase.

    Parameters
    ----------
    spin_system : SpinSystem
        Spin system with a built basis. Relaxation is included if a theory is selected.
    experiment : Experiment
        Experiment to simulate.
    record_points : int, default=0
        Number of states to record during each ideal rotation (simultaneous rotations of different isotopes together),
        each step that has a duration and each acquisition, evenly spaced in the rotation angle, the time or the points
        of the acquisition, in addition to the initial state. The recorded states are in ``Result.trajectory``. With 0,
        no states are recorded.
    tolerance : float, default=1e-4
        Accuracy of the automatic number of slices of a step in which the static field changes: the number is doubled
        until the states change by less than this, relative to their size without the unit operator.

    Returns
    -------
    result : Result
        Signals, time axes, final state and the approximations used.

    Raises
    ------
    ValueError
        Raised if a drive is used without a rotating frame or for an isotope not in the frame, if a rotating frame is
        used where the field is not along +z, if the isotopes of the
        frame are not in the spin system, or if the static field changes in an experiment with a rotating frame.
    """

    # Ensure that the basis is available, check the rotating frame and prepare the simulation.
    require(spin_system, "basis.basis", "simulating an experiment")
    run = _start_run(spin_system, experiment, record_points, tolerance)

    # Apply the elements in order.
    for index, element in enumerate(experiment.elements):
        run.index = index

        # The held field changes with an explicit field of the element.
        changes = isinstance(element, Step) and element.field is not None and element.field.changes
        if isinstance(element, Initial) and element.field is not None:
            run.held_field = element.field
        elif isinstance(element, Step) and element.field is not None and not changes:
            run.held_field = element.field.B

        # A step in which the field changes is propagated in slices, anything else at the held field.
        if changes:
            _apply_changing_field(run, element)
        else:
            _apply_element(run, element)

    # Note the approximations and store the recorded states in the result.
    _note_approximations(run)
    result = run.result
    result.state = run.rho
    result.trajectory_times = np.array(run.times_recorded)
    result.trajectory_elements = np.array(run.elements_recorded, dtype=int)
    result.trajectory_progress = np.array(run.progress_recorded)
    result.trajectory_fields = np.array(run.fields_recorded).reshape(-1, 3)

    return result
