"""
Description and simulation of experiments.

An experiment is an ordered list of elements, such as steps with controls, instantaneous operations on the state and
acquisitions. The free evolution of the spin system under the Hamiltonian, relaxation and exchange is always present,
and the controls are added on top of it. The description is independent of the spin system and maps onto the pulse
sequence diagrams of the NMR literature. The design and its approximations are documented in the development notes.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import numpy as np
import scipy.sparse as sp

from spinguin._core._hamiltonian import hamiltonian, rotating_frame_irradiation_hamiltonian
from spinguin._core._interactions import field_vector, resonance_frequencies, resonance_frequency
from spinguin._core._la import expm
from spinguin._core._liouvillian import liouvillian
from spinguin._core._nmr_isotopes import gamma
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


class Field:
    """
    Static magnetic field that is on during a step and holds its value afterwards.

    Parameters
    ----------
    B : float or array-like of length 3
        Field in T. A scalar is the component along z and an array holds the components along x, y and z.
    """

    def __init__(self, B: float | tuple | list | np.ndarray) -> None:
        self.B = field_vector(B)

    def __repr__(self) -> str:
        return f"Field(B={tuple(float(b) for b in self.B)} T)"


class Drive:
    """
    Oscillating magnetic field acting on the spins of one isotope during a step.

    The drive is treated in the rotating-wave approximation in the rotating frame of the experiment, with the carrier
    at the reference frequency of the isotope in ``Experiment.frame``. The Hamiltonian is
    ``omega_1 (cos(phase) I_x + sin(phase) I_y)`` summed over the spins of the isotope, with the nutation frequency
    ``omega_1 = |gamma| B1 / 2``, see ``rotating_frame_irradiation_hamiltonian``.

    Parameters
    ----------
    isotope : str
        Isotope whose spins are driven, for example ``'1H'``.
    nu1 : float, default=None
        Nutation frequency in Hz. Exactly one of ``nu1`` and ``B1`` must be given.
    B1 : float, default=None
        Amplitude of the linearly polarised field in T.
    phase : float, default=0
        Phase in degrees.

    Raises
    ------
    ValueError
        Raised if both or neither of ``nu1`` and ``B1`` are given.
    """

    def __init__(
        self,
        isotope: str,
        nu1: float | None=None,
        B1: float | None=None,
        phase: float=0,
    ) -> None:

        # Allow exactly one amplitude specification.
        if (nu1 is None) == (B1 is None):
            raise ValueError("Give exactly one of nu1 and B1.")

        # Convert the nutation frequency to the field amplitude, omega_1 = |gamma| B1 / 2.
        if B1 is None:
            B1 = 4 * np.pi * nu1 / abs(gamma(isotope, "rad/s"))

        self.isotope = isotope
        self.B1 = B1
        self.phase = phase

    @property
    def nu1(self) -> float:
        """
        Nutation frequency in Hz.
        """
        return abs(gamma(self.isotope, "rad/s")) * self.B1 / (4 * np.pi)

    def __repr__(self) -> str:
        return f"Drive({self.isotope}, nu1={self.nu1:g} Hz, phase={self.phase:g})"


class Step:
    """
    Interval of time in which the listed controls are on.

    Simultaneous channels are listed together. A step without controls is free evolution. The static field is held
    after the step.

    Parameters
    ----------
    duration : float
        Duration in seconds.
    controls : Field or Drive
        Controls that are on during the step. At most one ``Field``, and at most one ``Drive`` per isotope.
    label : str, default=None
        Optional label used in the description.

    Raises
    ------
    ValueError
        Raised if the duration is negative or the controls are not allowed.
    """

    def __init__(
        self,
        duration: float,
        *controls: Field | Drive,
        label: str | None=None,
    ) -> None:

        # Check the duration and the combination of controls.
        if duration < 0:
            raise ValueError("The duration of a step cannot be negative.")
        fields = [control for control in controls if isinstance(control, Field)]
        drives = [control for control in controls if isinstance(control, Drive)]
        if len(fields) + len(drives) != len(controls):
            raise ValueError("The controls of a step must be Field or Drive objects.")
        if len(fields) > 1:
            raise ValueError("A step can have at most one Field.")
        if len({drive.isotope for drive in drives}) != len(drives):
            raise ValueError("A step can have at most one Drive per isotope.")
        if drives and duration == 0:
            raise ValueError("A step with a drive needs a positive duration, use Rotate for an instantaneous rotation.")

        self.duration = duration
        self.field = fields[0] if fields else None
        self.drives = drives
        self.label = label

    def __repr__(self) -> str:
        controls = [repr(control) for control in ([self.field] if self.field else []) + self.drives]
        label = f"{self.label}: " if self.label else ""
        return f"{type(self).__name__}({label}{self.duration:g} s" + "".join(", " + c for c in controls) + ")"


class Delay(Step):
    """
    Free evolution for a given time.

    Parameters
    ----------
    duration : float
        Duration in seconds.
    """

    def __init__(self, duration: float) -> None:
        super().__init__(duration)


class SetField(Step):
    """
    Change the held static field instantaneously.

    Parameters
    ----------
    B : float or array-like of length 3
        New field in T, see ``Field``.
    """

    def __init__(self, B: float | tuple | list | np.ndarray) -> None:
        super().__init__(0.0, Field(B))


class Pulse(Step):
    """
    Pulse of finite length, a step with one drive whose flip angle is ``360 * nu1 * duration`` degrees.

    Parameters
    ----------
    isotope : str
        Isotope whose spins are driven.
    angle : float
        Flip angle in degrees.
    nu1 : float, default=None
        Nutation frequency in Hz. Exactly one of ``nu1`` and ``B1`` must be given.
    B1 : float, default=None
        Amplitude of the linearly polarised field in T.
    phase : float, default=0
        Phase in degrees.
    """

    def __init__(
        self,
        isotope: str,
        angle: float,
        nu1: float | None=None,
        B1: float | None=None,
        phase: float=0,
    ) -> None:
        drive = Drive(isotope, nu1=nu1, B1=B1, phase=phase)
        super().__init__(angle / 360 / drive.nu1, drive)


class Rotate:
    """
    Ideal (instantaneous) rotation of the spins of one isotope, the existing ``pulse`` about an axis in the xy plane.

    Parameters
    ----------
    isotope : str
        Isotope whose spins are rotated.
    angle : float
        Rotation angle in degrees.
    phase : float, default=0
        Phase of the rotation axis in degrees, with the same convention as ``Drive``.
    """

    def __init__(self, isotope: str, angle: float, phase: float=0) -> None:
        self.isotope = isotope
        self.angle = angle
        self.phase = phase

    def __repr__(self) -> str:
        return f"Rotate({self.isotope}, {self.angle:g} deg, phase={self.phase:g})"


class Initial:
    """
    Initial state of the experiment, which is the thermal equilibrium unless an operator is given.

    Every experiment starts from a well-defined state. If ``Initial`` is not given as the first element, the experiment
    starts from the thermal equilibrium at the global ``parameters.magnetic_field``. ``Initial`` can only be the first
    element.

    Parameters
    ----------
    state : str, default=None
        Operator string of the initial state, for example ``"I(z,0)"``, see ``state``. If None, the state is the
        thermal equilibrium at the field.
    field : float or array-like of length 3, default=None
        Field in T, which then stays on until it is changed. If None, the global ``parameters.magnetic_field`` is used.
    """

    def __init__(
        self,
        state: str | None=None,
        field: float | tuple | list | np.ndarray | None=None,
    ) -> None:
        self.state = state
        self.field = None if field is None else field_vector(field)

    def __repr__(self) -> str:
        state = "thermal equilibrium" if self.state is None else self.state
        field = "global field" if self.field is None else f"{tuple(float(b) for b in self.field)} T"
        return f"Initial({state}, {field})"


class Acquire:
    """
    Record the expectation value of an operator at regular intervals while the spin system evolves freely.

    The first point is taken at the start of the acquisition. The held field and no drives are on.

    Parameters
    ----------
    observable : str or list of str
        Operator string, see ``measure``, or a list of them. In a rotating frame, the ladder operator
        ``"I(-,0)+I(-,1)"`` gives the demodulated signal. A list gives a signal with one row for each operator.
    dwell : float
        Time between points in seconds.
    npoints : int
        Number of points.
    """

    def __init__(self, observable: str | list[str], dwell: float, npoints: int) -> None:
        self.observable = observable
        self.dwell = dwell
        self.npoints = npoints

    def __repr__(self) -> str:
        return f"Acquire({self.observable}, {self.npoints} points of {self.dwell:g} s)"


class Repeat:
    """
    Repeat a list of elements.

    Parameters
    ----------
    n : int
        Number of repetitions.
    elements : object
        Elements to repeat. Lists and tuples are flattened.
    """

    def __init__(self, n: int, *elements) -> None:
        self.n = n
        self.elements = elements

    def __repr__(self) -> str:
        return f"Repeat({self.n}, {len(self.elements)} elements)"


def _flatten(elements) -> list:
    """
    Expand nested lists, tuples and repetitions into a flat list of elements in chronological order.

    Parameters
    ----------
    elements : iterable
        Elements, lists of elements and ``Repeat`` objects.

    Returns
    -------
    flat : list
        Flat list of elements.
    """

    # Expand each item recursively.
    flat = []
    for item in elements:
        if isinstance(item, (list, tuple)):
            flat += _flatten(item)
        elif isinstance(item, Repeat):
            flat += _flatten(item.elements) * item.n
        else:
            flat.append(item)

    return flat


def _rotation_groups(elements: list) -> list[int]:
    """
    Group ideal rotations that are simultaneous.

    Rotations of different isotopes directly after each other act at the same time in a pulse sequence diagram. They
    commute, because they act on different spins.

    Parameters
    ----------
    elements : list
        Flat list of elements.

    Returns
    -------
    starts : list of int
        For each element the index of the first element of its group. An element that is not in a group of rotations
        has its own index.
    """

    starts = []
    for index, element in enumerate(elements):
        if isinstance(element, Rotate) and index > 0 and isinstance(elements[index - 1], Rotate):
            start = starts[index - 1]
            isotopes = [e.isotope for e in elements[start:index]]
            if element.isotope not in isotopes:
                starts.append(start)
                continue
        starts.append(index)

    return starts


class Experiment:
    """
    Ordered list of elements that describes an experiment.

    The description is independent of the spin system. The static field is held until it is changed by ``Initial``,
    ``SetField`` or a ``Field`` in a step, and the initial field is ``parameters.magnetic_field`` if none is given. A
    rotating frame is defined by ``frame`` and is needed for ``Drive``.

    Parameters
    ----------
    elements : object
        Elements in chronological order. Lists and tuples are flattened, so that a function can return a block.
    frame : dict, default=None
        Reference (carrier) frequency for each isotope of the rotating frame, ``{isotope: frequency}``. If None, the
        laboratory frame is used. The rotating frame is an exact change of variables for the ideal rotations and the
        acquisitions. A step with a drive uses the secular approximation of ``rotating_frame``. The frame requires a
        static field along +z.
    unit : {'ppm', 'Hz'}, default='ppm'
        Unit of the reference frequencies, see ``rotating_frame``.

    Raises
    ------
    ValueError
        Raised if an element is not recognised.
    """

    def __init__(
        self,
        *elements,
        frame: dict[str, float] | None=None,
        unit: Literal["ppm", "Hz"]="ppm",
    ) -> None:

        # Check the unit of the frame.
        if unit not in ("ppm", "Hz"):
            raise ValueError("Invalid value for 'unit'. Must be 'ppm' or 'Hz'.")

        # Keep the nested structure for drawing, and expand the elements and check that they are known.
        self.items = list(elements)
        self.elements = _flatten(elements)
        for element in self.elements:
            if not isinstance(element, (Step, Rotate, Initial, Acquire)):
                raise ValueError(f"Unknown element in the experiment: {element!r}")

        # The initial state can only be the first element, and it is the thermal equilibrium if none is given.
        if any(isinstance(element, Initial) for element in self.elements[1:]):
            raise ValueError("'Initial' can only be the first element of an experiment.")
        if not self.elements or not isinstance(self.elements[0], Initial):
            self.items.insert(0, Initial())
            self.elements.insert(0, self.items[0])

        self.frame = frame
        self.unit = unit

    @property
    def static_field(self) -> np.ndarray | None:
        """
        Return the static field if it is the same during the whole experiment, otherwise None.
        """

        # Follow the held field through the elements and collect the field at each element that evolves or acquires.
        held = None
        values = []
        for element in self.elements:
            if isinstance(element, Initial) and element.field is not None:
                held = element.field
            elif isinstance(element, Step) and element.field is not None:
                held = element.field.B
            if isinstance(element, (Step, Acquire)) or (isinstance(element, Initial) and element.state is None):
                values.append(field_vector(None) if held is None else held)

        # The field is constant if all values agree.
        if not values:
            return field_vector(None) if held is None else held
        if all(np.array_equal(value, values[0]) for value in values):
            return values[0]

        return None

    def describe(self) -> str:
        """
        Return a text description of the experiment, one element per line.

        Returns
        -------
        text : str
            Description with the field and frame of the experiment.
        """

        # Describe the static field and the frame. A field that is not set uses the global field if there is one.
        try:
            static_field = self.static_field
        except ValueError:
            static_field = "not set"
        if isinstance(static_field, str):
            field_line = "static field: not set, parameters.magnetic_field is needed"
        elif static_field is None:
            field_line = "static field: changes during the experiment"
        else:
            field_line = f"static field: constant, {tuple(float(b) for b in static_field)} T"
        frame_line = "frame: laboratory" if self.frame is None else f"frame: rotating, {self.frame} {self.unit}"

        return "\n".join([field_line, frame_line] + [repr(element) for element in self.elements])

    def __repr__(self) -> str:
        return "Experiment(\n" + self.describe() + "\n)"


@dataclass
class Result:
    """
    Result of a simulated experiment.

    Attributes
    ----------
    signals : list of ndarray
        Recorded values of each ``Acquire``, in order. Each is one-dimensional, or has one row for each operator if
        the observable of the ``Acquire`` is a list.
    times : list of ndarray
        Time axes of each ``Acquire`` in seconds from the start of the experiment.
    state : ndarray or csc_array
        State at the end of the experiment, in the laboratory frame.
    trajectory : list of ndarray or csc_array
        States recorded during the experiment if ``record_points`` is given to ``simulate``, starting with the initial
        state. They are in the rotating frame if the experiment has one, so that a spin that is on resonance does not
        move. Give them to ``spinguin.visualisation.vector_components``.
    trajectory_times : ndarray
        Time of each recorded state in seconds from the start of the experiment. An ideal rotation takes no time.
    trajectory_elements : ndarray of int
        Index in ``Experiment.elements`` of the element during which each state was recorded. Simultaneous rotations
        of different isotopes are recorded together under the first of them.
    trajectory_progress : ndarray
        Fraction of the element that had passed when each state was recorded. The initial state has 1.
    approximations : list of str
        Approximations that were used.
    """

    signals: list = field(default_factory=list)
    times: list = field(default_factory=list)
    state: object = None
    trajectory: list = field(default_factory=list)
    trajectory_times: np.ndarray = field(default_factory=lambda: np.zeros(0))
    trajectory_elements: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    trajectory_progress: np.ndarray = field(default_factory=lambda: np.zeros(0))
    approximations: list = field(default_factory=list)

    @property
    def signal(self) -> np.ndarray:
        """
        Signal of the experiment if it has a single acquisition.
        """
        if len(self.signals) != 1:
            raise ValueError("The experiment does not have exactly one acquisition. Use 'signals'.")
        return self.signals[0]

    @property
    def time(self) -> np.ndarray:
        """
        Time axis of the experiment if it has a single acquisition.
        """
        if len(self.times) != 1:
            raise ValueError("The experiment does not have exactly one acquisition. Use 'times'.")
        return self.times[0]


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


def simulate(
    spin_system: SpinSystem,
    experiment: Experiment,
    record_points: int=0,
) -> Result:
    """
    Simulate an experiment on a spin system.

    The elements are processed in chronological order. The state is kept in the laboratory frame, and the drift
    Liouvillian ``-iH - R`` is built for each distinct static field and reused, as are the propagators of equal steps.
    If the experiment has a rotating frame, the state is transformed to it exactly for the ideal rotations and the
    acquisitions. A step with a drive is propagated in the rotating frame with the secular approximation of
    ``rotating_frame`` and the rotating-wave approximation of the drive. The global ``parameters.magnetic_field`` is
    only the default of the initial field and is never changed.

    Approximations of the treatment are recorded in ``Result.approximations``. Not yet implemented are shaped
    waveforms, drives in the laboratory frame, chemical exchange during steps and the receiver phase.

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

    # Ensure that the basis is available.
    require(spin_system, "basis.basis", "simulating an experiment")

    # Prepare the result, the held field, the absolute time and the caches.
    result = Result()
    frame = experiment.frame
    unit = experiment.unit
    held_field = None
    rho = None
    time_now = 0.0
    liouvillians = {}
    rotating_liouvillians = {}
    frame_frequencies = {}
    propagators = {}
    rotations = {}
    fields_used = set()
    drives_used = False
    times_recorded = []
    elements_recorded = []
    progress_recorded = []

    # Check the rotating frame: its isotopes must be in the spin system and its field constant, because the reference
    # frequencies of a spectrometer do not follow a field that changes during the experiment.
    if frame is not None:
        for isotope in frame:
            if isotope not in spin_system.isotopes:
                raise ValueError(f"Isotope {isotope} of the rotating frame is not present in the spin system.")
        if experiment.static_field is None:
            raise ValueError("A rotating frame is not defined for an experiment in which the static field changes.")

    # The frame of the drives contains all isotopes, those not given at their frequency at zero chemical shift.
    if frame is not None:
        full_frame = {isotope: frame.get(isotope, 0.0) for isotope in dict.fromkeys(spin_system.isotopes)}

    def rotation(isotope, angle, phase):
        """Return the superoperator of an ideal rotation, built once for each isotope, angle and phase."""
        key = (isotope, angle, phase)
        if key not in rotations:
            rotations[key] = _rotation(spin_system, Rotate(isotope, angle, phase))
        return rotations[key]

    def record(rho_lab, key_B, time_point, progress):
        """Store a state at a time, in the rotating frame if there is one."""
        rho_recorded = rho_lab if frame is None else _to_rotating_frame(rho_lab, frame_frequencies[key_B], time_point)
        result.trajectory.append(rho_recorded)
        times_recorded.append(time_point)
        elements_recorded.append(index)
        progress_recorded.append(progress)

    groups = _rotation_groups(experiment.elements)
    for index, element in enumerate(experiment.elements):

        # The held field changes with an explicit field of the element.
        if isinstance(element, Initial) and element.field is not None:
            held_field = element.field
        elif isinstance(element, Step) and element.field is not None:
            held_field = element.field.B

        # Resolve the held field of the elements that need it, using the global field before any field is set.
        needs_field = isinstance(element, (Step, Acquire, Rotate)) or (
            isinstance(element, Initial) and (element.state is None or element.field is not None or record_points > 0)
        )
        if needs_field:
            B = field_vector(None) if held_field is None else held_field
            key_B = tuple(B)

        # Find the frequencies of the rotating frame at the field, where the frame is used. The initial state needs
        # them only to record it.
        uses_frame = isinstance(element, (Rotate, Acquire)) or (
            isinstance(element, Step) and element.duration > 0 and (len(element.drives) > 0 or record_points > 0)
        ) or (isinstance(element, Initial) and record_points > 0)
        if frame is not None and uses_frame and key_B not in frame_frequencies:
            frame_frequencies[key_B] = _frame_frequencies(spin_system, B[2], frame, unit)

        # Set the initial state to thermal equilibrium or to an operator, and record it.
        if isinstance(element, Initial):
            rho = equilibrium_state(spin_system, B=B) if element.state is None else state(spin_system, element.state)
            if record_points > 0:
                record(rho, key_B, time_now, 1.0)

        # Apply an ideal rotation, in the rotating frame if there is one.
        elif isinstance(element, Rotate):
            U = rotation(element.isotope, element.angle, element.phase)
            if record_points > 0 and groups[index] == index:

                # Rotate all simultaneous rotations of the group together in equal steps of the angle.
                members = [e for j, e in enumerate(experiment.elements) if groups[j] == index]
                omega = None if frame is None else frame_frequencies[key_B]
                rho_start = rho if frame is None else _to_rotating_frame(rho, omega, time_now)
                for k in range(1, record_points + 1):
                    rho_part = rho_start
                    for member in members:
                        partial = rotation(member.isotope, member.angle * k / record_points, member.phase)
                        rho_part = partial @ rho_part
                    if frame is not None:
                        rho_part = _to_rotating_frame(rho_part, omega, time_now, inverse=True)
                    record(rho_part, key_B, time_now, k / record_points)
            if frame is None:
                rho = U @ rho
            else:
                omega = frame_frequencies[key_B]
                rho = _to_rotating_frame(U @ _to_rotating_frame(rho, omega, time_now), omega, time_now, inverse=True)
            if "Ideal (instantaneous) rotations." not in result.approximations:
                result.approximations.append("Ideal (instantaneous) rotations.")

        # Let the system evolve under the drift and the drives.
        elif isinstance(element, Step):
            fields_used.add(key_B)
            if element.duration == 0:
                continue

            # Build the drift Liouvillian of the field once.
            if key_B not in liouvillians:
                liouvillians[key_B] = _build_liouvillian(spin_system, B)

            # A step without drives is the exact evolution in the laboratory frame.
            if not element.drives:
                key = (key_B, element.duration)
                if key not in propagators:
                    propagators[key] = propagator(liouvillians[key_B], element.duration)
                if record_points > 0:
                    step_propagator = propagator(liouvillians[key_B], element.duration / record_points)
                    rho_step = rho
                    for k in range(1, record_points + 1):
                        rho_step = step_propagator @ rho_step
                        record(rho_step, key_B, time_now + element.duration * k / record_points,
                               k / record_points)
                rho = propagators[key] @ rho

            # A step with drives is propagated in the rotating frame, with the drives in the rotating-wave
            # approximation.
            else:
                for drive in element.drives:
                    if frame is None or drive.isotope not in frame:
                        raise ValueError(
                            f"A drive on {drive.isotope} needs a rotating frame that contains {drive.isotope}, "
                            "because drives are treated in the rotating-wave approximation."
                        )
                    _warn_drive_selectivity(spin_system, drive, B, frame, unit)
                if key_B not in rotating_liouvillians:
                    rotating_liouvillians[key_B] = rotating_frame(
                        spin_system, liouvillians[key_B], list(full_frame.keys()), list(full_frame.values()),
                        unit=unit, B=B[2],
                    )
                key = (key_B, element.duration, tuple((d.isotope, d.B1, d.phase) for d in element.drives))
                omega = frame_frequencies[key_B]
                if key not in propagators or record_points > 0:
                    L = rotating_liouvillians[key_B]
                    for drive in element.drives:
                        H_rf = rotating_frame_irradiation_hamiltonian(spin_system, drive.isotope, drive.B1, drive.phase)
                        L = L - 1j * H_rf
                    if key not in propagators:
                        propagators[key] = propagator(L, element.duration)
                    if record_points > 0:
                        step_propagator = propagator(L, element.duration / record_points)
                        rho_step = _to_rotating_frame(rho, omega, time_now)
                        for k in range(1, record_points + 1):
                            rho_step = step_propagator @ rho_step
                            time_step = time_now + element.duration * k / record_points
                            record(_to_rotating_frame(rho_step, omega, time_step, inverse=True), key_B, time_step,
                                   k / record_points)
                rho_rotating = propagators[key] @ _to_rotating_frame(rho, omega, time_now)
                rho = _to_rotating_frame(rho_rotating, omega, time_now + element.duration, inverse=True)
                drives_used = True
            time_now += element.duration

        # Record the observables during free evolution, demodulated in the rotating frame if there is one.
        elif isinstance(element, Acquire):
            fields_used.add(key_B)
            if key_B not in liouvillians:
                liouvillians[key_B] = _build_liouvillian(spin_system, B)
            key = (key_B, element.dwell)
            if key not in propagators:
                propagators[key] = propagator(liouvillians[key_B], element.dwell)
            P = propagators[key]

            # Build the conjugated operator vectors of the observables once, so that each point needs only their
            # inner products with the state.
            observables = [element.observable] if isinstance(element.observable, str) else element.observable
            observable_vectors = [state(spin_system, observable).conj().T for observable in observables]
            signal = np.zeros((len(observables), element.npoints), dtype=complex)
            recorded = set()
            if record_points > 0:
                recorded = set(np.unique(np.round(np.linspace(0, element.npoints - 1, record_points)).astype(int)))
            for point in range(element.npoints):
                time_point = time_now + point * element.dwell
                if point in recorded:
                    record(rho, key_B, time_point, point / max(element.npoints - 1, 1))
                rho_measured = rho if frame is None else _to_rotating_frame(rho, frame_frequencies[key_B], time_point)
                for row, observable_vector in enumerate(observable_vectors):
                    signal[row, point] = (observable_vector @ rho_measured).trace()
                rho = P @ rho
            if isinstance(element.observable, str):
                signal = signal[0]
            result.signals.append(signal)
            result.times.append(time_now + element.dwell * np.arange(element.npoints))
            time_now += element.dwell * element.npoints

    # Record the approximations of the frame and the drives.
    if drives_used:
        result.approximations.append(
            f"Steps with drives in the rotating frame at {frame} {unit}: secular approximation of rotating_frame "
            f"(order {parameters.rotating_frame_order}), rotating-wave approximation, drive acting on the spins of "
            "the driven isotope only."
        )

    # Record the approximations of relaxation that depend on the fields of the experiment.
    if spin_system.relaxation.theory is not None:
        if len(fields_used) > 1:
            result.approximations.append(
                "Relaxation superoperator of the static field held at each time (quasi-static), also when the field "
                "has just changed."
            )
        if any(B[0] != 0 or B[1] != 0 or B[2] < 0 for B in map(np.array, fields_used)):
            result.approximations.append(
                "Relaxation superoperator built along z and rotated onto the field (isotropic tumbling)."
            )

    result.state = rho
    result.trajectory_times = np.array(times_recorded)
    result.trajectory_elements = np.array(elements_recorded, dtype=int)
    result.trajectory_progress = np.array(progress_recorded)

    return result
