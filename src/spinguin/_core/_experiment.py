"""
Description of experiments and their results.

An experiment is an ordered list of elements, such as steps with controls, instantaneous operations on the state and
acquisitions. The free evolution of the spin system under the Hamiltonian, relaxation and exchange is always present,
and the controls are added on top of it. The description is independent of the spin system and maps onto the pulse
sequence diagrams of the NMR literature. The simulation of an experiment is ``simulate`` in ``_simulate``. The design
and its approximations are documented in the development notes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Literal

import numpy as np

from spinguin._core._interactions import field_vector
from spinguin._core._nmr_isotopes import gamma


# A component of a field that is given as a function counts as zero below this magnitude in T, or below this fraction of
# the largest component.
FIELD_ROUNDING = 1e-18
FIELD_ROUNDING_RELATIVE = 1e-12


def _field_text(B: np.ndarray) -> str:
    """
    Write a field in T, as a number if it is along z.
    """
    if B[0] == 0 and B[1] == 0:
        return f"{B[2]:g} T"

    return f"({B[0]:g}, {B[1]:g}, {B[2]:g}) T"


class Field:
    """
    Static magnetic field during a step, which holds its final value afterwards.

    Parameters
    ----------
    B : float, array-like of length 3 or callable
        Field in T. A scalar is the component along z and an array holds the components along x, y and z. For a field
        that changes during the step, give a function of the time in seconds from the start of the step that returns
        such a value. ``Ramp`` is the shorthand for a change from one value to another.
    """

    # A field of its own does not depend on the field that is on before the step.
    needs_held = False

    def __init__(self, B: float | tuple | list | np.ndarray | Callable) -> None:

        # A function describes a field that changes, anything else is a constant field.
        self.function = B if callable(B) else None
        self.B = None if callable(B) else field_vector(B)

    @property
    def changes(self) -> bool:
        """
        True if the field changes during the step.
        """
        return self.B is None

    def at(self, time: float, held: np.ndarray | None=None) -> np.ndarray:
        """
        Return the field at a time.

        Parameters
        ----------
        time : float
            Time in seconds from the start of the step.
        held : ndarray, default=None
            Field that is on before the step, which a ramp may start from.

        Returns
        -------
        ndarray
            Field components along x, y and z in T.
        """
        if self.function is None:
            return self.B

        # Rounding errors of the function, such as the sine of pi next to a larger component, are not fields.
        B = field_vector(self.function(time))
        return np.where(np.abs(B) < max(FIELD_ROUNDING, FIELD_ROUNDING_RELATIVE*np.abs(B).max()), 0.0, B)

    def final(self, duration: float, held: np.ndarray | None=None) -> np.ndarray:
        """
        Return the field at the end of a step of the given duration, which is held afterwards.

        Parameters
        ----------
        duration : float
            Duration of the step in seconds.
        held : ndarray, default=None
            Field that is on before the step.

        Returns
        -------
        ndarray
            Field components along x, y and z in T.
        """
        return self.at(duration, held)

    def __repr__(self) -> str:
        return "Field(B(t))" if self.changes else f"Field(B={tuple(float(b) for b in self.B)} T)"


class _RampField(Field):
    """
    Field that goes from one value to another along a given shape, see ``Ramp``.

    Parameters
    ----------
    duration : float
        Duration of the ramp in seconds.
    end : float or array-like of length 3
        Field at the end in T.
    start : float or array-like of length 3 or None
        Field at the start in T. None is the field that is on before the step.
    shape : str or callable
        Shape of the ramp.
    tau : float or None
        Time constant of the exponential shape in seconds.

    Raises
    ------
    ValueError
        Raised if the shape or its time constant is not valid.
    """

    def __init__(
        self,
        duration: float,
        end: float | tuple | list | np.ndarray,
        start: float | tuple | list | np.ndarray | None,
        shape: str | Callable,
        tau: float | None,
    ) -> None:

        # Check the shape and its time constant.
        if not callable(shape) and shape not in ("linear", "exponential", "cosine"):
            raise ValueError("The shape of a ramp is 'linear', 'exponential', 'cosine' or a function.")
        if callable(shape) and not (np.isclose(shape(0.0), 0) and np.isclose(shape(1.0), 1)):
            raise ValueError("A shape function must go from 0 at 0 to 1 at 1.")
        if (shape == "exponential") != (tau is not None):
            raise ValueError("The time constant 'tau' belongs to the exponential shape, which needs it.")
        if tau is not None and tau <= 0:
            raise ValueError("The time constant 'tau' must be positive.")

        self.function = None
        self.B = None
        self.duration = duration
        self.end = field_vector(end)
        self.start = None if start is None else field_vector(start)
        self.shape = shape
        self.tau = tau

    @property
    def needs_held(self) -> bool:
        """
        True if the ramp starts from the field that is on before the step.
        """
        return self.start is None

    def progress(self, time: float) -> float:
        """
        Return the fraction of the change that has happened at a time, from 0 at the start to 1 at the end.

        Parameters
        ----------
        time : float
            Time in seconds from the start of the ramp.

        Returns
        -------
        float
            Fraction of the change.
        """
        u = min(max(time/self.duration, 0.0), 1.0)
        if self.shape == "linear":
            return u
        if self.shape == "cosine":
            return (1 - np.cos(np.pi*u))/2
        if self.shape == "exponential":
            return np.expm1(-u*self.duration/self.tau)/np.expm1(-self.duration/self.tau)

        return self.shape(u)

    def at(self, time: float, held: np.ndarray | None=None) -> np.ndarray:
        start = held if self.start is None else self.start
        return start + (self.end - start)*self.progress(time)

    def final(self, duration: float, held: np.ndarray | None=None) -> np.ndarray:
        return self.end

    def __repr__(self) -> str:
        start = "the held field" if self.start is None else _field_text(self.start)
        shape = "function" if callable(self.shape) else self.shape
        tau = "" if self.tau is None else f", tau={self.tau:g} s"
        return f"from {start} to {_field_text(self.end)}, {shape}{tau}"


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
    after the step, at its final value if it changes during the step.

    Parameters
    ----------
    duration : float
        Duration in seconds.
    controls : Field or Drive
        Controls that are on during the step. At most one ``Field``, and at most one ``Drive`` per isotope.
    label : str, default=None
        Optional label used in the description.
    slices : int, default=None
        Number of slices of constant field with which a field that changes during the step is simulated. By default
        ``simulate`` chooses it. Give it for a field that oscillates, which the automatic choice may not resolve. If
        states are recorded, it is rounded up to a multiple of ``record_points``.

    Raises
    ------
    ValueError
        Raised if the duration is negative or the controls or the slices are not allowed.
    """

    def __init__(
        self,
        duration: float,
        *controls: Field | Drive,
        label: str | None=None,
        slices: int | None=None,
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
        changes = bool(fields) and fields[0].changes
        if changes and duration == 0:
            raise ValueError("A field that changes needs a step of positive duration, "
                             "use SetField for a sudden change.")
        if changes and drives:
            raise ValueError("A drive cannot be on while the static field changes, because its frame needs one field.")
        if slices is not None and (not changes or slices < 1):
            raise ValueError("'slices' is a positive number for a step whose field changes.")

        self.duration = duration
        self.field = fields[0] if fields else None
        self.drives = drives
        self.label = label
        self.slices = slices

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


class Ramp(Step):
    """
    Change the static field gradually from one value to another, which is then held.

    The field is ``start + (end - start) s(t)``, where ``s`` goes from 0 to 1 over the duration. For a field vector all
    components follow the same ``s``, so the field moves along a straight line. For another path, such as a rotation of
    a field of fixed strength, use ``Step`` with a ``Field`` that is a function of time.

    Parameters
    ----------
    duration : float
        Duration in seconds.
    end : float or array-like of length 3
        Field at the end in T, see ``Field``.
    start : float or array-like of length 3, default=None
        Field at the start in T. By default the ramp starts from the field that is on. Another value is a sudden change
        at the start.
    shape : {'linear', 'exponential', 'cosine'} or callable, default='linear'
        Shape ``s`` of the ramp. ``'exponential'`` is ``(1 - exp(-t/tau)) / (1 - exp(-duration/tau))``, which for
        ``duration = tau ln(start/end)`` is the decay ``start * exp(-t/tau)``. ``'cosine'`` is
        ``(1 - cos(pi t/duration)) / 2``, which starts and ends smoothly. A function gets ``t/duration`` and must go
        from 0 to 1.
    tau : float, default=None
        Time constant of the exponential shape in seconds.
    slices : int, default=None
        Number of slices of constant field of the simulation, see ``Step``.

    Raises
    ------
    ValueError
        Raised if the duration is not positive or the shape is not valid.
    """

    def __init__(
        self,
        duration: float,
        end: float | tuple | list | np.ndarray,
        start: float | tuple | list | np.ndarray | None=None,
        shape: str | Callable="linear",
        tau: float | None=None,
        slices: int | None=None,
    ) -> None:
        if duration <= 0:
            raise ValueError("A ramp needs a positive duration, use SetField for a sudden change.")
        super().__init__(duration, _RampField(duration, end, start, shape, tau), slices=slices)

    def __repr__(self) -> str:
        return f"Ramp({self.duration:g} s, {self.field!r})"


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


def _field_history(elements: list) -> list:
    """
    Find the static field at the start and at the end of each element.

    The field is None where the experiment has not set it. A ramp that starts from such a field uses
    ``parameters.magnetic_field``.

    Parameters
    ----------
    elements : list
        Flat list of elements.

    Returns
    -------
    history : list of tuple
        Field at the start and at the end of each element. They differ if the field changes during the element.
    """

    held = None
    history = []
    for element in elements:
        if isinstance(element, Initial) and element.field is not None:
            held = element.field
        if isinstance(element, Step) and element.field is not None:
            if held is None and element.field.needs_held:
                held = field_vector(None)
            if element.field.changes:
                history.append((element.field.at(0.0, held), element.field.final(element.duration, held)))
            else:
                history.append((element.field.B, element.field.B))
            held = history[-1][1]
        else:
            history.append((held, held))

    return history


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

        if any(isinstance(e, Step) and e.field is not None and e.field.changes for e in self.elements):
            return None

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
    trajectory_fields : ndarray
        Static field in T at the time of each recorded state, one row for each state.
    slices : list of int
        Number of slices of each step in which the static field changes, in order.
    """

    signals: list = field(default_factory=list)
    times: list = field(default_factory=list)
    state: object = None
    trajectory: list = field(default_factory=list)
    trajectory_times: np.ndarray = field(default_factory=lambda: np.zeros(0))
    trajectory_elements: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    trajectory_progress: np.ndarray = field(default_factory=lambda: np.zeros(0))
    approximations: list = field(default_factory=list)
    trajectory_fields: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    slices: list = field(default_factory=list)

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
