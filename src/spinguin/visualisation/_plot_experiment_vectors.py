"""
Vector figure of a simulated experiment.

The figure follows the pulse sequence diagram of the experiment: the horizontal axis of the component plots is the
time axis of ``plot_experiment``, where each element has a minimum width and the width grows with the logarithm of its
duration, so that instantaneous events take the width of their bar in the diagram and the slider names the element
that is going on. Playing moves along this axis at a constant speed, so that a short element is not passed in a
single frame.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from spinguin._core._experiment import (
    Acquire,
    Experiment,
    Initial,
    Ramp,
    Result,
    Rotate,
    Step,
    _field_history,
    _rotation_groups,
)
from spinguin.visualisation._plot_experiment import _format_value, _layout, _observable_text
from spinguin.visualisation._plot_vector import plot_vector
from spinguin.visualisation._vector import format_isotope, format_operator, vector_components

if TYPE_CHECKING:
    import plotly.graph_objects as go

    from spinguin._core._spin_system import SpinSystem


def _format_field(
    field: np.ndarray,
    markup: bool,
) -> str:
    """
    Write a static field, such as ``B_x = 58.7 µT``, ``B = 0 T`` or ``B = (1 µT, 2 µT, 0 T)``.

    Parameters
    ----------
    field : ndarray
        Field in T with three components.
    markup : bool
        If True, the component is a subscript of Plotly, otherwise it is written after the B.

    Returns
    -------
    text : str
        Text of the field.
    """

    nonzero = [c for c in range(3) if field[c] != 0]
    if len(nonzero) == 1:
        c = nonzero[0]
        return f"B<sub>{'xyz'[c]}</sub> = {_format_value(field[c], 'T')}" if markup \
            else f"B{'xyz'[c]} = {_format_value(field[c], 'T')}"

    return "B = " + (_format_value(0.0, "T") if not nonzero else
                     "(" + ", ".join(_format_value(value, "T") for value in field) + ")")


def _format_ramp(
    start: np.ndarray,
    end: np.ndarray,
    markup: bool,
) -> str:
    """
    Write the change of the static field in a ramp, such as ``B_z = 1 mT → 10 nT``.

    Parameters
    ----------
    start : ndarray
        Field at the start in T.
    end : ndarray
        Field at the end in T.
    markup : bool
        If True, the component is a subscript of Plotly, otherwise it is written after the B.

    Returns
    -------
    text : str
        Text of the change.
    """

    nonzero = [c for c in range(3) if start[c] != 0 or end[c] != 0]
    if len(nonzero) == 1:
        c = nonzero[0]
        name = f"B<sub>{'xyz'[c]}</sub>" if markup else f"B{'xyz'[c]}"
        return f"{name} = {_format_value(start[c], 'T')} → {_format_value(end[c], 'T')}"

    return f"{_format_field(start, markup)} → {_format_field(end, markup).split(' = ', 1)[1]}"


def _element_texts(experiment: Experiment) -> dict:
    """
    Write the text of each element that can be recorded, for the segments and the slider.

    The texts use the names of the elements of the experiment description and the notation of the pulse sequence
    diagram: flip angles with their phases, durations, and the operators of an acquisition. If the static field
    changes during the experiment, the field that is on during a delay, a pulse or an acquisition is written too,
    because it is what the diagram shows on the rows of the field. Otherwise the field is the same everywhere.

    Parameters
    ----------
    experiment : Experiment
        Experiment with its flat list of elements.

    Returns
    -------
    texts : dict
        For the index of each element, a pair of the short text of the segment and the longer text of the slider.
        Simultaneous rotations are described together under the first of them.
    """

    elements = experiment.elements
    groups = _rotation_groups(elements)
    history = _field_history(elements)
    fields = [end for _, end in history] if experiment.static_field is None else [None]*len(elements)
    texts = {}
    for index, element in enumerate(elements):
        if isinstance(element, Initial):
            texts[index] = ("initial", "Initial state")
        elif isinstance(element, Rotate) and groups[index] == index:
            members = [e for j, e in enumerate(elements) if groups[j] == index]
            short = "<br>".join(f"{m.angle:g}° {format_isotope(m.isotope)}, φ={m.phase:g}°" for m in members)
            long = "Rotation " + ", ".join(
                f"{format_isotope(m.isotope)} by {m.angle:g}° (φ={m.phase:g}°)" for m in members
            )
            texts[index] = (short, long)
        elif isinstance(element, Ramp):
            duration = _format_value(element.duration, "s")
            texts[index] = (f"ramp {duration}<br>{_format_ramp(*history[index], True)}",
                            f"Ramp of {duration}, {_format_ramp(*history[index], False)}")
        elif isinstance(element, Step) and element.field is not None and element.field.changes:
            duration = _format_value(element.duration, "s")
            texts[index] = (f"B(t)<br>{duration}", f"Changing field for {duration}")
        elif isinstance(element, Step) and element.duration > 0:
            if element.drives:
                short = "<br>".join(
                    f"{360 * d.nu1 * element.duration:g}° {format_isotope(d.isotope)}, φ={d.phase:g}°"
                    for d in element.drives
                )
                long = "Pulse " + ", ".join(
                    f"{format_isotope(d.isotope)} by {360 * d.nu1 * element.duration:g}° (φ={d.phase:g}°)"
                    for d in element.drives
                )
            else:
                short = _format_value(element.duration, "s")
                long = f"Delay of {short}"
            if fields[index] is not None:
                short += "<br>" + _format_field(fields[index], True)
                long += ", " + _format_field(fields[index], False)
            texts[index] = (short, long)
        elif isinstance(element, Acquire):
            duration = _format_value(element.npoints * element.dwell, "s")
            points = f"{element.npoints} × {_format_value(element.dwell, 's')}"
            short = f"acquire {_observable_text(element)}<br>{points}"
            long = f"Acquisition of {duration} ({points})"
            if fields[index] is not None:
                short += ", " + _format_field(fields[index], True)
                long += ", " + _format_field(fields[index], False)
            texts[index] = (short, long)

    return texts


def plot_experiment_vectors(
    spin_system: SpinSystem,
    experiment: Experiment,
    result: Result,
    spheres: list,
    quantity: str="expectation",
    unit: float=1.0,
    trail: float=0.25,
    unit_label: str | None=None,
    duration: float=10.0,
    common_scale: bool=False,
    acquisition: bool=False,
    rotation_seconds: float=1.0,
) -> go.Figure:
    """
    Plot the states recorded during an experiment as vectors in one or several spheres.

    The experiment must be simulated with ``record_points``. Each sphere has three operators as its axes, and each of
    its vectors is the values of these operators. The Cartesian spin operators of an isotope or a spin, which are the
    vector model of NMR, are the default. Other operators, such as the products of the operators of two spins, can be
    given as operator strings. The horizontal axis of the component plots follows the pulse sequence diagram of
    ``plot_experiment``, with a repetition drawn out, and the slider names the element that is going on and the time.
    The texts use the names and the notation of the experiment description and the diagram. If the static field changes
    during the experiment, they also give the field that is on during each delay, pulse and acquisition.

    When the figure is played, the cursor moves along the horizontal axis at a constant speed. The elements that take
    time, which are the delays, the pulses of finite length and the acquisitions, therefore take as long to play as
    they are wide in the diagram, which grows with the logarithm of their duration, so that a short pulse next to a
    long delay is still played smoothly. The ideal rotations take no time and are played in ``rotation_seconds``.

    The figure requires Plotly.

    Parameters
    ----------
    spin_system : SpinSystem
        Spin system of the simulation.
    experiment : Experiment
        Experiment that was simulated.
    result : Result
        Result of ``simulate(spin_system, experiment, record_points=...)``.
    spheres : list of dict
        One dictionary for each sphere with the entries ``vectors`` and, optionally, ``axes``. ``vectors``
        is a list in which each vector is either a spin index or an isotope, such as ``"1H"``, for the Cartesian
        operators of that spin or of all spins of the isotope, or a pair ``(name, [operator, operator, operator])`` of
        a name and three operators. An operator is an operator string or a state vector of ``state``, for example
        ``state(spin_system, "I(z,0) - I(z,1)") / 2`` for an operator with a coefficient. ``axes`` are the names of
        the three axes of the sphere, which can use the subscripts and superscripts of Plotly. By default the axes are
        named by the operators of the first vector, as ``I<sub>x</sub>`` for the Cartesian operators, where the vectors
        tell the spin, and as ``r1``, ``r2``, ``r3`` for state vectors. They are given in the legend of the sphere next
        to the general names of its axes, see ``plot_vector``.
    quantity : {'expectation', 'amplitude'}, default='expectation'
        What the axes show, see ``vector_components``. The vertical axes are titled ⟨a<sub>k</sub>⟩ for the expectation
        values ``Tr(a_k^dagger rho)`` of the operators a<sub>k</sub> of the axes, and c(a<sub>k</sub>) for their
        amplitudes ``Tr(a_k^dagger rho) / Tr(a_k^dagger a_k)``, followed by the unit and the name of the vector.
    unit : float, default=1.0
        The values are divided by it, for example by the equilibrium value of an operator.
    trail : float, default=0.25
        Length of the trail of each tip as a fraction of the horizontal axis, which is the width of the diagram. One is
        the whole history.
    unit_label : str, default=None
        Name of ``unit`` for the titles of the vertical axes, which can use the subscripts and superscripts of Plotly,
        such as ``"M<sub>0</sub>"``. If ``unit`` is not 1, the titles give it as a number by default.
    duration : float, default=10.0
        Time in seconds of playing all elements that take time once, in addition to ``rotation_seconds`` for each
        ideal rotation.
    common_scale : bool, default=False
        If True, all spheres have the same radius, so that the lengths can be compared.
    acquisition : bool, default=False
        If True, the recorded states of the acquisitions are shown. They can be much longer than the rest of the
        experiment.
    rotation_seconds : float, default=1.0
        Time in seconds of playing each group of simultaneous ideal rotations.

    Returns
    -------
    figure : plotly.graph_objects.Figure
        Figure of the vectors and their components.

    Raises
    ------
    ValueError
        Raised if the result has no recorded states.
    """

    if len(result.trajectory) == 0:
        raise ValueError("The result has no recorded states. Simulate with 'record_points'.")

    # Place the elements on the schematic axis of the diagram. The list is flat, so a repetition is drawn out.
    placed = []
    _layout(experiment.elements, 0.0, placed, [])
    starts = [start for _, start, _ in placed]
    widths = [width for _, _, width in placed]

    # Keep the recorded states of the acquisitions only if they are asked for.
    keep = np.array(
        [acquisition or not isinstance(experiment.elements[i], Acquire) for i in result.trajectory_elements]
    )
    states = [state for state, kept in zip(result.trajectory, keep) if kept]
    indices = result.trajectory_elements[keep]
    progress = result.trajectory_progress[keep]
    times = result.trajectory_times[keep]

    # Give each recorded state its position on the axis, the initial state at the end of its block.
    positions = np.array([starts[i] + p * widths[i] for i, p in zip(indices, progress)])

    # Write the text of each element for the segments of the axis and the slider.
    texts = _element_texts(experiment)
    recorded = list(dict.fromkeys(indices))
    segments = [(starts[i], starts[i] + widths[i], texts[i][0]) for i in recorded if widths[i] > 0]
    labels = [f"{texts[i][1]}, t = {t * 1e3:.4g} ms" for i, t in zip(indices, times)]

    # Give each state its time on the clock of playing. The elements that take time share the duration in proportion to
    # their width in the diagram, the ideal rotations take a fixed time, and the initial state and the other elements
    # without width take none.
    elements = experiment.elements
    lengths = {i: widths[i] if widths[i] > 0 and not isinstance(elements[i], Rotate) else 0.0 for i in recorded}
    total = sum(lengths.values())
    lengths = {i: duration * lengths[i] / total if lengths[i] > 0 else
               rotation_seconds if isinstance(elements[i], Rotate) else 0.0 for i in recorded}
    clock_starts = dict(zip(recorded, np.cumsum([0.0] + [lengths[i] for i in recorded])))
    playback = np.array([clock_starts[i] + p * lengths[i] for i, p in zip(indices, progress)])

    # Find the values of the operators of each vector in the recorded states, and name the vectors and the axes.
    components = []
    names = []
    vector_names = []
    for sphere in spheres:
        sphere_components = []
        sphere_vector_names = []
        cartesian = True
        for vector in sphere["vectors"]:
            if isinstance(vector, tuple):
                name, operators = vector
                cartesian = False
            else:
                name = format_isotope(vector) if isinstance(vector, str) else f"spin {vector}"
                operators = [f"I({c},{vector})" for c in "xyz"]
            sphere_components.append(vector_components(spin_system, states, operators, quantity) / unit)
            sphere_vector_names.append(name)
        components.append(sphere_components)
        vector_names.append(sphere_vector_names)
        if "axes" in sphere:
            names.append(list(sphere["axes"]))
        elif cartesian:
            names.append([f"I<sub>{c}</sub>" for c in "xyz"])
        else:
            names.append([format_operator(operator) if isinstance(operator, str) else f"r{k + 1}"
                          for k, operator in enumerate(sphere["vectors"][0][1])])

    # Name the quantity and its unit on the vertical axes. The three curves of a plot are the values of the operators of
    # the axes of the sphere, which are named a_k in the legend.
    if quantity == "expectation":
        ylabel = "⟨a<sub>k</sub>⟩"
    else:
        ylabel = "c(a<sub>k</sub>)"
    if unit_label is not None or unit != 1:
        ylabel += f" / {unit_label if unit_label is not None else f'{unit:.3g}'}"

    return plot_vector(
        components,
        values=positions,
        names=names,
        vector_names=vector_names,
        trail=trail,
        ylabel=ylabel,
        duration=duration,
        common_scale=common_scale,
        labels=labels,
        segments=segments,
        playback=playback,
    )
