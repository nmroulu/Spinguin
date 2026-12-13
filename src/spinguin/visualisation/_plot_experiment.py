"""
Pulse sequence diagram of an experiment.

The diagram is drawn from the description of the experiment, so that it can be compared directly with the diagram of a
paper. It has one row for each driven isotope, one for each component of the static field that is used, one for an
acquisition that does not belong to a single isotope and one for the durations. The initial state is written in a narrow
column at the left. The horizontal axis is schematic and not to scale, because pulses and delays differ by many
orders of magnitude. Every element has a minimum width, and longer elements are wider by a fixed amount for each decade
of their duration. The heights of the field rows are schematic too: the values that occur are evenly spaced by size, so
that for example 10 nT, 1 mT and 2 T can all be told apart.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import numpy as np

from spinguin._core._experiment import (
    Acquire,
    Experiment,
    Initial,
    Ramp,
    Repeat,
    Rotate,
    Step,
    _field_history,
)
from spinguin._core._interactions import field_vector

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from spinguin._core._spin_system import SpinSystem

# Widths of the elements on the schematic time axis. The element of the shortest duration of the experiment has the
# minimum width, and each decade of duration adds the same width. An acquisition needs room for its signal, and a step
# in which the field changes for the course of the field and its text.
WIDTH_MINIMUM = 1.0
WIDTH_PER_DECADE = 0.5
WIDTH_ACQUISITION_MINIMUM = 2.0
WIDTH_CHANGE_MINIMUM = 2.5
WIDTH_ROTATION = 0.25

# Heights of the rows in the figure.
ROW_HEIGHT = 0.9

# Number of points with which the course of a changing field is drawn.
FIELD_POINTS = 201

# Longest text of the operators of an acquisition that is written out in full.
OBSERVABLE_LENGTH = 24


def _format_value(value: float, unit: str) -> str:
    """
    Format a value with an SI prefix, for example ``12.5 us``.

    Parameters
    ----------
    value : float
        Value in the base unit.
    unit : str
        Base unit, for example ``'s'`` or ``'T'``.

    Returns
    -------
    text : str
        Formatted value.
    """

    # Choose the prefix that gives a number between 1 and 1000.
    if value == 0:
        return f"0 {unit}"
    prefixes = [(1e0, ""), (1e-3, "m"), (1e-6, "µ"), (1e-9, "n"), (1e-12, "p")]
    for factor, prefix in prefixes:
        if abs(value) >= factor:
            return f"{value / factor:.3g} {prefix}{unit}"

    return f"{value:.3g} {unit}"


def _isotope_label(isotope: str) -> str:
    """
    Write an isotope with a superscript mass number in Matplotlib math text, for example ``13C`` as ``$^{13}$C``.
    """

    digits = "".join(character for character in isotope if character.isdigit())

    return f"$^{{{digits}}}${isotope[len(digits):]}"


def _observables(acquire: Acquire) -> list:
    """
    Return the observables of an acquisition as a list of strings.
    """

    return [acquire.observable] if isinstance(acquire.observable, str) else list(acquire.observable)


def _channel(acquire: Acquire, spin_system: SpinSystem | None) -> str | None:
    """
    Find the isotope that an acquisition belongs to.

    An acquisition belongs to an isotope if all its observables are sums of single-spin operators, such as
    ``I(-,0)`` or ``I(z,13C)``, of the spins of that isotope. Spins given by their index can only be assigned to an
    isotope if the spin system is given.

    Parameters
    ----------
    acquire : Acquire
        Acquisition to assign.
    spin_system : SpinSystem or None
        Spin system that gives the isotopes of the spin indices.

    Returns
    -------
    isotope : str or None
        Isotope of the acquisition, or None if it does not belong to a single isotope or cannot be assigned.
    """

    isotopes = set()
    for observable in _observables(acquire):

        # Only sums of single-spin operators are assigned, so anything else between the operators rules it out.
        if re.sub(r"I\([^)]*\)", "", observable).replace(" ", "").strip("+-") != "":
            return None
        for argument in re.findall(r"I\(([^)]*)\)", observable):
            spin = argument.split(",")[-1].strip()
            if spin.isdigit():
                if spin_system is None or int(spin) >= len(spin_system.isotopes):
                    return None
                isotopes.add(spin_system.isotopes[int(spin)])
            else:
                isotopes.add(spin)

    return isotopes.pop() if len(isotopes) == 1 else None


def _observable_text(acquire: Acquire) -> str:
    """
    Write the operators that an acquisition records, in the notation of the experiment description.

    The operators are written out if they are short. Operators of one component on several spins, such as
    ``I(y,0)`` to ``I(y,3)``, are written as ``I(y,k), k = 0-3``. Anything more complicated is counted, with the
    first operator if that is short, and the whole list is in ``Experiment.describe()``.

    Parameters
    ----------
    acquire : Acquire
        Acquisition to describe.

    Returns
    -------
    text : str
        Text of the operators.
    """

    observables = _observables(acquire)
    text = ", ".join(observables)
    if len(text) <= OBSERVABLE_LENGTH:
        return text

    # Operators of the same component on spins that are given by their indices.
    matches = [re.fullmatch(r"I\(([^,()]+),(\d+)\)", observable.replace(" ", "")) for observable in observables]
    if all(matches) and len({match.group(1) for match in matches}) == 1:
        spins = [int(match.group(2)) for match in matches]
        if spins == list(range(spins[0], spins[0] + len(spins))):
            return f"I({matches[0].group(1)},k), k = {spins[0]}-{spins[-1]}"
        return f"I({matches[0].group(1)},k), k = {', '.join(str(spin) for spin in spins)}"

    # Other operators are counted, with the first one if it is short.
    count = f"{len(observables)} operator{'s' if len(observables) > 1 else ''}"
    if len(observables[0]) <= OBSERVABLE_LENGTH:
        return f"{count}, first {observables[0]}"

    return f"{count}, see describe()"


def _duration(item) -> float:
    """
    Return the duration in seconds of an element of an experiment, zero for the elements that take no time.
    """

    if isinstance(item, Acquire):
        return item.npoints * item.dwell
    if isinstance(item, Step):
        return item.duration

    return 0.0


def _shortest_duration(items: list) -> float:
    """
    Find the shortest duration above zero among the elements, including those inside repetitions.

    Parameters
    ----------
    items : list
        Elements, nested lists and repetitions.

    Returns
    -------
    shortest : float
        Shortest duration in seconds, or 1.0 if no element takes time.
    """

    durations = []
    for item in items:
        if isinstance(item, (list, tuple)):
            durations.append(_shortest_duration(item))
        elif isinstance(item, Repeat):
            durations.append(_shortest_duration(item.elements))
        elif _duration(item) > 0:
            durations.append(_duration(item))

    return min(durations) if durations else 1.0


def _layout(items: list, x: float, placed: list, brackets: list) -> float:
    """
    Place the elements on the schematic time axis, in chronological order.

    An element that takes time has the width ``WIDTH_MINIMUM`` plus ``WIDTH_PER_DECADE`` for each decade by which its
    duration exceeds the shortest duration of the experiment. The width grows with the duration and equal durations
    have equal widths, while a pulse of microseconds and a delay of seconds still fit in one figure.

    Parameters
    ----------
    items : list
        Elements, nested lists and repetitions.
    x : float
        Position where the first element starts.
    placed : list
        List to which ``(element, start, width)`` is appended for each element.
    brackets : list
        List to which ``(start, end, n)`` is appended for each repetition.

    Returns
    -------
    x : float
        Position after the last element.
    """

    return _place(items, x, placed, brackets, _shortest_duration(items))


def _place(items: list, x: float, placed: list, brackets: list, shortest: float) -> float:
    """
    Place the elements and the repetitions recursively, see ``_layout``. ``shortest`` is the shortest duration of the
    whole experiment in seconds.
    """

    for item in items:
        if isinstance(item, (list, tuple)):
            x = _place(item, x, placed, brackets, shortest)
        elif isinstance(item, Repeat):
            start = x
            x = _place(item.elements, x, placed, brackets, shortest)
            brackets.append((start, x, item.n))
        else:
            duration = _duration(item)
            if isinstance(item, Rotate):
                width = WIDTH_ROTATION
            elif duration > 0:
                width = WIDTH_MINIMUM + WIDTH_PER_DECADE * np.log10(duration / shortest)
                if isinstance(item, Acquire):
                    width = max(width, WIDTH_ACQUISITION_MINIMUM)
                elif isinstance(item, Step) and item.field is not None and item.field.changes:
                    width = max(width, WIDTH_CHANGE_MINIMUM)

            # The initial state and the instantaneous changes of the field take no space.
            else:
                width = 0.0

            # Ideal rotations of different isotopes directly after each other are simultaneous in the diagram.
            if isinstance(item, Rotate) and placed and isinstance(placed[-1][0], Rotate):
                group = [e.isotope for e, start, _ in placed if isinstance(e, Rotate) and start == placed[-1][1]]
                if item.isotope not in group:
                    placed.append((item, placed[-1][1], width))
                    continue

            placed.append((item, x, width))
            x += width

    return x


def _field_samples(placed: list) -> dict:
    """
    Sample the course of the field in the elements in which it changes.

    Parameters
    ----------
    placed : list
        ``(element, start, width)`` of each element of the diagram, in chronological order.

    Returns
    -------
    samples : dict
        For the index of each element with a changing field, the field in T at equally spaced times, one in each row.
    """

    history = _field_history([element for element, _, _ in placed])
    samples = {}
    for index, (element, _, _) in enumerate(placed):
        if isinstance(element, Step) and element.field is not None and element.field.changes:
            held = history[index - 1][1] if index > 0 else None
            if held is None and element.field.needs_held:
                held = field_vector(None)
            times = np.linspace(0, element.duration, FIELD_POINTS)
            samples[index] = np.array([element.field.at(time, held) for time in times])

    return samples


def _field_heights(values: list) -> tuple[np.ndarray, np.ndarray]:
    """
    Give the heights of a field row for the values of one component that occur in it.

    Zero is in the middle of the row. The positive values are evenly spaced by size above it and the negative values
    below it, so that values of very different size can be told apart.

    Parameters
    ----------
    values : list of float
        Values of the component at the plateaus and at the ends and extremes of the changes.

    Returns
    -------
    levels : ndarray
        Distinct values in increasing order, with zero.
    heights : ndarray
        Height of each of them between 0 and 1.
    """

    # Values that differ by rounding errors only share a height.
    distinct = []
    for value in sorted(values):
        if value != 0 and not (distinct and np.isclose(value, distinct[-1], rtol=1e-9, atol=0)):
            distinct.append(float(value))
    negative = [value for value in distinct if value < 0]
    positive = [value for value in distinct if value > 0]
    below = np.linspace(0.5, 0, len(negative) + 1)[:0:-1]
    heights = np.concatenate([below, np.linspace(0.5, 1, len(positive) + 1)])

    return np.array(negative + [0.0] + positive), heights


def _replaced_initial(placed: list) -> set:
    """
    Find the initial field that a change of the field replaces at the start, before any time has passed.

    Parameters
    ----------
    placed : list
        ``(element, start, width)`` of each element of the diagram, in chronological order.

    Returns
    -------
    replaced : set of int
        Indices of the initial element and of the elements without duration up to the change, or an empty set if the
        initial field holds for some time.
    """

    # Go through the elements after the initial state until one sets the field or takes time.
    for index, (element, _, _) in enumerate(placed):
        if isinstance(element, Initial) and element.field is not None:
            for later in range(index + 1, len(placed)):
                element_later, _, width = placed[later]
                if isinstance(element_later, Step) and element_later.field is not None:
                    return set(range(index, later))
                if width > 0:
                    break
            break

    return set()


def _draw_field(ax, placed: list, samples: dict, c: int, x_end: float, colour: str) -> None:
    """
    Draw the course of one component of the static field, with the values of its changes.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes of the field row.
    placed : list
        ``(element, start, width)`` of each element of the diagram, in chronological order.
    samples : dict
        Course of the field in the elements in which it changes, see ``_field_samples``.
    c : int
        Component, 0, 1 or 2 for x, y or z.
    x_end : float
        End of the diagram.
    colour : str
        Colour of the line.
    """

    # The levels are the values of the plateaus, and the ends and extremes of the changes. An initial field that is
    # replaced at the start is not drawn, because it holds for no time and is written in the initial-state column.
    history = _field_history([element for element, _, _ in placed])
    replaced = _replaced_initial(placed)
    values = [field[c] for index, pair in enumerate(history) if index not in replaced for field in pair
              if field is not None]
    values += [value for course in samples.values() for value in (course[:, c].min(), course[:, c].max())]
    levels, heights = _field_heights(values)

    # Follow the field through the elements. Each entry of the changes is the position and the text of a new value.
    xs, ys, changes = [], [], []
    value = None
    for index, (element, x, width) in enumerate(placed):
        sets_field = (isinstance(element, Initial) and element.field is not None) or (
            isinstance(element, Step) and element.field is not None
        )
        if not sets_field:
            continue

        # A replaced initial field is not drawn, but a value equal to it is not written as new.
        if index in replaced:
            value = history[index][1][c]
            continue
        course = samples[index][:, c] if index in samples else np.array([history[index][0][c]])
        height = np.interp(course, levels, heights)

        # A ramp is drawn with its own shape between the heights of its ends.
        if isinstance(element, Ramp):
            end_heights = np.interp([course[0], element.field.end[c]], levels, heights)
            progress = [element.field.progress(u * element.duration) for u in np.linspace(0, 1, FIELD_POINTS)]
            height = end_heights[0] + (end_heights[1] - end_heights[0]) * np.array(progress)

        # Join the new part to the previous value, if there is one.
        if ys:
            xs.append(x)
            ys.append(ys[-1])
        xs += list(x + width * np.linspace(0, 1, len(height))) if index in samples else [x]
        ys += list(height)

        # Write a new value, and for a change its ends, or its name if it has no simple ends.
        if index in samples and not np.allclose(course, course[0], rtol=1e-9, atol=0):
            text = "B(t)"
            if isinstance(element, Ramp):
                text = f"{_format_value(course[0], 'T')} → {_format_value(element.field.end[c], 'T')}"
            changes.append((x, width, text))
        elif value is not None and not np.isclose(course[0], value, rtol=1e-9, atol=0):
            changes.append((x, None, _format_value(course[0], "T")))
        elif value is None:
            if not isinstance(element, Initial):
                changes.append((x, None, _format_value(course[0], "T")))
        value = course[-1]

    # The field holds until the end of the diagram.
    ax.plot(xs + [x_end], ys + [ys[-1]], color=colour)
    ax.axhline(0.5, color="0.7", linewidth=0.5)

    # A new plateau has its value above the middle of its first part, a change above its own middle.
    for k, (x, width, text) in enumerate(changes):
        if width is None:
            end = changes[k + 1][0] if k + 1 < len(changes) else x_end
            width = min(end - x, 2 * WIDTH_MINIMUM)
        ax.text(x + width / 2, 1.1, text, ha="center", va="bottom", fontsize=8)


def plot_experiment(
    experiment: Experiment,
    spin_system: SpinSystem | None=None,
) -> Figure:
    """
    Draw the pulse sequence diagram of an experiment with Matplotlib.

    Drives are drawn as rectangles on the row of their isotope, with the flip angle and phase, ideal rotations as thin
    bars, the course of the static field for each component that is used, and the durations on the bottom row. The
    initial state is written in a column at the left of the rows. An acquisition is drawn as a decaying signal with
    the operators that are acquired (see ``_observable_text``), on the row of the isotope if the operator is a sum of
    single-spin operators of that isotope, and otherwise on a row of its own. A repetition is a bracket above the
    diagram and is drawn once. The time axis is not to scale: each element has a minimum width, and the width grows by
    the same amount for each decade of duration, counted from the shortest element of the experiment. The instantaneous
    changes of the field and the initial state take no space. A ramp is drawn with its shape and its first and last
    value, and a field that is a function of time with its course. The heights of the field rows are schematic: the
    values that occur are evenly spaced by size on each side of zero.

    Parameters
    ----------
    experiment : Experiment
        Experiment to draw.
    spin_system : SpinSystem, default=None
        Spin system of the experiment. It is needed to place an acquisition on the row of an isotope if its operators
        are given by the indices of the spins, as in ``I(-,0)``. Operators given by the isotope, as in ``I(-,13C)``,
        do not need it.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure with the diagram.
    """

    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    # Place the elements on the schematic axis.
    placed = []
    brackets = []
    x_end = _layout(experiment.items, 0.0, placed, brackets)

    # Find the rows: the isotopes that are driven, rotated or acquired in order of appearance, the components of the
    # field that are used, the acquisition if it does not belong to an isotope, and the durations.
    isotopes = []
    field_values = []
    separate_acquisition = False
    samples = _field_samples(placed)
    for index, (element, _, _) in enumerate(placed):
        if isinstance(element, Step):
            isotopes += [d.isotope for d in element.drives if d.isotope not in isotopes]
            if index in samples:
                field_values += list(samples[index])
            elif element.field is not None:
                field_values.append(element.field.B)
        elif isinstance(element, Rotate) and element.isotope not in isotopes:
            isotopes.append(element.isotope)
        elif isinstance(element, Initial) and element.field is not None:
            field_values.append(element.field)
        elif isinstance(element, Acquire):
            channel = _channel(element, spin_system)
            if channel is None:
                separate_acquisition = True
            elif channel not in isotopes:
                isotopes.append(channel)
    components = [c for c, name in enumerate("xyz") if any(value[c] != 0 for value in field_values)]
    rows = isotopes + [f"B{'xyz'[c]}" for c in components] + (["acquire"] if separate_acquisition else []) + ["delays"]

    # Create the figure with one axis per row, the colours following the default order. The blocks stand on the
    # bottom line of each row.
    fig = plt.figure(figsize=(10, ROW_HEIGHT * len(rows) + 0.8))
    grid = fig.add_gridspec(len(rows), 3, width_ratios=[0.04, 0.08, 1], wspace=0.02)
    axes = []
    for i in range(len(rows)):
        axes.append(fig.add_subplot(grid[i, 2], sharex=axes[0] if axes else None))
    colours = [f"tab:{name}" for name in ["blue", "orange", "green", "red", "purple", "brown"]]
    for ax in axes:
        ax.set_ylim(0, 1.6)
        ax.set_yticks([])
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1].set_xlim(-0.2, x_end + 0.2)
    axes[-1].set_xticks([])
    drive_rows = {isotope: axes[i] for i, isotope in enumerate(isotopes)}
    max_nu1 = max([d.nu1 for e, _, _ in placed if isinstance(e, Step) for d in e.drives] or [1.0])

    # Write the initial state in a column of its own at the left of all rows, leaving room for their labels.
    initial = experiment.elements[0]
    column = fig.add_subplot(grid[:, 0])
    column.set_xticks([])
    column.set_yticks([])
    column.set_facecolor("0.88")
    text = "thermal equilibrium" if initial.state is None else initial.state
    if initial.field is not None:
        along_z = initial.field[0] == 0 and initial.field[1] == 0
        text += f" at {_format_value(initial.field[2], 'T') if along_z else tuple(float(b) for b in initial.field)}"
    column.text(0.5, 0.5, f"initial: {text}", rotation=90, ha="center", va="center", fontsize=8)

    # Draw the drives, rotations, durations and acquisition.
    for element, x, width in placed:
        if isinstance(element, Step):
            for drive in element.drives:
                ax = drive_rows[drive.isotope]
                colour = colours[isotopes.index(drive.isotope) % len(colours)]
                ax.add_patch(Rectangle((x, 0), width, drive.nu1 / max_nu1, color=colour, alpha=0.8))
                angle = 360 * drive.nu1 * element.duration
                ax.text(x + width / 2, drive.nu1 / max_nu1 + 0.05, f"{angle:g}°, φ={drive.phase:g}°", ha="center",
                        va="bottom", fontsize=8)
            if element.duration > 0:
                axes[-1].annotate("", xy=(x, 0.5), xytext=(x + width, 0.5),
                                  arrowprops={"arrowstyle": "<->", "linewidth": 0.8, "shrinkA": 0, "shrinkB": 0})
                axes[-1].text(x + width / 2, 0.6, _format_value(element.duration, "s"), ha="center", va="bottom",
                              fontsize=8)
        elif isinstance(element, Rotate):
            ax = drive_rows[element.isotope]
            colour = colours[isotopes.index(element.isotope) % len(colours)]
            ax.add_patch(Rectangle((x, 0), width, 1, color=colour))
            ax.text(x + width / 2, 1.05, f"{element.angle:g}°, φ={element.phase:g}°", ha="center", va="bottom",
                    fontsize=8)
        elif isinstance(element, Acquire):
            channel = _channel(element, spin_system)
            ax = axes[rows.index("acquire")] if channel is None else drive_rows[channel]
            colour = "k" if channel is None else colours[isotopes.index(channel) % len(colours)]
            t = np.linspace(0, 1, 200)
            ax.plot(x + width * t, 0.5 + 0.4 * np.exp(-3 * t) * np.cos(40 * t), color=colour, linewidth=0.8)
            ax.text(x + width / 2, 1.05, f"{_observable_text(element)}, {element.npoints} × "
                    f"{_format_value(element.dwell, 's')}", ha="center", va="bottom", fontsize=8)
            duration = element.npoints * element.dwell
            axes[-1].annotate("", xy=(x, 0.5), xytext=(x + width, 0.5),
                              arrowprops={"arrowstyle": "<->", "linewidth": 0.8, "shrinkA": 0, "shrinkB": 0})
            axes[-1].text(x + width / 2, 0.6, _format_value(duration, "s"), ha="center", va="bottom", fontsize=8)

    # Draw the course of each component of the static field that is used. The initial field is in the column.
    for c in components:
        ax = axes[rows.index(f"B{'xyz'[c]}")]
        colour = colours[(len(isotopes) + components.index(c)) % len(colours)]
        _draw_field(ax, placed, samples, c, x_end, colour)
        ax.set_ylabel(f"B$_{'xyz'[c]}$", rotation=0, ha="right", va="center")

    # Label the rows of the isotopes, the acquisition and the durations.
    for i, isotope in enumerate(isotopes):
        axes[i].set_ylabel(_isotope_label(isotope), rotation=0, ha="right", va="center")
    if separate_acquisition:
        axes[rows.index("acquire")].set_ylabel("acquire", rotation=0, ha="right", va="center")
    axes[-1].set_ylabel("delays", rotation=0, ha="right", va="center")

    # Draw the brackets of the repetitions above the diagram.
    for start, end, n in brackets:
        axes[0].annotate("", xy=(start, 2.2), xytext=(end, 2.2), annotation_clip=False,
                         arrowprops={"arrowstyle": "-", "linewidth": 1.0})
        axes[0].text((start + end) / 2, 2.25, f"× {n}", ha="center", va="bottom", fontsize=9)

    # fig.tight_layout()

    return fig
