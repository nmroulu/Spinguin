"""
Energy-level diagram of a spin system.

The diagram shows each energy level as a horizontal bar. One column is the levels at one value of a parameter, such as
the magnetic field, and the same state is connected from one column to the next by a dashed line, so that the course of
the levels and their crossings can be followed. Degenerate levels of a column are drawn side by side on one height.
The routine draws the energies and labels that it is given, and it does not diagonalise or name the states itself.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

# Width of the gap between two columns, in units of the width of a column.
COLUMN_GAP = 1.0

# Empty space at the ends of a bar, in units of the width of a column.
BAR_PADDING = 0.03

# Two levels of a column are degenerate if their energies differ by less than this fraction of the energy range.
DEGENERACY_TOLERANCE = 1e-6

# Distance between a level and its label, and between a label and the edge of the axes, in points.
LABEL_OFFSET = 5
LABEL_MARGIN = 3


def _fitted_limits(
    ax: Axes,
    texts_left: list,
    texts_right: list,
    x_left: float,
    x_right: float,
) -> tuple[float, float]:
    """
    Find the limits of the horizontal axis at which the labels beside the diagram just fit into the axes.

    The labels have a fixed size in points, while the diagram scales with the width of the axes. The limits are chosen
    so that the widest label on each side ends a small margin inside the axes, for the current size of the axes.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes of the diagram.
    texts_left : list of matplotlib.text.Annotation
        Labels on the left of the diagram.
    texts_right : list of matplotlib.text.Annotation
        Labels on the right of the diagram.
    x_left : float
        Left end of the diagram without labels, in data units.
    x_right : float
        Right end of the diagram without labels, in data units.

    Returns
    -------
    x_min : float
        Lower limit of the horizontal axis.
    x_max : float
        Upper limit of the horizontal axis.
    """

    # Measure the widest label on each side with its offset and margin, and the width of the axes, in pixels. The
    # labels are drawn without clipping, so that they are measured even when their level is outside the current limits.
    points = ax.figure.dpi / 72
    width_axes = ax.get_window_extent().width
    widths = []
    for texts in (texts_left, texts_right):
        widest = max((text.get_window_extent().width for text in texts), default=0.0)
        widths.append(widest + (LABEL_OFFSET + LABEL_MARGIN) * points if texts else 0.0)

    # The diagram takes the rest of the width, which fixes the data units per pixel.
    per_pixel = (x_right - x_left) / max(width_axes - sum(widths), 0.2 * width_axes)

    return x_left - widths[0] * per_pixel, x_right + widths[1] * per_pixel


def _column_layout(
    energies: np.ndarray,
    x_left: float,
) -> tuple[list, list]:
    """
    Place the levels of one column, with degenerate levels side by side.

    Parameters
    ----------
    energies : ndarray
        Energies of the levels of the column.
    x_left : float
        Position of the left edge of the column. The column is one unit wide.

    Returns
    -------
    bars : list of tuple
        Left and right end of the bar of each level, in the order of ``energies``.
    groups : list of list
        Indices of the levels of each group of degenerate levels, from the lowest energy up.
    """

    # Group the levels of equal energy, going up in energy.
    tolerance = DEGENERACY_TOLERANCE * max(np.ptp(energies), np.finfo(float).tiny)
    order = np.argsort(energies, kind="stable")
    groups = [[int(order[0])]]
    for index in order[1:]:
        if energies[index] - energies[groups[-1][-1]] < tolerance:
            groups[-1].append(int(index))
        else:
            groups.append([int(index)])

    # Share the width of the column between the levels of a group.
    bars = [None] * len(energies)
    for group in groups:
        for k, index in enumerate(group):
            width = 1 / len(group)
            bars[index] = (
                x_left + k * width + BAR_PADDING,
                x_left + (k + 1) * width - BAR_PADDING,
            )

    return bars, groups


def plot_energy_levels(
    energies: np.ndarray | list,
    labels_left: list | None=None,
    labels_right: list | None=None,
    column_labels: list | None=None,
    link: bool=True,
    energy_format: str | None=None,
    arrows: list | None=None,
    arrow_format: str="{:.4g}",
    ylabel: str="Energy",
    ax: Axes | None=None,
) -> Figure:
    """
    Draw an energy-level diagram with Matplotlib.

    Usage::

        energies, states, overlap = sg.track_eigenstates(spin_system, fields, interactions=["zeeman", "J_coupling"])
        sg.visualisation.plot_energy_levels(
            energies / (2 * np.pi),
            labels_left=sg.state_labels(spin_system, states[0], "coupled"),
            labels_right=sg.state_labels(spin_system, states[-1]),
            column_labels=[f"{B:.3g} T" for B in fields],
            ylabel="Energy (Hz)",
        )

    Each level is a horizontal bar. A one-dimensional ``energies`` is one column of levels. A two-dimensional
    ``energies`` has one column for each value of a parameter, for example the energies at several fields, and the
    same state is connected from each column to the next by a dashed line. The state is the one in the same position of
    the list, so ``energies`` must be in the order in which the states are followed, as the output of
    ``track_eigenstates`` is. Plain ``numpy.linalg.eigh`` output is in order of energy, and then the lines do not
    cross. The lines are a correlation diagram: they show which level continues into which as the parameter changes,
    as in an infinitely slow change of it. They are a way to keep track of the states and do not describe a real sweep,
    where the populations depend on its rate. The energies are drawn as given, in the unit of the caller.

    Levels of equal energy in a column, such as the triplet at zero field, share the width of the column side by side.
    The labels are written beside the diagram, those of the first column on its left and those of the last column on
    its right, and those of the levels of a group of degenerate levels together on one line. Different labels at the
    two sides name the same states in the bases that suit each end, such as ``|F, m_F>`` at zero field and the product
    kets at a high field.

    Parameters
    ----------
    energies : array-like
        Energies of the levels, of shape (n_levels,) for one column or (n_columns, n_levels) for several.
    labels_left : list of str, default=None
        Labels of the levels of the first column, in the order of ``energies``, written to its left as Matplotlib math
        text, for example those of ``state_labels``. If None, they are not written.
    labels_right : list of str, default=None
        Labels of the levels of the last column, written to its right. If None, they are not written.
    column_labels : list of str, default=None
        Names of the columns, written under them, for example the values of the parameter. If None, they are not shown.
    link : bool, default=True
        If True, connect the same state of neighbouring columns by a dashed line.
    energy_format : str, default=None
        Format of the energy written above each level, for example ``"{:.2f}"``. If None, the energies are not written.
    arrows : list of tuple, default=None
        Transitions to draw as vertical arrows, each ``(column, level_from, level_to)`` with the indices of the levels
        as given in ``energies``. The difference of the energies is written on the arrow.
    arrow_format : str, default="{:.4g}"
        Format of the energy difference written on an arrow.
    ylabel : str, default="Energy"
        Label of the energy axis. It should name the unit of ``energies``.
    ax : matplotlib.axes.Axes, default=None
        Axes to draw into. If None, a new figure is made.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure with the diagram.
    """

    import matplotlib.pyplot as plt

    # Arrange the energies in columns and give each state its colour, in the default colours of Matplotlib.
    energies = np.atleast_2d(np.asarray(energies, dtype=float))
    n_columns, n_levels = energies.shape
    colours = [f"C{i % 10}" for i in range(n_levels)]

    # Make the axes.
    if ax is None:
        _, ax = plt.subplots(figsize=(1.5 + 2.2 * n_columns, 5))

    # Place the levels and draw them.
    bars = []
    texts_left, texts_right = [], []
    pitch = 1 + COLUMN_GAP
    for c in range(n_columns):
        column_bars, groups = _column_layout(energies[c], c * pitch)
        bars.append(column_bars)
        for i in range(n_levels):
            ax.hlines(energies[c, i], *column_bars[i], color=colours[i], linewidth=2.5)

        # Write the energies above each group of levels, and the labels beside the first and the last column.
        for group in groups:
            x_middle = 0.5 * (column_bars[group[0]][0] + column_bars[group[-1]][1])
            energy = energies[c, group[0]]
            if energy_format is not None:
                ax.annotate(energy_format.format(energy), (x_middle, energy), xytext=(0, 3),
                            textcoords="offset points", ha="center", va="bottom", fontsize=8)
            if c == 0 and labels_left is not None:
                texts_left.append(ax.annotate(", ".join(labels_left[i] for i in group),
                                              (column_bars[group[0]][0], energy), xytext=(-LABEL_OFFSET, 0),
                                              textcoords="offset points", ha="right", va="center", fontsize=9,
                                              annotation_clip=False))
            if c == n_columns - 1 and labels_right is not None:
                texts_right.append(ax.annotate(", ".join(labels_right[i] for i in group),
                                               (column_bars[group[-1]][1], energy), xytext=(LABEL_OFFSET, 0),
                                               textcoords="offset points", ha="left", va="center", fontsize=9,
                                               annotation_clip=False))

    # Connect the same state of neighbouring columns.
    if link:
        for c in range(n_columns - 1):
            for i in range(n_levels):
                ax.plot([bars[c][i][1], bars[c + 1][i][0]], [energies[c, i], energies[c + 1, i]],
                        color=colours[i], linestyle="--", linewidth=1)

    # Draw the transitions with their energy differences.
    for column, level_from, level_to in arrows or []:
        x_arrow = 0.5 * sum(bars[column][level_from])
        y_from, y_to = energies[column, level_from], energies[column, level_to]
        ax.annotate("", xy=(x_arrow, y_to), xytext=(x_arrow, y_from),
                    arrowprops={"arrowstyle": "->", "color": "0.3", "linewidth": 1.2})
        ax.annotate(arrow_format.format(abs(y_from - y_to)), (x_arrow, 0.5 * (y_from + y_to)), xytext=(4, 0),
                    textcoords="offset points", ha="left", va="center", fontsize=8, color="0.3")

    # Style the axes: only the energy axis is shown, and the columns are named under their bars.
    ax.set_ylabel(ylabel)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    x_left = 0.0 if texts_left else -0.2
    x_right = (n_columns - 1) * pitch + (1.0 if texts_right else 1.2)
    ax.set_xlim(*_fitted_limits(ax, texts_left, texts_right, x_left, x_right))
    ax.set_xticks([c * pitch + 0.5 for c in range(n_columns)] if column_labels is not None else [])
    if column_labels is not None:
        ax.set_xticklabels(column_labels)
    ax.tick_params(axis="x", length=0)

    return ax.figure
