"""
Interactive plot of one or several vectors in the space of three operators.

Each vector is drawn inside a sphere with the fading trail of its tip, next to
its three components, which are plotted to the left of the sphere. A slider and a play and pause button move the
vectors, the trails and the markers of the components together.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import re

import numpy as np

from spinguin.visualisation._vector import (
    CIRCLE_POINTS,
    COMPONENT_COLOURS,
    HEAD_LENGTH,
    HEAD_RADIUS,
    ROTATION_AXIS_COLOUR,
    SPHERE_COLOUR,
    TRAIL_COLOUR,
    VECTOR_COLOURS,
    _cone_mesh,
    _parse_spheres,
    _trail,
    _trail_length,
)

if TYPE_CHECKING:
    import plotly.graph_objects as go

# Width of the lines of the vectors and of the rotation axis in pixels.
VECTOR_WIDTH = 7

# Font size of the axis names of the sphere.
AXIS_NAME_SIZE = 16

# Font size of the legends, of the titles of the vertical axes and of the rest of the figure.
LEGEND_SIZE = 13
TITLE_SIZE = 14
FONT_SIZE = 14

# Size of the figure in pixels. The width is fixed, so that the figure does not stretch over a wide page. A sphere has
# its row of the figure, as high as two units or as the number of its vectors if that is more, and each of its vectors
# has a component plot of one unit to its left. The sphere takes this share of the width, and HORIZONTAL_SPACING is the
# space between the plots and the sphere as a fraction of the width.
WIDTH = 1100
HEIGHT_UNIT = 120
SPHERE_SHARE = 0.27
HORIZONTAL_SPACING = 0.02
MARGIN_LEFT = 30
MARGIN_RIGHT = 10
MARGIN_BOTTOM = 150

# The legends of the spheres stand side by side above the plots, with equal space between them and at the edges. Under
# the toolbar at the top there is MARGIN_TOOLBAR. A legend takes LEGEND_ENTRY pixels for each entry and LEGEND_PADDING
# in all, and a character of its text is LEGEND_CHARACTER wide, plus LEGEND_SYMBOL for the line symbol. LEGEND_GAP is
# the least space between two legends.
MARGIN_TOOLBAR = 40
LEGEND_ENTRY = 24
LEGEND_PADDING = 10
LEGEND_CHARACTER = 5.5
LEGEND_SYMBOL = 35
LEGEND_GAP = 20

# Texts above the component plots stand at the same height unless two of them would touch. Then one is raised above
# the other. The size of their font is FONT_SEGMENT, and CHARACTER_SEGMENT is the width of a character at this size,
# both in pixels. SEGMENT_GAP is the least distance between two texts at the same height.
FONT_SEGMENT = 12
CHARACTER_SEGMENT = 6.3
SEGMENT_GAP = 6
SEGMENT_SPACE = 8

# Largest number of positions of the slider, which keeps long simulations responsive.
SLIDER_STEPS = 200

# Largest number of frames per second of playing. Browsers cannot redraw the figure much faster than this.
FRAME_RATE = 12

# Colour and opacity of the lines of the sphere, which look like SPHERE_COLOUR on a white background. They are half
# transparent, because Plotly then draws the trails over them.
SPHERE_LINE_COLOUR = "#a0a0a0"
SPHERE_OPACITY = 0.5

# Largest number of points of a trail, which limits the size of the figure.
TRAIL_POINTS = 1000


def _sphere_traces(
    radius: float,
) -> list:
    """
    Draw a sphere as three great circles, with the three axes.

    Parameters
    ----------
    radius : float
        Radius of the sphere.

    Returns
    -------
    list
        Plotly traces of the sphere and the axes.
    """
    import plotly.graph_objects as go

    # Points of a circle with the radius of the sphere.
    angles = np.linspace(0, 2*np.pi, CIRCLE_POINTS)
    circle = radius*np.column_stack([np.cos(angles), np.sin(angles), np.zeros(CIRCLE_POINTS)])

    # Draw the great circle in each of the three coordinate planes by permuting the coordinates.
    traces = []
    for shift in range(3):
        points = np.roll(circle, shift, axis=1)
        traces.append(go.Scatter3d(x=points[:, 0], y=points[:, 1], z=points[:, 2], mode="lines",
                                   line=dict(color=SPHERE_LINE_COLOUR, width=2), opacity=SPHERE_OPACITY,
                                   hoverinfo="skip", showlegend=False))

    # Draw each axis.
    for k in range(3):
        points = radius*np.outer([-1, 1], np.eye(3)[k])
        traces.append(go.Scatter3d(x=points[:, 0], y=points[:, 1], z=points[:, 2], mode="lines",
                                   line=dict(color=SPHERE_LINE_COLOUR, width=2), opacity=SPHERE_OPACITY,
                                   hoverinfo="skip", showlegend=False))

    return traces


def _axis_names(
    radius: float,
    names: list,
    font_size: int=AXIS_NAME_SIZE,
) -> list:
    """
    Write the names of the three axes of a sphere beyond the positive ends of the axes, in the colour of their
    components. They are annotations of the scene, which can use subscripts and superscripts.

    Parameters
    ----------
    radius : float
        Radius of the sphere.
    names : list of str
        Names of the axes.
    font_size : int, default=AXIS_NAME_SIZE
        Font size of the names.

    Returns
    -------
    list of dict
        Annotations of the scene.
    """

    annotations = []
    for k, (name, colour) in enumerate(zip(names, COMPONENT_COLOURS)):
        x, y, z = 1.2*radius*np.eye(3)[k]
        annotations.append(dict(x=x, y=y, z=z, text=name, showarrow=False, font=dict(color=colour, size=font_size)))

    return annotations


def _vector_traces(
    components: np.ndarray,
    values: np.ndarray,
    index: int,
    trail: float | None,
    radius: float,
    number: int,
    colour: str,
    trail_colour: str,
    names: list,
    vector_name: str,
) -> list:
    """
    Draw one vector at one point, with the trail of its tip.

    Parameters
    ----------
    components : ndarray
        Components of the vector at all points.
    values : ndarray
        One value for each point.
    index : int
        Point that is drawn.
    trail : float or None
        Length of the trail in the units of the values.
    radius : float
        Radius of the sphere.
    number : int
        Number of the vector, which groups its traces in the legend.
    colour : str
        Colour of the vector.
    trail_colour : str
        Colour of the trail.
    names : list of str
        Names of the components.
    vector_name : str
        Name of the vector.
    Returns
    -------
    list
        Plotly traces of the trail, the shaft and the head.
    """
    import plotly.graph_objects as go

    group = f"vector {number}"
    tip = components[index]

    # Thin out long trails, always ending at the current point.
    stride = max(1, int(np.ceil(len(components)/TRAIL_POINTS)))
    indices, opacities = _trail(values, index, trail, stride)
    points = components[indices]

    # Fade the trail from its colour into that of the sphere. A transparent fade is not used, because Plotly would let
    # the transparent parts hide the sphere behind them.
    tail = go.Scatter3d(x=points[:, 0], y=points[:, 1], z=points[:, 2], mode="lines",
                        line=dict(color=opacities, colorscale=[[0, SPHERE_COLOUR], [1, trail_colour]], cmin=0, cmax=1,
                                  width=4),
                        name=vector_name, legendgroup=group, showlegend=False, hoverinfo="skip")

    # Make the cone of the arrow head.
    vertices, triangles = _cone_mesh(tip, HEAD_LENGTH*radius, HEAD_RADIUS*radius)
    head = go.Mesh3d(x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2], i=triangles[:, 0], j=triangles[:, 1],
                     k=triangles[:, 2], color=colour, flatshading=True, hoverinfo="skip", legendgroup=group,
                     showlegend=False)

    # Draw the shaft from the origin to the centre of the base of the head, which is the second vertex of the cone.
    points = np.vstack([np.zeros(3), vertices[1]])
    text = "<br>".join([vector_name] + [f"{name}: {component:.4g}" for name, component in zip(names, tip)])
    shaft = go.Scatter3d(x=points[:, 0], y=points[:, 1], z=points[:, 2], mode="lines",
                         line=dict(color=colour, width=VECTOR_WIDTH), name=vector_name, legendgroup=group,
                         showlegend=False, hoverinfo="text", hovertext=text)

    return [tail, shaft, head]


def _marker_traces(
    value: float,
    components: np.ndarray,
    limit: float,
) -> list:
    """
    Mark the current point on the plot of the components.

    Parameters
    ----------
    value : float
        Value of the current point.
    components : ndarray
        Components of the vector at the current point.
    limit : float
        Largest absolute value of the component axis.

    Returns
    -------
    list
        Plotly traces of the vertical line and of the points on the curves.
    """
    import plotly.graph_objects as go

    line = go.Scatter(x=[value, value], y=[-limit, limit], mode="lines",
                      line=dict(color="#000000", width=1, dash="dot"), hoverinfo="skip", showlegend=False)
    markers = go.Scatter(x=[value]*3, y=components, mode="markers",
                         marker=dict(color=COMPONENT_COLOURS, size=8), hoverinfo="skip", showlegend=False)

    return [line, markers]


def _moving_traces(
    spheres: list,
    values: np.ndarray,
    index: int,
    trail: float | None,
) -> list:
    """
    Draw all parts of the figure that change from one point to another.

    Parameters
    ----------
    spheres : list of dict
        For each sphere the entries ``vectors`` (components with the shape ``(vectors, points, 3)``), ``radius``,
        ``names`` (of the components) and ``vector_names``.
    values : ndarray
        One value for each point.
    index : int
        Point that is drawn.
    trail : float or None
        Length of the trails in the units of the values.

    Returns
    -------
    list
        Three traces on the sphere for each vector, sphere by sphere, followed by two traces on the component plot of
        each vector.
    """
    # Draw the vectors and their trails on the spheres.
    traces = []
    number = 0
    for sphere in spheres:
        for k, (components, vector_name) in enumerate(zip(sphere["vectors"], sphere["vector_names"])):
            colour = VECTOR_COLOURS[k % len(VECTOR_COLOURS)]
            trail_colour = TRAIL_COLOUR if len(sphere["vectors"]) == 1 else colour
            traces += _vector_traces(components, values, index, trail, sphere["radius"], number, colour, trail_colour,
                                     sphere["names"], vector_name)
            number += 1

    # Mark the current point on the component plots.
    for sphere in spheres:
        for components in sphere["vectors"]:
            traces += _marker_traces(values[index], components[index], 1.1*sphere["radius"])

    return traces


def _segment_levels(
    segments: list,
    values: np.ndarray,
    width: float,
) -> tuple[list, float]:
    """
    Find the height of the text of each segment above the component plot. The texts are horizontal and centred on
    their bands. A text that would touch another one at the same height is raised above it.

    Parameters
    ----------
    segments : list of tuple
        Parts of the axis of the values, each as ``(start, end, text)``.
    values : ndarray
        Values of the points, which set the length of the axis.
    width : float
        Width of the component plots in pixels.

    Returns
    -------
    shifts : list of float
        Distance in pixels from the top of the plot to the bottom of the text of each segment.
    space : float
        Height in pixels that all texts take above the plot.
    """

    # Take the extent of each text in pixels along the axis and its height.
    pixels_per_value = width/(values.max() - values.min())
    extents = []
    heights = []
    for start, end, text in segments:
        lines = text.split("<br>")
        text_width = CHARACTER_SEGMENT*max(len(re.sub(r"<[^>]*>", "", line)) for line in lines)
        centre = (start + end)/2*pixels_per_value
        extents.append((centre - text_width/2 - SEGMENT_GAP/2, centre + text_width/2 + SEGMENT_GAP/2))
        heights.append(1.2*FONT_SEGMENT*len(lines))

    # Put each text on the lowest level where it does not touch the texts already there.
    levels = []
    occupied = []
    for left, right in extents:
        level = 0
        while level < len(occupied) and any(left < r and l < right for l, r in occupied[level]):
            level += 1
        if level == len(occupied):
            occupied.append([])
        occupied[level].append((left, right))
        levels.append(level)

    # Each level is as high as its highest text, and the texts stand on the levels below.
    level_heights = [max([h for h, k in zip(heights, levels) if k == level]) for level in range(len(occupied))]
    offsets = np.concatenate([[0.0], np.cumsum(level_heights)])
    return [SEGMENT_SPACE + offsets[level] for level in levels], SEGMENT_SPACE + offsets[-1]


def _segment_texts(
    figure: go.Figure,
    segments: list,
    shifts: list,
    cells: list,
    values: np.ndarray,
) -> None:
    """
    Shade the segments of the axis behind every component plot and write their texts horizontally above the first
    one.

    The shapes and annotations are placed with the names of the axes, because Plotly cannot place them by subplot next
    to three-dimensional scenes.

    Parameters
    ----------
    figure : plotly.graph_objects.Figure
        Figure with the component plots.
    segments : list of tuple
        Parts of the axis of the values, each as ``(start, end, text)``.
    shifts : list of float
        Distance in pixels from the top of the plot to the bottom of the text of each segment, from
        ``_segment_levels``.
    cells : list of tuple
        Row and column of each component plot.
    values : ndarray
        Values of the points, which set the length of the axis.
    """

    for number, (row, col) in enumerate(cells):
        subplot = figure.get_subplot(row, col)
        x_id = subplot.xaxis.plotly_name.replace("axis", "")
        y_id = subplot.yaxis.plotly_name.replace("axis", "")
        for k, ((start, end, text), shift) in enumerate(zip(segments, shifts)):
            if k % 2 == 0:
                figure.add_shape(type="rect", xref=x_id, yref=f"{y_id} domain", x0=start, x1=end, y0=0, y1=1,
                                 fillcolor="#808080", opacity=0.12, line_width=0, layer="below")
            if number == 0:
                figure.add_annotation(x=(start + end)/2, y=1, xref=x_id, yref=f"{y_id} domain", text=text,
                                      font=dict(size=FONT_SEGMENT), showarrow=False, yanchor="bottom", yshift=shift)


def plot_vector(
    components: np.ndarray | list,
    values: np.ndarray | None=None,
    xlabel: str | None=None,
    names: list | None=None,
    vector_names: list | None=None,
    axis: np.ndarray | list | None=None,
    trail: float=0.25,
    duration: float=10.0,
    common_scale: bool=False,
    ylabel: str | None=None,
    labels: list | None=None,
    segments: list | None=None,
    playback: np.ndarray | None=None,
) -> go.Figure:
    """
    Plot the time evolution of one or several vectors in one or several spheres.

    The components of a vector are the values of three operators, for example from ``vector_components`` or recorded
    with ``measure`` during a simulation. Each sphere has its row of the figure. The sphere is on the right, and it
    shows each of its vectors with the trail of its tip. Its radius is the largest length of any vector in it. The three
    components of each vector are plotted against ``values`` to the left of the sphere, with the name of the vector in
    its colour as the title of the vertical axis. The axes of the spheres have general names, the letter a with the
    number of the sphere and of the axis as subscripts (only the number of the axis if there is one sphere). The legends
    of the spheres stand side by side above the plots, evenly spaced, and give the operator of each axis, so that it is
    clear which curves belong to which sphere and axis. The third component is drawn along the vertical axis.

    The play button plays the series once from the current position, and the pause button stops it. The slider moves
    the vectors, the trails and the markers of the components together. The series is not repeated, because a
    recording of the playing, for example as a GIF, is easy to repeat. ``duration`` sets its speed.

    With the Cartesian operators of one spin this is the vector model of NMR. Any evolution can be shown, and any three
    operators can be the axes of a sphere, so that other operators that play a role, such as products of the operators
    of two spins, get a sphere of their own. The three operators show only the part of the state that lies in them, so
    the length of a vector changes when the state moves into or out of other operators, as it also does by relaxation
    and exchange.

    The figure requires Plotly.

    Parameters
    ----------
    components : ndarray or list
        Components of one vector with the shape ``(points, 3)``, of several vectors in one sphere as a list of such
        arrays, or of several spheres as a list with a list of vectors for each sphere. All have the same number of
        points.
    values : ndarray, default=None
        One value for each point, such as its time or pulse angle. By default the points are numbered from 0.
    xlabel : str, default=None
        Name and unit of ``values``. By default "Point" when the values are not given and "Value" otherwise. It is
        written under the plots and in the slider, but not if ``segments`` are given, because their texts name the axis.
    names : list, default=None
        Names of the three components, by default ``r1``, ``r2`` and ``r3``. One list for all spheres or one list for
        each sphere. The names can use the subscripts and superscripts of Plotly. They are given in the legend of the
        sphere after the general name of the axis.
    vector_names : list, default=None
        Names of the vectors, shown in their colour as the titles of their component plots. One list for all
        vectors or one list for each sphere.
    axis : array-like or list, default=None
        Rotation vector in the three components of a single sphere, or a list with one rotation vector or None for each
        sphere. Only its direction is drawn, as a line from the origin.
    trail : float, default=0.25
        Length of the trail of each tip as a fraction of the plotted range of ``values``, which have to increase. One
        is the whole history. The trail fades into the colour of the sphere towards its oldest edge. Trails of long
        simulations are drawn with at most about ``TRAIL_POINTS`` points.
    duration : float, default=10.0
        Time in seconds of playing the series once, which sets the speed. A short duration uses fewer frames, at most
        ``FRAME_RATE`` per second, so the points between them are skipped. The browser adds some time to each frame,
        so playing takes somewhat longer than this.
    common_scale : bool, default=False
        If True, all spheres and component plots have the radius of the longest vector of any sphere, so that the
        lengths can be compared. Otherwise each sphere has its own radius.
    ylabel : str, default=None
        Quantity of the vertical axes of the component plots with its unit, written in front of the name of the
        vector, for example ``"⟨a<sub>k</sub>⟩ / M<sub>0</sub>"`` for expectation values in units of M<sub>0</sub>. The
        three curves are the values of the operators of the axes of the sphere, which are named a<sub>k</sub>. By
        default only the name of the vector is written.
    labels : list of str, default=None
        Text for each point, shown by the slider instead of its value.
    segments : list of tuple, default=None
        Parts of the axis of ``values``, each as ``(start, end, text)``. They are drawn as alternately shaded bands with
        the text above the first component plot, and the numbers of the axis are hidden. This is for an axis that
        follows a pulse sequence diagram, see ``plot_experiment_vectors``. The texts are horizontal and centred on
        their bands. A text that would touch another one is raised above it.
    playback : ndarray, default=None
        Time in seconds on the clock of playing for each point, which must not decrease. The points are shown for as
        long as their distance on the clock, so that parts of the series can be played at different speeds. The
        series then takes ``playback[-1] - playback[0]`` seconds and ``duration`` is not used. By default the points are
        evenly spaced on the clock.

    Returns
    -------
    figure : plotly.graph_objects.Figure
        Figure of the vectors and their components. Show it with ``figure.show()`` or save it with
        ``figure.write_html()``.

    Raises
    ------
    ValueError
        Raised if the spheres differ in the number of points or the names, labels or axes do not fit the spheres.
    """
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    spheres, values, xlabel, names, vector_names, axes = _parse_spheres(
        components, values, xlabel, names, vector_names, axis
    )
    nspheres = len(spheres)
    npoints = len(values)
    nvectors = sum(len(sphere) for sphere in spheres)
    trail = _trail_length(values, trail)
    if labels is not None and len(labels) != npoints:
        raise ValueError("Give one label for each point.")
    if playback is not None and (len(playback) != npoints or np.any(np.diff(playback) < 0)):
        raise ValueError("Give one non-decreasing time on the clock for each point.")

    # Each sphere has the radius of its longest vector, or all have the largest one, and one if all vectors vanish.
    radii = [np.linalg.norm(sphere, axis=2).max() or 1.0 for sphere in spheres]
    if common_scale:
        radii = [max(radii)]*nspheres
    info = [dict(vectors=sphere, radius=radius, names=name, vector_names=vname)
            for sphere, radius, name, vname in zip(spheres, radii, names, vector_names)]

    # The axes of a sphere have the general name a with the numbers of the sphere and of the axis as subscripts. The
    # legend of the sphere gives the operator of each axis. Each sphere has its own legend.
    for number, sphere in enumerate(info):
        sphere["axis_labels"] = [f"a<sub>{number + 1},{k + 1}</sub>" if nspheres > 1 else f"a<sub>{k + 1}</sub>"
                                 for k in range(3)]
        sphere["legend_names"] = [f"{label}: {name}" for label, name in zip(sphere["axis_labels"], sphere["names"])]
        sphere["legend"] = "legend" if number == 0 else f"legend{number + 1}"
        entries = sphere["legend_names"] + (["Rotation axis"] if axes[number] is not None else [])
        sphere["legend_width"] = LEGEND_CHARACTER*max(len(re.sub(r"<[^>]*>", "", text)) for text in entries) \
            + LEGEND_SYMBOL
        sphere["legend_height"] = LEGEND_ENTRY*len(entries) + LEGEND_PADDING

    # Each sphere has a block of rows with the sphere on the right. Its vectors share the rows of the block, one
    # component plot each on the left, or one plot over the whole block for a single vector.
    blocks = [max(2, len(sphere["vectors"])) for sphere in info]
    nrows = sum(blocks)
    specs = [[None, None] for _ in range(nrows)]
    sphere_cells = []
    component_cells = []
    row = 0
    for sphere, block in zip(info, blocks):
        specs[row][1] = {"type": "scene", "rowspan": block}
        sphere_cells.append((row + 1, 2))
        span = block//len(sphere["vectors"])
        for k in range(len(sphere["vectors"])):
            specs[row + k*span][0] = {"type": "xy", "rowspan": span}
            component_cells.append((row + k*span + 1, 1))
        row += block

    plot_width = WIDTH - MARGIN_LEFT - MARGIN_RIGHT
    plot_height = HEIGHT_UNIT*nrows
    figure = make_subplots(rows=nrows, cols=2, specs=specs, column_widths=[1 - SPHERE_SHARE, SPHERE_SHARE],
                           horizontal_spacing=HORIZONTAL_SPACING, vertical_spacing=30/plot_height)

    # The texts of the segments take room above the first component plot, and the legends stand above them.
    text_space = 0.0
    if segments is not None:
        domain = figure.get_subplot(*component_cells[0]).xaxis.domain
        shifts, text_space = _segment_levels(segments, values, (domain[1] - domain[0])*plot_width)
    legend_space = max(sphere["legend_height"] for sphere in info)
    margin_top = MARGIN_TOOLBAR + legend_space + text_space + 15

    # Draw the spheres and the directions of the rotation vectors with the length of the radius.
    for sphere, (row, col) in zip(info, sphere_cells):
        for trace in _sphere_traces(sphere["radius"]):
            figure.add_trace(trace, row=row, col=col)
    for rotation, sphere, (row, col) in zip(axes, info, sphere_cells):
        if rotation is not None:
            points = np.vstack([np.zeros(3), sphere["radius"]*rotation/np.linalg.norm(rotation)])
            figure.add_trace(go.Scatter3d(x=points[:, 0], y=points[:, 1], z=points[:, 2], mode="lines+markers",
                                          line=dict(color=ROTATION_AXIS_COLOUR, width=VECTOR_WIDTH),
                                          marker=dict(color=ROTATION_AXIS_COLOUR, size=[0, 5], symbol="diamond"),
                                          name="Rotation axis", hoverinfo="name", legend=sphere["legend"],
                                          legendrank=3),
                             row=row, col=col)

    # Plot the components of each vector. The first vector of each sphere names the axes in the legend of the sphere.
    number = 0
    for s, sphere in enumerate(info):
        for j, vector in enumerate(sphere["vectors"]):
            for k, (name, colour) in enumerate(zip(sphere["legend_names"], COMPONENT_COLOURS)):
                figure.add_trace(go.Scatter(x=values, y=vector[:, k], mode="lines", line=dict(color=colour), name=name,
                                            legendgroup=f"sphere {s} component {k}", showlegend=j == 0,
                                            legend=sphere["legend"], legendrank=2),
                                 row=component_cells[number][0], col=component_cells[number][1])
            number += 1

    # Add the moving parts, starting from the first point.
    first = _moving_traces(info, values, 0, trail)
    cells = []
    for sphere, cell in zip(info, sphere_cells):
        cells += [cell]*(3*len(sphere["vectors"]))
    cells += [component_cells[number] for number in range(nvectors) for _ in range(2)]
    for trace, (row, col) in zip(first, cells):
        figure.add_trace(trace, row=row, col=col)
    moving = list(range(len(figure.data) - len(first), len(figure.data)))

    # Pick the points of the slider evenly from the whole series. Without a clock, playing uses the same points, with as
    # many as the duration needs.
    nframes = min(npoints, SLIDER_STEPS)
    if playback is None:
        nframes = min(nframes, max(2, round(duration*FRAME_RATE)))
    steps = np.unique(np.linspace(0, npoints - 1, nframes).round().astype(int))

    # Make one frame for each position of the slider.
    figure.frames = [
        go.Frame(name=str(i), data=_moving_traces(info, values, i, trail), traces=moving)
        for i in steps
    ]

    # The slider and pausing jump to a frame without a transition.
    jump = dict(mode="immediate", frame=dict(duration=0, redraw=True), transition=dict(duration=0))
    slider = dict(
        steps=[dict(method="animate", label=f"{values[i]:.4g}" if labels is None else labels[i], args=[[str(i)], jump])
               for i in steps],
        currentvalue=dict(prefix=f"{xlabel}: " if labels is None else "", font=dict(color="#2a3f5f", size=FONT_SIZE)),
        x=0.12,
        len=0.88,
        pad=dict(t=70),
    )

    # Long labels of the points would overlap along the slider, so only the current one is shown, above it.
    if labels is not None:
        slider["font"] = dict(color="rgba(0, 0, 0, 0)")

    # Playing starts from the current frame and runs to the end once. With a clock, each tick of the frame rate shows
    # the point that is nearest on the clock.
    if playback is None:
        series = [str(i) for i in steps]
        frame_duration = round(1000*duration/len(steps))
    else:
        total = playback[-1] - playback[0]
        ticks = playback[0] + np.linspace(0, total, max(2, round(total*FRAME_RATE) + 1))
        clock = playback[steps]
        after = np.clip(np.searchsorted(clock, ticks), 1, len(steps) - 1)
        nearest = np.where(np.abs(clock[after] - ticks) < np.abs(ticks - clock[after - 1]), after, after - 1)
        series = [str(steps[i]) for i in nearest]
        frame_duration = round(1000/FRAME_RATE)
    play = dict(mode="immediate", fromcurrent=True, transition=dict(duration=0),
                frame=dict(duration=frame_duration, redraw=True))

    # The play and the pause button are two buttons with the usual symbols.
    buttons = dict(
        type="buttons",
        direction="right",
        showactive=False,
        buttons=[dict(label="▶", method="animate", args=[series, play]),
                 dict(label="⏸", method="animate", args=[[None], jump])],
        x=0,
        y=0,
        xanchor="left",
        yanchor="top",
        pad=dict(t=70),
    )

    # Equal axis scales and an orthographic view keep the angles true, with the third component vertical. Each sphere
    # has its own scene.
    scenes = {}
    for k, sphere in enumerate(info):
        hidden_axis = dict(visible=False, range=[-1.25*sphere["radius"], 1.25*sphere["radius"]])
        scenes["scene" if k == 0 else f"scene{k + 1}"] = dict(
            aspectmode="manual",
            aspectratio=dict(x=1.7, y=1.7, z=1.7),
            xaxis=hidden_axis,
            yaxis=hidden_axis,
            zaxis=hidden_axis,
            camera=dict(eye=dict(x=1.35, y=0.95, z=0.65), projection=dict(type="orthographic")),
            annotations=_axis_names(sphere["radius"], sphere["axis_labels"], AXIS_NAME_SIZE),
        )
    figure.update_layout(
        **scenes,
        template="plotly_white",
        sliders=[slider],
        updatemenus=[buttons],
        showlegend=True,
        font=dict(size=FONT_SIZE),
        margin=dict(l=MARGIN_LEFT, r=MARGIN_RIGHT, t=margin_top, b=MARGIN_BOTTOM),
        width=WIDTH,
        height=plot_height + margin_top + MARGIN_BOTTOM,
    )

    # Put the legends side by side above the plots, each as wide as its longest text, with equal space between them and
    # at the edges.
    gap = max(LEGEND_GAP, (plot_width - sum(sphere["legend_width"] for sphere in info))/(nspheres + 1))
    left = gap
    for sphere in info:
        figure.update_layout({sphere["legend"]: dict(x=left/plot_width, xanchor="left",
                                                     y=1 + (text_space + 10)/plot_height, yanchor="bottom",
                                                     itemsizing="constant", font=dict(size=LEGEND_SIZE))})
        left += sphere["legend_width"] + gap

    # Set the range of each component plot to that of its sphere and name its vector in the colour of the vector.
    number = 0
    for sphere, block in zip(info, blocks):
        for j, vector_name in enumerate(sphere["vector_names"]):
            row, col = component_cells[number]

            # Write the quantity before the name of the vector, in a size that fits into the height of the plot.
            text = vector_name if ylabel is None else f"{ylabel} ({vector_name})"
            characters = len(re.sub(r"<[^>]*>|[₀-₉]", "", text))
            available = HEIGHT_UNIT*(block//len(sphere["vectors"])) - 30
            size = max(8, min(TITLE_SIZE, available/(0.6*max(characters, 1))))
            figure.update_yaxes(range=[-1.1*sphere["radius"], 1.1*sphere["radius"]],
                                title=dict(text=text, font=dict(color=VECTOR_COLOURS[j % len(VECTOR_COLOURS)],
                                                                size=size), standoff=2),
                                row=row, col=col)
            number += 1

    # The component plots share one horizontal axis, with the title under the last one unless the segments name it.
    row, col = component_cells[-1]
    if segments is None:
        figure.update_xaxes(title=xlabel, row=row, col=col)
    reference = figure.get_subplot(*component_cells[0]).xaxis.plotly_name.replace("axis", "")
    for row, col in component_cells[1:]:
        figure.update_xaxes(matches=reference, row=row, col=col)
    if segments is None:
        for row, col in component_cells[:-1]:
            figure.update_xaxes(showticklabels=False, row=row, col=col)

    # Shade the segments of the axis and write their texts above the first component plot.
    if segments is not None:
        for row, col in component_cells:
            figure.update_xaxes(showticklabels=False, row=row, col=col)
        figure.update_xaxes(range=[values.min(), values.max()], row=component_cells[0][0], col=component_cells[0][1])
        _segment_texts(figure, segments, shifts, component_cells, values)

    return figure
