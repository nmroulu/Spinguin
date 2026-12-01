"""
Interactive plot of one or several vectors in the space of three operators.

Each vector is drawn inside a sphere with the fading trail of its tip, next to
its three components. A slider and a play and pause button move the vectors, the
trails and the markers of the components together.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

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
    _parse_vectors,
    _trail,
)

if TYPE_CHECKING:
    import plotly.graph_objects as go

# Width of the lines of the vectors and of the rotation axis in pixels.
VECTOR_WIDTH = 7

# Font size of the axis names of the sphere.
AXIS_NAME_SIZE = 22

# Largest number of positions of the slider, which keeps long simulations responsive.
SLIDER_STEPS = 200

# Largest number of frames per second of playing. Browsers cannot redraw the figure much faster than this.
FRAME_RATE = 12

# Number of times that the series is played before playing stops, which in practice repeats it until paused.
REPEATS = 100

# Colour and opacity of the lines of the sphere, which look like SPHERE_COLOUR on a white background. They are half
# transparent, because Plotly then draws the trails over them.
SPHERE_LINE_COLOUR = "#a0a0a0"
SPHERE_OPACITY = 0.5

# Largest number of points of a trail, which limits the size of the figure.
TRAIL_POINTS = 1000


def _sphere_traces(
    radius: float,
    names: list,
) -> list:
    """
    Draw a sphere as three great circles, with the three axes and their names.

    Parameters
    ----------
    radius : float
        Radius of the sphere.
    names : list of str
        Names of the axes.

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

    # Draw each axis, with the name in the colour of its component beyond the positive end.
    for k, (name, colour) in enumerate(zip(names, COMPONENT_COLOURS)):
        points = radius*np.outer([-1, 1, 1.2], np.eye(3)[k])
        traces.append(go.Scatter3d(x=points[:2, 0], y=points[:2, 1], z=points[:2, 2], mode="lines",
                                   line=dict(color=SPHERE_LINE_COLOUR, width=2), opacity=SPHERE_OPACITY,
                                   hoverinfo="skip", showlegend=False))
        traces.append(go.Scatter3d(x=points[2:, 0], y=points[2:, 1], z=points[2:, 2], mode="text", text=[name],
                                   textfont=dict(color=colour, size=AXIS_NAME_SIZE), hoverinfo="skip",
                                   showlegend=False))

    return traces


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
                         hoverinfo="text", hovertext=text)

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
    vectors: np.ndarray,
    values: np.ndarray,
    index: int,
    trail: float | None,
    radius: float,
    names: list,
    vector_names: list,
) -> list:
    """
    Draw all parts of the figure that change from one point to another.

    Parameters
    ----------
    vectors : ndarray
        Components with the shape ``(vectors, points, 3)``.
    values : ndarray
        One value for each point.
    index : int
        Point that is drawn.
    trail : float or None
        Length of the trails in the units of the values.
    radius : float
        Radius of the sphere.
    names : list of str
        Names of the components.
    vector_names : list of str
        Names of the vectors.

    Returns
    -------
    list
        Three traces on the sphere for each vector, followed by two traces on the component plot of each vector.
    """
    # Draw the vectors and their trails on the sphere.
    traces = []
    for number, (components, vector_name) in enumerate(zip(vectors, vector_names)):
        colour = VECTOR_COLOURS[number % len(VECTOR_COLOURS)]
        trail_colour = TRAIL_COLOUR if len(vectors) == 1 else colour
        traces += _vector_traces(components, values, index, trail, radius, number, colour, trail_colour, names,
                                 vector_name)

    # Mark the current point on the component plots.
    for components in vectors:
        traces += _marker_traces(values[index], components[index], 1.1*radius)

    return traces


def plot_vector(
    components: np.ndarray | list,
    values: np.ndarray | None=None,
    xlabel: str | None=None,
    names: list | None=None,
    vector_names: list | None=None,
    axis: np.ndarray | None=None,
    trail: float | None=None,
    duration: float=10.0,
) -> go.Figure:
    """
    Plot the time evolution of one or several vectors in the space of three operators.

    The components of a vector are the traces of three operators, for example from ``vector_components`` or recorded
    with ``measure`` during a simulation. The figure shows each vector inside a sphere, whose radius is the largest
    length of any vector, with the trail of its tip, and the three components of each vector against ``values``. The
    play and pause button and the slider move the vectors, the trails and the markers of the components together.
    Playing repeats the series until it is paused, at most ``REPEATS`` times, and ``duration`` sets its speed. If the
    slider is moved during playing, which stops it, the button has to be pressed twice to continue. The third component
    is drawn along the vertical axis.

    With the Cartesian operators of one spin this is the vector model of NMR. Any evolution can be shown. The three
    operators show only the part of the state that lies in them, so the length of a vector changes when the state moves
    into or out of other operators, as it also does by relaxation and exchange.

    The figure requires Plotly.

    Parameters
    ----------
    components : ndarray or list of ndarray
        Components of one vector with the shape ``(points, 3)``, or of several vectors as a list of such arrays with
        the same number of points.
    values : ndarray, default=None
        One value for each point, such as its time or pulse angle. By default the points are numbered from 0.
    xlabel : str, default=None
        Name and unit of ``values``. By default "Point" when the values are not given and "Value" otherwise.
    names : list of str, default=None
        Names of the three components, by default ``r1``, ``r2`` and ``r3``.
    vector_names : list of str, default=None
        Names of the vectors, shown in the legend and above their component plots.
    axis : ndarray, default=None
        Rotation vector in the three components. Only its direction is drawn, as a line from the origin.
    trail : float, default=None
        Length of the trail of each tip in the units of ``values``, which then have to increase. By default the trail
        starts from the first point. The trail fades into the colour of the sphere towards its oldest edge. Trails of
        long simulations are drawn
        with at most about ``TRAIL_POINTS`` points.
    duration : float, default=10.0
        Time in seconds of playing the series once, which sets the speed. A short duration uses fewer frames, at most
        ``FRAME_RATE`` per second, so the points between them are skipped. The browser adds some time to each frame,
        so playing takes somewhat longer than this.

    Returns
    -------
    figure : plotly.graph_objects.Figure
        Figure of the vectors and their components. Show it with ``figure.show()`` or save it with
        ``figure.write_html()``.
    """
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    vectors, values, xlabel, names, vector_names = _parse_vectors(components, values, xlabel, names, vector_names)
    nvectors, npoints, _ = vectors.shape

    # The sphere has the radius of the longest vector, and one if all vectors vanish at every point.
    radius = np.linalg.norm(vectors, axis=2).max() or 1.0

    # Place the sphere on the left and one component plot for each vector on the right.
    specs = [[{"type": "scene", "rowspan": nvectors}, {"type": "xy"}]] + [[None, {"type": "xy"}]]*(nvectors - 1)
    titles = ["", *vector_names] if nvectors > 1 else None
    figure = make_subplots(rows=nvectors, cols=2, specs=specs, subplot_titles=titles, shared_xaxes=True,
                           horizontal_spacing=0.08, vertical_spacing=0.1)

    # Give each title the colour of its vector.
    for number, annotation in enumerate(figure.layout.annotations):
        annotation.font.color = VECTOR_COLOURS[number % len(VECTOR_COLOURS)]

    # Draw the sphere.
    for trace in _sphere_traces(radius, names):
        figure.add_trace(trace, row=1, col=1)

    # Draw the direction of the rotation vector with the length of the radius.
    if axis is not None:
        points = np.vstack([np.zeros(3), radius*np.asarray(axis)/np.linalg.norm(axis)])
        figure.add_trace(go.Scatter3d(x=points[:, 0], y=points[:, 1], z=points[:, 2], mode="lines+markers",
                                      line=dict(color=ROTATION_AXIS_COLOUR, width=VECTOR_WIDTH),
                                      marker=dict(color=ROTATION_AXIS_COLOUR, size=[0, 5], symbol="diamond"),
                                      name="Rotation axis", hoverinfo="name"),
                         row=1, col=1)

    # Plot the components of each vector, with one legend entry for each component.
    for number, vector in enumerate(vectors):
        for k, (name, colour) in enumerate(zip(names, COMPONENT_COLOURS)):
            figure.add_trace(go.Scatter(x=values, y=vector[:, k], mode="lines", line=dict(color=colour), name=name,
                                        legendgroup=f"component {k}", showlegend=number == 0),
                             row=number + 1, col=2)

    # Add the moving parts, starting from the first point.
    first = _moving_traces(vectors, values, 0, trail, radius, names, vector_names)
    cells = [(1, 1)]*(3*nvectors) + [(number + 1, 2) for number in range(nvectors) for _ in range(2)]
    for trace, (row, col) in zip(first, cells):
        figure.add_trace(trace, row=row, col=col)
    moving = list(range(len(figure.data) - len(first), len(figure.data)))

    # Pick the points of the slider and of playing evenly from the whole series.
    nframes = min(npoints, SLIDER_STEPS, max(2, round(duration*FRAME_RATE)))
    steps = np.unique(np.linspace(0, npoints - 1, nframes).round().astype(int))

    # Make one frame for each position of the slider.
    figure.frames = [
        go.Frame(name=str(i), data=_moving_traces(vectors, values, i, trail, radius, names, vector_names),
                 traces=moving)
        for i in steps
    ]

    # The slider and pausing jump to a frame without a transition.
    jump = dict(mode="immediate", frame=dict(duration=0, redraw=True), transition=dict(duration=0))
    slider = dict(
        steps=[dict(method="animate", label=f"{values[i]:.4g}", args=[[str(i)], jump]) for i in steps],
        currentvalue=dict(prefix=f"{xlabel}: "),
        x=0.13,
        len=0.87,
        pad=dict(t=50),
    )

    # Playing starts from the current frame and repeats the series.
    series = [str(i) for i in steps]*REPEATS
    play = dict(mode="immediate", fromcurrent=True, transition=dict(duration=0),
                frame=dict(duration=round(1000*duration/len(steps)), redraw=True))

    # One button plays and pauses, as its two sets of arguments are used in turns. It starts released, so that the
    # first click plays.
    button = dict(
        type="buttons",
        showactive=False,
        active=-1,
        buttons=[dict(label="Play / Pause", method="animate", args=[series, play], args2=[[None], jump])],
        x=0,
        y=0,
        xanchor="left",
        yanchor="top",
        pad=dict(t=75),
    )

    # Equal axis scales and an orthographic view keep the angles true, with the third component vertical.
    hidden_axis = dict(visible=False, range=[-1.25*radius, 1.25*radius])
    figure.update_layout(
        scene=dict(
            aspectmode="manual",
            aspectratio=dict(x=1.7, y=1.7, z=1.7),
            xaxis=hidden_axis,
            yaxis=hidden_axis,
            zaxis=hidden_axis,
            camera=dict(eye=dict(x=1.35, y=0.95, z=0.65), projection=dict(type="orthographic")),
        ),
        template="plotly_white",
        sliders=[slider],
        updatemenus=[button],
        legend=dict(orientation="h", yanchor="bottom", y=1.05),
        margin=dict(l=60, r=60, t=100, b=60),
        height=650,
    )
    figure.update_yaxes(title="Component", range=[-1.1*radius, 1.1*radius])
    figure.update_xaxes(title=xlabel, row=nvectors, col=2)

    return figure
