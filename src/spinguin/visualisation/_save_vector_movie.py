"""
Movie of one or several vectors in the space of three operators.

The movie has the layout of the interactive vector figure: the vectors with the
fading trails of their tips inside a sphere, next to their components. It is drawn with
Matplotlib and saved as a video file.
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
    from matplotlib.axes import Axes

# Size of the movie frames in inches.
FIGURE_SIZE = (12, 6.4)

# Viewing angles of the sphere in degrees, the same view as in the interactive figure.
ELEVATION = 21.5
AZIMUTH = 35

# Line width of the vectors and of the rotation axis, and font size of the axis names of the sphere, in points.
VECTOR_WIDTH = 3.5
AXIS_NAME_SIZE = 16


def _draw_sphere(
    ax: Axes,
    radius: float,
    names: list,
):
    """
    Draw a sphere as three great circles, with the three axes and their names.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Three-dimensional axes.
    radius : float
        Radius of the sphere.
    names : list of str
        Names of the axes.
    """
    # Points of a circle with the radius of the sphere.
    angles = np.linspace(0, 2*np.pi, CIRCLE_POINTS)
    circle = radius*np.column_stack([np.cos(angles), np.sin(angles), np.zeros(CIRCLE_POINTS)])

    # Draw the great circle in each of the three coordinate planes by permuting the coordinates.
    for shift in range(3):
        ax.plot(*np.roll(circle, shift, axis=1).T, color=SPHERE_COLOUR, linewidth=1, zorder=1)

    # Draw each axis, with the name in the colour of its component beyond the positive end.
    for k, (name, colour) in enumerate(zip(names, COMPONENT_COLOURS)):
        ax.plot(*(radius*np.outer([-1, 1], np.eye(3)[k])).T, color=SPHERE_COLOUR, linewidth=1, zorder=1)
        ax.text(*(1.2*radius*np.eye(3)[k]), name, color=colour, fontsize=AXIS_NAME_SIZE, ha="center", va="center",
                zorder=6)

    # Show only the sphere, with equal axis scales, an orthographic projection and a fixed view.
    ax.set_xlim(-radius, radius)
    ax.set_ylim(-radius, radius)
    ax.set_zlim(-radius, radius)
    ax.set_box_aspect((1, 1, 1), zoom=1.25)
    ax.set_proj_type("ortho")
    ax.view_init(elev=ELEVATION, azim=AZIMUTH)
    ax.set_axis_off()


def save_vector_movie(
    components: np.ndarray | list,
    filename: str,
    values: np.ndarray | None=None,
    xlabel: str | None=None,
    names: list | None=None,
    vector_names: list | None=None,
    axis: np.ndarray | None=None,
    trail: float | None=None,
    duration: float=10.0,
    fps: int=30,
    dpi: int=150,
):
    """
    Save the time evolution of one or several vectors in the space of three operators as a movie.

    The movie has the layout of ``plot_vector``. Its frames are picked evenly from the points, without interpolation,
    so the points should be equally spaced and dense enough for the fastest oscillation. Points are repeated if there
    are fewer of them than frames. The vectors are always drawn on top of the sphere and of the trails.

    A GIF repeats endlessly. For other formats, repeating is a setting of the program that plays the movie.

    The movie requires Matplotlib. Other formats than GIF also require FFmpeg. A GIF is held in memory while it is
    written, so use a smaller ``dpi`` or fewer frames for it.

    Parameters
    ----------
    components : ndarray or list of ndarray
        Components of one vector with the shape ``(points, 3)``, or of several vectors as a list of such arrays with
        the same number of points.
    filename : str
        Name of the movie file. The extension gives the format, for example ``.mp4`` or ``.gif``.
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
        starts from the first point. The trail fades towards its oldest edge.
    duration : float, default=10.0
        Duration of the movie in seconds, which sets the speed at which it plays.
    fps : int, default=30
        Frames per second.
    dpi : int, default=150
        Resolution in dots per inch of a figure that is 12 by 6.4 inches.
    """
    from matplotlib import animation
    from matplotlib.colors import to_rgba
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

    vectors, values, xlabel, names, vector_names = _parse_vectors(components, values, xlabel, names, vector_names)
    nvectors, npoints, _ = vectors.shape

    # The sphere has the radius of the longest vector, and one if all vectors vanish at every point.
    radius = np.linalg.norm(vectors, axis=2).max() or 1.0

    # Place the sphere on the left and one component plot for each vector on the right, without a pyplot window.
    figure = Figure(figsize=FIGURE_SIZE)
    grid = figure.add_gridspec(nvectors, 2, left=0.02, right=0.96, top=0.86, bottom=0.11, wspace=0.12, hspace=0.35)
    sphere = figure.add_subplot(grid[:, 0], projection="3d", computed_zorder=False)
    _draw_sphere(sphere, radius, names)

    # Draw the direction of the rotation vector with the length of the radius.
    if axis is not None:
        points = np.vstack([np.zeros(3), radius*np.asarray(axis)/np.linalg.norm(axis)])
        sphere.plot(*points.T, color=ROTATION_AXIS_COLOUR, linewidth=VECTOR_WIDTH, marker="D", markevery=[1],
                    zorder=2)

    # Make the empty trail, shaft and head of each vector, which are filled frame by frame.
    colours = [VECTOR_COLOURS[number % len(VECTOR_COLOURS)] for number in range(nvectors)]
    arrows = []
    for colour in colours:
        # The trail is a collection of segments, so that each of them can have its own opacity.
        tail = Line3DCollection([np.zeros((2, 3))], colors=[(0, 0, 0, 0)], linewidth=2, zorder=3)
        sphere.add_collection3d(tail)
        shaft, = sphere.plot([], [], [], color=colour, linewidth=VECTOR_WIDTH, zorder=4)
        head = Poly3DCollection([], facecolor=colour, edgecolor=colour, zorder=5)
        sphere.add_collection3d(head)
        arrows.append((tail, shaft, head))

    # Plot the components of each vector, with the markers of the current point.
    markers = []
    for number, vector in enumerate(vectors):
        ax = figure.add_subplot(grid[number, 1])
        for k, (name, colour) in enumerate(zip(names, COMPONENT_COLOURS)):
            ax.plot(values, vector[:, k], color=colour, label=name)
        line = ax.axvline(values[0], color="black", linestyle=":", linewidth=1)
        points = [ax.plot([], [], "o", color=colour)[0] for colour in COMPONENT_COLOURS]
        markers.append((line, points))
        ax.set_ylim(-1.1*radius, 1.1*radius)
        ax.set_ylabel("Component")
        ax.grid(color=SPHERE_COLOUR, linewidth=0.5)
        if nvectors > 1:
            ax.set_title(vector_names[number], color=colours[number])
        if number == nvectors - 1:
            ax.set_xlabel(xlabel)

    # One legend for the components, the vectors and the rotation axis.
    handles = [Line2D([], [], color=colour, label=name) for name, colour in zip(names, COMPONENT_COLOURS)]
    handles += [Line2D([], [], color=colour, linewidth=VECTOR_WIDTH, label=name)
                for name, colour in zip(vector_names, colours)]
    if axis is not None:
        handles.append(Line2D([], [], color=ROTATION_AXIS_COLOUR, linewidth=VECTOR_WIDTH, label="Rotation axis"))
    figure.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.96, 0.98), ncols=len(handles), frameon=False)

    # Text of the current value.
    label = figure.text(0.03, 0.94, "", fontsize=12)

    # Pick the points of the frames evenly from the whole series.
    frames = np.linspace(0, npoints - 1, max(1, round(duration*fps))).round().astype(int)

    # Pillow writes GIF files, and FFmpeg the other formats.
    writer_class = animation.PillowWriter if filename.lower().endswith(".gif") else animation.FFMpegWriter
    writer = writer_class(fps=fps)

    # Update the moving parts and store one frame after another.
    with writer.saving(figure, filename, dpi):
        for index in frames:
            indices, opacities = _trail(values, index, trail)
            for vector, colour, (tail, shaft, head) in zip(vectors, colours, arrows):
                vertices, triangles = _cone_mesh(vector[index], HEAD_LENGTH*radius, HEAD_RADIUS*radius)

                # Join neighbouring points of the trail, each segment with the mean opacity of its ends. A trail of
                # one point is a segment of zero length.
                points = vector[indices] if len(indices) > 1 else vector[[index, index]]
                alphas = (opacities[:-1] + opacities[1:])/2 if len(indices) > 1 else opacities
                red, green, blue, _ = to_rgba(TRAIL_COLOUR if nvectors == 1 else colour)
                tail.set_segments(np.stack([points[:-1], points[1:]], axis=1))
                tail.set_color([(red, green, blue, alpha) for alpha in alphas])
                shaft.set_data_3d(*np.vstack([np.zeros(3), vertices[1]]).T)
                head.set_verts(vertices[triangles])
            for vector, (line, points) in zip(vectors, markers):
                line.set_xdata([values[index]]*2)
                for point, component in zip(points, vector[index]):
                    point.set_data([values[index]], [component])
            label.set_text(f"{xlabel}: {values[index]:.4g}")
            writer.grab_frame()
