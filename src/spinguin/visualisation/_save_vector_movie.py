"""
Movie of one or several vectors in the space of three operators.

The movie looks like the interactive figure of ``plot_vector``: the components of the vectors on the left, and the
vectors with the fading trails of their tips inside a sphere on the right. It is drawn with Matplotlib, laid out in the
pixels of the interactive figure, and saved as a video file.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import re

import numpy as np

from spinguin.visualisation._plot_vector import (
    AXIS_NAME_SIZE,
    FONT_SIZE,
    HEIGHT_UNIT,
    HORIZONTAL_SPACING,
    LEGEND_CHARACTER,
    LEGEND_SIZE,
    LEGEND_SYMBOL,
    MARGIN_RIGHT,
    SPHERE_LINE_COLOUR,
    SPHERE_OPACITY,
    SPHERE_SHARE,
    TITLE_SIZE,
    TRAIL_POINTS,
    WIDTH,
)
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
    _trail_length,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes

# Size of a pixel of the interactive figure in points. At 100 dots per inch the movie has the size of that figure.
PIXEL = 0.72

# Colours of the texts and of the grid lines, those of the Plotly template of the interactive figure.
TEXT_COLOUR = "#2a3f5f"
GRID_COLOUR = "#ebf0f8"

# Font of the interactive figure, and the one used instead if the first is not installed or lacks a character.
FONT = "Open Sans"
FALLBACK_FONT = "DejaVu Sans"

# Unicode subscript digits, which are written as subscripts because the font of the interactive figure lacks them.
SUBSCRIPT_DIGITS = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")

# Space in pixels left of the component plots, for their titles and numbers, and below them, for the horizontal axis and
# the current value.
MOVIE_MARGIN_LEFT = 59
MOVIE_MARGIN_BOTTOM = 100

# Space between two component plots in pixels.
PANEL_SPACING = 30

# Distance in pixels from the top to the first entry of the legend, between its entries and from the last one to the
# plots.
LEGEND_TOP = 24
LEGEND_ROW = 30
LEGEND_BOTTOM = 25

# Radius of the sphere relative to the smaller side of its part of the figure.
SPHERE_RADIUS = 0.325

# Viewing angles of the sphere in degrees, those of the camera of the interactive figure.
ELEVATION = 21.5
AZIMUTH = 35

# Widths in pixels of the lines of the vectors, the trails and the sphere. Plotly draws lines in three dimensions at
# about half of their nominal width.
MOVIE_VECTOR_WIDTH = 3.5
MOVIE_TRAIL_WIDTH = 2
MOVIE_SPHERE_WIDTH = 1


def _to_mathtext(
    text: str,
) -> str:
    """
    Write the subscripts, superscripts and line breaks of Plotly, and Unicode subscript digits, in the notation of
    Matplotlib.

    Parameters
    ----------
    text : str
        Text with the tags ``<sub>``, ``<sup>`` and ``<br>`` or with Unicode subscript digits.

    Returns
    -------
    str
        Text with the subscripts and superscripts as mathtext in the regular font.
    """
    text = re.sub("[₀-₉]+", lambda match: f"<sub>{match[0].translate(SUBSCRIPT_DIGITS)}</sub>", text)

    return re.sub(
        r"<(su[bp])>(.*?)</\1>",
        lambda match: f"$\\mathregular{{{'_' if match[1] == 'sub' else '^'}{{{match[2]}}}}}$",
        text.replace("<br>", "\n"),
    )


def _draw_sphere(
    ax: Axes,
    radius: float,
    names: list,
    projection: np.ndarray,
):
    """
    Draw a sphere as three great circles, with the three axes and their names.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Square two-dimensional axes.
    radius : float
        Radius of the sphere.
    names : list of str
        Names of the axes.
    projection : ndarray
        Matrix with the shape ``(2, 3)`` that projects points onto the plane of the view.
    """
    # Points of a circle with the radius of the sphere.
    angles = np.linspace(0, 2*np.pi, CIRCLE_POINTS)
    circle = radius*np.column_stack([np.cos(angles), np.sin(angles), np.zeros(CIRCLE_POINTS)])

    # The great circle in each of the three coordinate planes, by permuting the coordinates, and the three axes.
    lines = [np.roll(circle, shift, axis=1) for shift in range(3)]
    lines += [radius*np.outer([-1, 1], np.eye(3)[k]) for k in range(3)]
    for points in lines:
        ax.plot(*(projection @ points.T), color=SPHERE_LINE_COLOUR, alpha=SPHERE_OPACITY,
                linewidth=MOVIE_SPHERE_WIDTH*PIXEL, zorder=1)

    # Write each name in the colour of its component beyond the positive end of its axis.
    for k, (name, colour) in enumerate(zip(names, COMPONENT_COLOURS)):
        ax.text(*(projection @ (1.2*radius*np.eye(3)[k])), _to_mathtext(name), color=colour,
                fontsize=AXIS_NAME_SIZE*PIXEL, ha="center", va="center", zorder=6)

    # Show only the sphere, with the size that it has in the interactive figure.
    ax.set_xlim(-radius/(2*SPHERE_RADIUS), radius/(2*SPHERE_RADIUS))
    ax.set_ylim(-radius/(2*SPHERE_RADIUS), radius/(2*SPHERE_RADIUS))
    ax.set_axis_off()


def save_vector_movie(
    components: np.ndarray | list,
    filename: str,
    values: np.ndarray | None=None,
    xlabel: str | None=None,
    names: list | None=None,
    vector_names: list | None=None,
    axis: np.ndarray | None=None,
    trail: float=0.25,
    duration: float=10.0,
    ylabel: str | None=None,
    fps: int=30,
    dpi: int=150,
):
    """
    Save the time evolution of one or several vectors in the space of three operators as a movie.

    The movie looks like the figure of ``plot_vector`` with one sphere: the components of each vector are plotted on
    the left, the sphere is on the right, and the legend gives the operator of each of the axes a1, a2 and a3. The
    current value is written under the plots, in place of the slider and the buttons of the interactive figure.

    The frames are picked evenly from the points, without interpolation, so the points should be equally spaced and
    dense enough for the fastest oscillation. Points are repeated if there are fewer of them than frames. The vectors
    are always drawn on top of the sphere and of the trails.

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
        Names of the three components, by default ``r1``, ``r2`` and ``r3``. The names can use the subscripts and
        superscripts of Plotly, as in ``plot_vector``.
    vector_names : list of str, default=None
        Names of the vectors, shown in their colour as the titles of their component plots.
    axis : ndarray, default=None
        Rotation vector in the three components. Only its direction is drawn, as a line from the origin.
    trail : float, default=0.25
        Length of the trail of each tip as a fraction of the range of ``values``, which have to increase. One is the
        whole history. The trail fades into the colour of the sphere towards its oldest edge.
    duration : float, default=10.0
        Duration of the movie in seconds, which sets the speed at which it plays.
    ylabel : str, default=None
        Quantity of the vertical axes of the component plots with its unit, written in front of the name of the vector,
        as in ``plot_vector``.
    fps : int, default=30
        Frames per second.
    dpi : int, default=150
        Resolution in dots per inch. The movie is 11 inches wide, so 100 gives the size in pixels of the figure of
        ``plot_vector``. The height depends on the number of vectors.
    """
    from matplotlib import animation, font_manager, rc_context
    from matplotlib.collections import LineCollection, PolyCollection
    from matplotlib.colors import to_rgb
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, MaxNLocator
    from matplotlib.transforms import Affine2D

    vectors, values, xlabel, names, vector_names = _parse_vectors(components, values, xlabel, names, vector_names)
    nvectors, npoints, _ = vectors.shape
    trail = _trail_length(values, trail)
    colours = [VECTOR_COLOURS[number % len(VECTOR_COLOURS)] for number in range(nvectors)]

    # The sphere has the radius of the longest vector, and one if all vectors vanish at every point.
    radius = np.linalg.norm(vectors, axis=2).max() or 1.0

    # Orthographic projection onto the horizontal and vertical directions of the view.
    azimuth, elevation = np.radians([AZIMUTH, ELEVATION])
    projection = np.array([
        [-np.sin(azimuth), np.cos(azimuth), 0],
        [-np.sin(elevation)*np.cos(azimuth), -np.sin(elevation)*np.sin(azimuth), np.cos(elevation)],
    ])

    # The axes have general names, and the legend gives the operator of each of them, as in the interactive figure.
    axis_labels = [f"a<sub>{k + 1}</sub>" for k in range(3)]
    entries = [(f"{label}: {name}", colour, None)
               for label, name, colour in zip(axis_labels, names, COMPONENT_COLOURS)]
    if axis is not None:
        entries.append(("Rotation axis", ROTATION_AXIS_COLOUR, "D"))

    # Sizes of the parts of the figure in pixels. The legend is above the plots.
    top = LEGEND_TOP + LEGEND_ROW*(len(entries) - 1) + LEGEND_BOTTOM
    plot_height = HEIGHT_UNIT*max(2, nvectors)
    height = top + plot_height + MOVIE_MARGIN_BOTTOM
    plot_width = WIDTH - MOVIE_MARGIN_LEFT - MARGIN_RIGHT
    panel_width = (1 - HORIZONTAL_SPACING)*(1 - SPHERE_SHARE)*plot_width
    panel_height = (plot_height - PANEL_SPACING*(nvectors - 1))/nvectors
    sphere_width = (1 - HORIZONTAL_SPACING)*SPHERE_SHARE*plot_width
    sphere_side = min(plot_height, sphere_width)
    sphere_centre = (MOVIE_MARGIN_LEFT + plot_width - sphere_width/2, top + plot_height/2)

    # Matplotlib draws a text with subscripts in one font only, so that font has to have every character of the names.
    characters = re.sub(r"<[^>]*>|[₀-₉]", "", "".join([xlabel, *names, *vector_names, ylabel or ""]))
    font = FALLBACK_FONT
    if any(entry.name == FONT for entry in font_manager.fontManager.ttflist):
        charmap = font_manager.get_font(font_manager.findfont(FONT)).get_charmap()
        if all(ord(character) in charmap for character in characters):
            font = FONT

    # The setting of the font holds until the movie is written, because the numbers of the axes are only made when a
    # frame is drawn.
    with rc_context({"font.family": font}):

        # Make the figure without a pyplot window, and a transform from pixels counted from its top left corner.
        figure = Figure(figsize=(WIDTH/100, height/100))
        pixels = Affine2D().scale(1/WIDTH, -1/height).translate(0, 1) + figure.transFigure

        # Place the sphere on the right.
        sphere = figure.add_axes([(sphere_centre[0] - sphere_side/2)/WIDTH,
                                  1 - (sphere_centre[1] + sphere_side/2)/height,
                                  sphere_side/WIDTH, sphere_side/height])
        _draw_sphere(sphere, radius, axis_labels, projection)

        # Draw the direction of the rotation vector with the length of the radius.
        if axis is not None:
            points = np.vstack([np.zeros(3), radius*np.asarray(axis)/np.linalg.norm(axis)])
            sphere.plot(*(projection @ points.T), color=ROTATION_AXIS_COLOUR, linewidth=MOVIE_VECTOR_WIDTH*PIXEL,
                        marker="D", markevery=[1], markersize=6*PIXEL, zorder=2)

        # Make the empty trail, shaft and head of each vector, which are filled frame by frame.
        arrows = []
        for colour in colours:
            # The trail is a collection of segments, so that each of them can have its own colour.
            tail = LineCollection([], linewidth=MOVIE_TRAIL_WIDTH*PIXEL, capstyle="round", zorder=3)
            sphere.add_collection(tail, autolim=False)
            shaft, = sphere.plot([], [], color=colour, linewidth=MOVIE_VECTOR_WIDTH*PIXEL, zorder=4)
            head = PolyCollection([], facecolor=colour, edgecolor=colour, linewidth=0.5*PIXEL, zorder=5)
            sphere.add_collection(head, autolim=False)
            arrows.append((tail, shaft, head))

        # Plot the components of each vector on the left, with the markers of the current point.
        markers = []
        for number, vector in enumerate(vectors):
            panel_top = top + number*(panel_height + PANEL_SPACING)
            ax = figure.add_axes([MOVIE_MARGIN_LEFT/WIDTH, 1 - (panel_top + panel_height)/height,
                                  panel_width/WIDTH, panel_height/height])
            for k, colour in enumerate(COMPONENT_COLOURS):
                ax.plot(values, vector[:, k], color=colour, linewidth=2*PIXEL)
            line = ax.axvline(values[0], color="black", linestyle=(0, (3, 3)), linewidth=PIXEL, clip_on=False)
            points = [ax.plot([], [], "o", color=colour, markersize=8*PIXEL, markeredgewidth=0, clip_on=False)[0]
                      for colour in COMPONENT_COLOURS]
            markers.append((line, points))

            # Style the axes as in the interactive figure, with a grid and a line at zero but without a frame.
            ax.set_xlim(values.min(), values.max())
            ax.set_ylim(-1.1*radius, 1.1*radius)
            for direction in (ax.xaxis, ax.yaxis):
                direction.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
                direction.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}".replace("-", "−")))
            ax.grid(color=GRID_COLOUR, linewidth=PIXEL)
            ax.axhline(0, color=GRID_COLOUR, linewidth=2*PIXEL, zorder=1)
            ax.tick_params(length=0, labelsize=FONT_SIZE*PIXEL, labelcolor=TEXT_COLOUR,
                           labelbottom=number == nvectors - 1)
            ax.spines[:].set_visible(False)

            # Name the vector in its colour, at the same distance from the left edge for all plots.
            text = vector_names[number] if ylabel is None else f"{ylabel} ({vector_names[number]})"
            characters = len(re.sub(r"<[^>]*>|[₀-₉]", "", text))
            size = max(8, min(TITLE_SIZE, (panel_height - 20)/(0.6*max(characters, 1))))
            ax.set_ylabel(_to_mathtext(text), color=colours[number], fontsize=size*PIXEL)
            ax.yaxis.set_label_coords((27 - MOVIE_MARGIN_LEFT)/panel_width, 0.5)
            if number == nvectors - 1:
                ax.set_xlabel(_to_mathtext(xlabel), color=TEXT_COLOUR, fontsize=round(1.2*FONT_SIZE)*PIXEL,
                              labelpad=12*PIXEL)

        # Write the legend with one entry under the other, centred over the figure.
        longest = max(len(re.sub(r"<[^>]*>", "", text)) for text, _, _ in entries)
        left = MOVIE_MARGIN_LEFT + (plot_width - LEGEND_CHARACTER*longest - LEGEND_SYMBOL)/2
        for row, (text, colour, marker) in enumerate(entries):
            y = LEGEND_TOP + row*LEGEND_ROW
            figure.add_artist(Line2D([left + 5, left + 20, left + 35], [y]*3, color=colour, linewidth=5*PIXEL,
                                     solid_capstyle="butt", marker=marker, markevery=[1], markersize=9*PIXEL,
                                     transform=pixels))
            figure.text(left + 41, y, _to_mathtext(text), color=TEXT_COLOUR, fontsize=LEGEND_SIZE*PIXEL, va="center",
                        transform=pixels)

        # Text of the current value, where the interactive figure has it above its slider.
        label = figure.text(MOVIE_MARGIN_LEFT + 0.12*plot_width, top + plot_height + 81, "", color=TEXT_COLOUR,
                            fontsize=FONT_SIZE*PIXEL, va="center", transform=pixels)

        # Pick the points of the frames evenly from the whole series, and thin out long trails.
        frames = np.linspace(0, npoints - 1, max(1, round(duration*fps))).round().astype(int)
        stride = max(1, int(np.ceil(npoints/TRAIL_POINTS)))

        # Pillow writes GIF files, and FFmpeg the other formats.
        writer_class = animation.PillowWriter if filename.lower().endswith(".gif") else animation.FFMpegWriter
        writer = writer_class(fps=fps)

        # Update the moving parts and store one frame after another.
        with writer.saving(figure, filename, dpi):
            for index in frames:
                indices, opacities = _trail(values, index, trail, stride)
                for vector, colour, (tail, shaft, head) in zip(vectors, colours, arrows):
                    vertices, triangles = _cone_mesh(vector[index], HEAD_LENGTH*radius, HEAD_RADIUS*radius)

                    # Join neighbouring points of the trail. Each segment fades into the colour of the sphere according
                    # to the mean opacity of its ends. A trail of one point is a segment of zero length.
                    points = vector[indices] if len(indices) > 1 else vector[[index, index]]
                    weights = (opacities[:-1] + opacities[1:])/2 if len(indices) > 1 else opacities
                    trail_colour = to_rgb(TRAIL_COLOUR if nvectors == 1 else colour)
                    flat = points @ projection.T
                    tail.set_segments(np.stack([flat[:-1], flat[1:]], axis=1))
                    tail.set_color(np.outer(1 - weights, to_rgb(SPHERE_COLOUR)) + np.outer(weights, trail_colour))

                    # Draw the shaft to the centre of the base of the head, and the head.
                    shaft.set_data(*(projection @ np.vstack([np.zeros(3), vertices[1]]).T))
                    head.set_verts((vertices @ projection.T)[triangles])
                for vector, (line, points) in zip(vectors, markers):
                    line.set_xdata([values[index]]*2)
                    for point, component in zip(points, vector[index]):
                        point.set_data([values[index]], [component])
                label.set_text(_to_mathtext(f"{xlabel}: {values[index]:.4g}"))
                writer.grab_frame()
