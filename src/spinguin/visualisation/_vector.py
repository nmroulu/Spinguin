"""
Components of a state in the space of three operators, and the parts that the
interactive vector figure and the vector movie share.

The components of a vector are the coefficients
``r_k = Tr(O_k^dagger rho) / Tr(O_k^dagger O_k)`` of three operators ``O_k`` in
the density operator ``rho``. With the Cartesian operators of a spin this is the
vector model of NMR.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from spinguin._core._states import state

if TYPE_CHECKING:
    from spinguin._core._spin_system import SpinSystem

# Colours of the three components, the first three Matplotlib tab colours.
COMPONENT_COLOURS = ("#1f77b4", "#ff7f0e", "#2ca02c")

# Colours of the vectors, which are repeated for more vectors than colours.
VECTOR_COLOURS = ("#000000", "#9467bd", "#8c564b", "#17becf")

# Colour of the trail of a single vector. With several vectors, each trail has the colour of its vector.
TRAIL_COLOUR = "#707070"

# Colours of the rotation axis and of the sphere with its axes.
ROTATION_AXIS_COLOUR = "#d62728"
SPHERE_COLOUR = "#d0d0d0"

# Number of points on each circle of the sphere.
CIRCLE_POINTS = 101

# Length and radius of the arrow head relative to the radius of the sphere, and its number of sides.
HEAD_LENGTH = 0.16
HEAD_RADIUS = 0.055
HEAD_SIDES = 24


def vector_components(
    spin_system: SpinSystem,
    states: list,
    operators: list,
) -> np.ndarray:
    """
    Find the coefficients of three operators in a series of states.

    The component ``k`` is ``Tr(O_k^dagger rho) / Tr(O_k^dagger O_k)``, the coefficient of the operator ``O_k`` in the
    density operator ``rho``. The operators should be Hermitian and orthogonal to each other. The result can be given
    to ``spinguin.visualisation.plot_vector`` and ``spinguin.visualisation.save_vector_movie``.

    Parameters
    ----------
    spin_system : SpinSystem
        Spin system of the states.
    states : list of ndarray or csc_array
        State vectors, for example in the order of a simulation.
    operators : list of str or ndarray or csc_array
        Three operators, each given as an operator string (see ``state``) or as an operator state vector.

    Returns
    -------
    components : ndarray
        Real parts of the coefficients, one row for each state and one column for each operator.

    Raises
    ------
    ValueError
        Raised if an operator string is given and the basis of the spin system has not been built.
    """
    # Convert the operator strings to state vectors.
    vectors = [state(spin_system, operator) if isinstance(operator, str) else operator for operator in operators]

    # Evaluate the squared norm of each operator.
    norms = [(vector.conj().T @ vector).trace().real for vector in vectors]

    # Project every state onto the operators.
    components = np.array([
        [(vector.conj().T @ rho).trace().real/norm for vector, norm in zip(vectors, norms)]
        for rho in states
    ])

    return components


def _parse_vectors(
    components: np.ndarray | list,
    values: np.ndarray | None,
    xlabel: str | None,
    names: list | None,
    vector_names: list | None,
) -> tuple[np.ndarray, np.ndarray, str, list, list]:
    """
    Bring the input of a vector plot into a common form and fill in the defaults.

    Parameters
    ----------
    components : ndarray or list of ndarray
        Components of one vector with the shape ``(points, 3)``, or of several vectors as a list of such arrays.
    values : ndarray or None
        One value for each point.
    xlabel : str or None
        Name and unit of the values.
    names : list of str or None
        Names of the three components.
    vector_names : list of str or None
        Names of the vectors.

    Returns
    -------
    vectors : ndarray
        Components with the shape ``(vectors, points, 3)``.
    values : ndarray
        One value for each point.
    xlabel : str
        Name and unit of the values.
    names : list of str
        Names of the three components.
    vector_names : list of str
        Names of the vectors.
    """
    # Add the axis of the vectors to a single vector.
    vectors = np.asarray(components, dtype=float)
    if vectors.ndim == 2:
        vectors = vectors[np.newaxis]

    # Number the points if no values are given.
    if xlabel is None:
        xlabel = "Point" if values is None else "Value"
    if values is None:
        values = np.arange(vectors.shape[1])

    # Name the components and the vectors.
    if names is None:
        names = ["r1", "r2", "r3"]
    if vector_names is None:
        vector_names = ["Vector"] if len(vectors) == 1 else [f"Vector {k + 1}" for k in range(len(vectors))]

    return vectors, np.asarray(values), xlabel, names, vector_names


def _trail(
    values: np.ndarray,
    index: int,
    trail: float | None,
    stride: int=1,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Find the points of the trail that ends at a given point, and how visible each of them is.

    The trail fades linearly from fully visible at its end point to invisible at its oldest edge. Without a length,
    the trail covers the whole history and fades towards the first point, with equal steps between the points.

    Parameters
    ----------
    values : ndarray
        Increasing values of the points.
    index : int
        Last point of the trail.
    trail : float or None
        Length of the trail in the units of the values. None means the whole history.
    stride : int, default=1
        Only every ``stride``-th point is taken, and always the last one.

    Returns
    -------
    indices : ndarray
        Indices of the points of the trail, from the oldest to the newest.
    opacities : ndarray
        Opacity of each of these points between 0 and 1.
    """
    # The small margin keeps the point at exactly the trail length despite rounding errors.
    start = 0 if trail is None else int(np.searchsorted(values, values[index] - trail*(1 + 1e-9)))
    indices = np.append(np.arange(start, index, stride), index)

    # The opacity falls linearly with the age of the point.
    if trail is None:
        opacities = indices/index if index > 0 else np.ones(1)
    else:
        # A trail of zero length consists of the current point only.
        opacities = np.clip(1 - (values[index] - values[indices])/max(trail, np.finfo(float).tiny), 0, 1)

    return indices, opacities


def _cone_mesh(
    tip: np.ndarray,
    length: float,
    radius: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Triangulate the cone at the end of an arrow from the origin.

    Parameters
    ----------
    tip : ndarray
        End point of the arrow.
    length : float
        Length of the cone. It is shortened to the length of the arrow if the arrow is shorter.
    radius : float
        Radius of the base of the cone, shrunk together with the length.

    Returns
    -------
    vertices : ndarray
        The apex, the centre of the base and the points around the base, one per row.
    triangles : ndarray
        Indices of the three vertices of each triangle, one triangle per row.
    """
    # Find the direction of the arrow, using the third axis for an arrow of zero length.
    norm = np.linalg.norm(tip)
    direction = tip/norm if norm > 0 else np.array([0.0, 0.0, 1.0])

    # Shrink the cone for arrows that are shorter than its length.
    scale = min(1.0, norm/length)

    # Two unit vectors perpendicular to the arrow and to each other.
    helper = np.eye(3)[np.argmin(np.abs(direction))]
    first = np.cross(direction, helper)
    first /= np.linalg.norm(first)
    second = np.cross(direction, first)

    # The vertices are the apex, the centre of the base and the points around the base.
    angles = np.linspace(0, 2*np.pi, HEAD_SIDES, endpoint=False)
    centre = tip - scale*length*direction
    base = centre + scale*radius*(np.outer(np.cos(angles), first) + np.outer(np.sin(angles), second))
    vertices = np.vstack([tip, centre, base])

    # Each side of the base spans one triangle with the apex and one with the centre.
    here = np.arange(HEAD_SIDES) + 2
    after = np.roll(here, -1)
    sides = np.column_stack([np.zeros(HEAD_SIDES, dtype=int), here, after])
    bottom = np.column_stack([np.ones(HEAD_SIDES, dtype=int), after, here])

    return vertices, np.vstack([sides, bottom])
