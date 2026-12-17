"""
Components of a state in the space of three operators, and the parts that the
interactive vector figure and the vector movie share.

The components of a vector are the coefficients
``r_k = Tr(O_k^dagger rho) / Tr(O_k^dagger O_k)`` of three operators ``O_k`` in
the density operator ``rho``. With the Cartesian operators of a spin this is the
vector model of NMR.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Literal

import numpy as np

from spinguin._core._states import state

if TYPE_CHECKING:
    from spinguin._core._spin_system import SpinSystem

# Colours of the three components, the first three Matplotlib tab colours.
COMPONENT_COLOURS = ("#1f77b4", "#ff7f0e", "#2ca02c")

# Colours of the vectors, which are repeated for more vectors than colours.
VECTOR_COLOURS = ("#000000", "#d62728", "#8c564b", "#17becf")

# Colour of the trail of a single vector. With several vectors, each trail has the colour of its vector.
TRAIL_COLOUR = "#707070"

# Colours of the rotation axis and of the sphere with its axes.
ROTATION_AXIS_COLOUR = "#454545"
SPHERE_COLOUR = "#d0d0d0"

# Number of points on each circle of the sphere.
CIRCLE_POINTS = 101

# Length and radius of the arrow head relative to the radius of the sphere, and its number of sides.
HEAD_LENGTH = 0.16
HEAD_RADIUS = 0.055
HEAD_SIDES = 24


# Unicode superscript digits for the mass numbers of isotopes.
SUPERSCRIPT_DIGITS = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


def format_isotope(isotope: str) -> str:
    """
    Write an isotope with a superscript mass number, for example ``13C`` as ``¹³C``.

    Parameters
    ----------
    isotope : str
        Isotope, a mass number followed by the symbol of the element.

    Returns
    -------
    text : str
        Isotope with the mass number in Unicode superscript digits.
    """

    digits = "".join(character for character in isotope if character.isdigit())
    symbol = isotope[len(digits):]

    return digits.translate(SUPERSCRIPT_DIGITS) + symbol


def format_operator(operator: str) -> str:
    """
    Write an operator string with subscripts for the labels of a plot, for example ``I(x,1H)`` as ``I<sub>x</sub>(¹H)``.

    The text uses the subscripts and superscripts of the HTML subset of Plotly. The factors of a product are written
    next to each other, as ``I<sub>z</sub>(0) I<sub>x</sub>(1)``, and the terms of a sum are written out in full.

    Parameters
    ----------
    operator : str
        Operator string, see ``state``.

    Returns
    -------
    text : str
        Formatted operator.
    """

    # Format the single-spin and tensor operators, and treat the text between them as signs and products.
    terms = []
    for part in re.split(r"([IT]\([^)]*\))", operator.replace(" ", "")):
        if re.fullmatch(r"[IT]\([^)]*\)", part):
            arguments = [argument.strip() for argument in part[2:-1].split(",")]
            spin = arguments[-1]
            spin = f"({format_isotope(spin)})" if not spin.isdigit() and spin else f"({spin})" if spin else ""
            label = "".join(arguments[:-1]).replace("-", "−")
            if not terms:
                terms.append("")
            terms[-1] += f"{part[0]}<sub>{label}</sub>{spin}"
        else:
            for character in part:
                if character in "+-":
                    terms.append("−" if character == "-" else "")
                elif character == "*":
                    terms[-1] += " " if terms else ""
                elif terms:
                    terms[-1] += character
                else:
                    terms.append(character)

    return " + ".join(terms).replace("+ −", "− ")


def vector_components(
    spin_system: SpinSystem,
    states: list,
    operators: list,
    quantity: Literal["expectation", "amplitude"]="expectation",
) -> np.ndarray:
    """
    Find the values of three operators in a series of states.

    The three operators are the axes of the vector. With the Cartesian spin operators of one spin or of all spins of an
    isotope, such as ``"I(x,13C)"``, this is the vector model of NMR. Any other operators can be used, for example the
    two-spin operators ``"I(z,0)*I(x,1)"``. The operators should be Hermitian and, for the
    amplitudes, orthogonal to each other. The result can be given to ``spinguin.visualisation.plot_vector`` and
    ``spinguin.visualisation.save_vector_movie``.

    Parameters
    ----------
    spin_system : SpinSystem
        Spin system of the states.
    states : list of ndarray or csc_array
        State vectors, for example in the order of a simulation.
    operators : list of str or ndarray or csc_array
        Three operators, each given as an operator string (see ``state``) or as an operator state vector.
    quantity : {'expectation', 'amplitude'}, default='expectation'
        ``'expectation'`` gives the expectation value ``Tr(O_k^dagger rho)`` of each operator, as ``measure`` does.
        ``'amplitude'`` gives the coefficient ``Tr(O_k^dagger rho) / Tr(O_k^dagger O_k)`` of the operator in the
        density operator, which is independent of the size of the operator.

    Returns
    -------
    components : ndarray
        Real parts of the values, one row for each state and one column for each operator.

    Raises
    ------
    ValueError
        Raised if an operator string is given and the basis of the spin system has not been built, or if the quantity
        is not known.
    """
    # Check the quantity.
    if quantity not in ("expectation", "amplitude"):
        raise ValueError("Invalid value for 'quantity'. Must be 'expectation' or 'amplitude'.")

    # Convert the operator strings to state vectors.
    vectors = [state(spin_system, operator) if isinstance(operator, str) else operator for operator in operators]

    # Evaluate the squared norm of each operator for the amplitudes.
    if quantity == "amplitude":
        norms = [(vector.conj().T @ vector).trace().real for vector in vectors]
    else:
        norms = [1.0 for _ in vectors]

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


def _parse_spheres(
    components: np.ndarray | list,
    values: np.ndarray | None,
    xlabel: str | None,
    names: list | None,
    vector_names: list | None,
    axis: np.ndarray | list | None,
) -> tuple[list, np.ndarray, str, list, list, list]:
    """
    Bring the input of a vector plot with one or several spheres into a common form and fill in the defaults.

    Parameters
    ----------
    components : ndarray or list
        One vector with the shape ``(points, 3)``, several vectors of one sphere as an array with the shape
        ``(vectors, points, 3)`` or a list of such arrays, or several spheres as a list that has a list of vectors for
        each sphere.
    values : ndarray or None
        One value for each point.
    xlabel : str or None
        Name and unit of the values.
    names : list or None
        Names of the three components, either one list for all spheres or one list for each sphere.
    vector_names : list or None
        Names of the vectors, either one list for all vectors or one list for each sphere.
    axis : array-like or list or None
        Rotation vector of a single sphere, or a list of one rotation vector or None for each sphere.
    Returns
    -------
    spheres : list of ndarray
        Components of each sphere with the shape ``(vectors, points, 3)``.
    values : ndarray
        One value for each point.
    xlabel : str
        Name and unit of the values.
    names : list of list of str
        Names of the three components of each sphere.
    vector_names : list of list of str
        Names of the vectors of each sphere.
    axes : list
        Rotation vector of each sphere, or None.

    Raises
    ------
    ValueError
        Raised if the spheres differ in the number of points, or the names or axes do not fit the spheres.
    """

    # A list of arrays with two dimensions is the vectors of one sphere, any other list has one entry for each sphere.
    if isinstance(components, np.ndarray) or all(np.ndim(item) == 2 for item in components):
        groups = [components]
    else:
        groups = list(components)
    spheres = []
    for group in groups:
        array = np.asarray(group, dtype=float)
        spheres.append(array[np.newaxis] if array.ndim == 2 else array)
    npoints = spheres[0].shape[1]
    if any(sphere.shape[1] != npoints or sphere.shape[2] != 3 for sphere in spheres):
        raise ValueError("All vectors must have three components and the same number of points.")

    # Number the points if no values are given.
    if xlabel is None:
        xlabel = "Point" if values is None else "Value"
    values = np.arange(npoints) if values is None else np.asarray(values)

    # Name the components, either for all spheres or for each.
    if names is None:
        names = ["r1", "r2", "r3"]
    names = [list(names)]*len(spheres) if all(isinstance(name, str) for name in names) else [list(n) for n in names]
    if len(names) != len(spheres):
        raise ValueError("Give one list of three component names for each sphere.")

    # Name the vectors, either in one list or for each sphere.
    nvectors = sum(len(sphere) for sphere in spheres)
    if vector_names is None:
        vector_names = ["Vector"] if nvectors == 1 else [f"Vector {k + 1}" for k in range(nvectors)]
    if all(isinstance(name, str) for name in vector_names):
        if len(vector_names) != nvectors:
            raise ValueError("Give one name for each vector.")
        first = np.cumsum([0] + [len(sphere) for sphere in spheres])
        vector_names = [list(vector_names[first[k]:first[k + 1]]) for k in range(len(spheres))]
    elif [len(group) for group in vector_names] != [len(sphere) for sphere in spheres]:
        raise ValueError("Give one list of vector names for each sphere.")

    # Give the rotation axis of each sphere.
    if axis is None:
        axes = [None]*len(spheres)
    elif all(item is not None and np.ndim(item) == 0 for item in axis):
        if len(spheres) != 1:
            raise ValueError("Give one rotation axis for each sphere, or None.")
        axes = [np.asarray(axis, dtype=float)]
    else:
        axes = [None if item is None else np.asarray(item, dtype=float) for item in axis]
        if len(axes) != len(spheres):
            raise ValueError("Give one rotation axis for each sphere, or None.")

    return spheres, values, xlabel, names, vector_names, axes


def _trail_length(
    values: np.ndarray,
    trail: float,
) -> float:
    """
    Convert the length of a trail from the fraction of the range of the values to the units of the values.

    Parameters
    ----------
    values : ndarray
        Values of the points.
    trail : float
        Length of the trail as a fraction of the range of ``values``. One is the whole history.

    Returns
    -------
    length : float
        Length of the trail in the units of ``values``.
    """

    # Scale the fraction by the range that is plotted.
    return trail*(np.max(values) - np.min(values))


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
