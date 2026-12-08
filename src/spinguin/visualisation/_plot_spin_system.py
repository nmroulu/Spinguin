"""
Interactive three-dimensional plot of a spin system and its interactions.

Rank-2 interaction tensors are drawn as surfaces whose distance from the
nucleus in the direction of the unit vector ``n`` is proportional to
``|n.A.n|``, coloured by the sign of ``n.A.n``. Each pair of spins is joined by
a line that reports its distance and couplings on hovering. The coordinate grid
is drawn with traces, so that it is switched in the legend like the other layers.

The van der Waals solid, the hydrodynamic ellipsoid of the rotational diffusion and the ellipsoid of the rotational
correlation times are drawn as translucent surfaces. They describe the molecule as a whole and need a
:class:`~spinguin._core._molecule.Molecule`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from spinguin._core._interactions import Q_intr_tensors, dd_constants
from spinguin._core._molecule import VDW_RADII
from spinguin._core._relaxation import Perrin_factors
from spinguin._core._validation import require

if TYPE_CHECKING:
    import plotly.graph_objects as go

    from spinguin._core._molecule import Molecule
    from spinguin._core._spin_system import SpinSystem

# Marker colours of the elements and the colour of the remaining elements.
ELEMENT_COLOURS = {
    "H": "#d9d9d9",
    "C": "#606060",
    "N": "#2f55d4",
    "O": "#d62f2f",
    "F": "#4caf50",
    "P": "#e08214",
    "S": "#d4c02f",
    "Cl": "#2e8b57",
    "Xe": "#3a9bb5",
}
OTHER_ELEMENT_COLOUR = "#c060c0"

# Colours of the negative and positive parts of each tensor layer.
TENSOR_COLOURS = {
    "shielding": ("#2166ac", "#b2182b"),
    "efg": ("#7b3294", "#e08214"),
}

# Names of the layers in the legend.
LAYER_NAMES = {
    "shielding": "Shielding",
    "efg": "EFG",
    "couplings": "Couplings",
    "solid": "Van der Waals solid",
    "ellipsoid": "Hydrodynamic ellipsoid",
    "correlation": "Correlation times",
    "grid": "Grid",
}

# Colours of the hydrodynamic ellipsoid and of the ellipsoid of the correlation times, the green and the purple of the
# Matplotlib tab colours.
ELLIPSOID_COLOUR = "#2ca02c"
CORRELATION_COLOUR = "#9467bd"

# Opacities of the van der Waals solid and of the ellipsoids.
SOLID_OPACITY = 0.35
ELLIPSOID_OPACITY = 0.25

# Number of polar and azimuthal angles of the sphere of each atom in the van der Waals solid.
SOLID_NTHETA = 25
SOLID_NPHI = 48

# Number of points and line width of the principal sections that outline an ellipsoid.
OUTLINE_POINTS = 120
OUTLINE_WIDTH = 3

# Number of bisection steps that locate the intersection of two spheres of the van der Waals solid.
CLIP_ITERATIONS = 40

# Colour of the coupling lines, the orange of the Matplotlib tab colours.
COUPLING_COLOUR = "#ff7f0e"

# Number of points along each coupling line, so that the line can be hovered over anywhere.
LINE_POINTS = 21

# Marker diameter of the atoms in pixels per Å of van der Waals radius.
MARKER_SIZE = 20

# Radius used for the markers of elements without a tabulated van der Waals radius, in Å.
OTHER_RADIUS = 2.0

# Largest radius of a tensor surface in Å when no scale is given.
TENSOR_RADIUS = 0.8

# Free space around the outermost objects of the figure in Å.
FRAME_MARGIN = 0.5

# Width of the figure in pixels, so that it does not stretch over a wide page.
WIDTH = 760

# Largest number of grid intervals along the longest side of the figure.
GRID_INTERVALS = 10

# Colours of the grid lines and of the grid labels.
GRID_COLOUR = "#c0c0c0"
GRID_LABEL_COLOUR = "#606060"

# Distances of the tick labels and of the axis names from the edges of the grid in Å.
TICK_OFFSET = 0.3
TITLE_OFFSET = 0.8

# Two atoms are bonded if their distance is below this fraction of the sum of their van der Waals radii.
BOND_FRACTION = 0.6


def _bond_pairs(
    elements: np.ndarray,
    xyz: np.ndarray,
) -> list:
    """
    Find the bonded pairs of atoms from the interatomic distances.

    Parameters
    ----------
    elements : ndarray
        Element symbols of the atoms.
    xyz : ndarray
        Cartesian coordinates of the atoms in Å.

    Returns
    -------
    list of tuple of int
        Index pairs of the bonded atoms. Elements without a tabulated van der Waals radius form no bonds.
    """
    # Look up the van der Waals radii, using zero for elements that are not tabulated.
    radii = [VDW_RADII.get(element, 0) for element in elements]

    # Collect the pairs that are closer than the bonding distance.
    bonds = []
    for i in range(len(elements)):
        for j in range(i):
            if radii[i] and radii[j]:
                if np.linalg.norm(xyz[i] - xyz[j]) < BOND_FRACTION*(radii[i] + radii[j]):
                    bonds.append((i, j))

    return bonds


def _sphere_grid(
    ntheta: int=31,
    nphi: int=60,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Triangulate the unit sphere on a grid of polar and azimuthal angles.

    Parameters
    ----------
    ntheta : int, default=31
        Number of polar angles of the grid.
    nphi : int, default=60
        Number of azimuthal angles of the grid.

    Returns
    -------
    n : ndarray
        Unit vectors of the grid points with shape (ntheta*nphi, 3).
    triangles : ndarray
        Vertex indices of the triangles with shape (ntriangles, 3), closing the surface in the azimuthal direction.
    """
    # Build the unit vectors on a spherical grid.
    theta, phi = np.meshgrid(np.linspace(0, np.pi, ntheta), np.linspace(0, 2*np.pi, nphi, endpoint=False),
                             indexing="ij")
    n = np.stack([np.sin(theta)*np.cos(phi), np.sin(theta)*np.sin(phi), np.cos(theta)], axis=-1).reshape(-1, 3)

    # Connect neighbouring grid points, closing the surface in the azimuthal direction.
    index = np.arange(ntheta*nphi).reshape(ntheta, nphi)
    a, b = index[:-1], index[1:]
    c, d = np.roll(a, -1, axis=1), np.roll(b, -1, axis=1)
    triangles = np.concatenate([np.stack([a, b, d], axis=-1).reshape(-1, 3),
                                np.stack([a, d, c], axis=-1).reshape(-1, 3)])

    return n, triangles


def _tensor_surface(
    tensor: np.ndarray,
    centre: np.ndarray,
    scale: float,
    ntheta: int=31,
    nphi: int=60,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Triangulate the surface ``centre + scale*|n.A.n|*n`` of a rank-2 tensor ``A``.

    Parameters
    ----------
    tensor : ndarray
        3x3 tensor. Only its symmetric part contributes.
    centre : ndarray
        Position of the surface in Å.
    scale : float
        Length in Å that corresponds to a unit value of the tensor.
    ntheta : int, default=31
        Number of polar angles of the grid.
    nphi : int, default=60
        Number of azimuthal angles of the grid.

    Returns
    -------
    vertices : ndarray
        Vertex coordinates with shape (ntheta*nphi, 3).
    triangles : ndarray
        Vertex indices of the triangles with shape (ntriangles, 3).
    values : ndarray
        Value of ``n.A.n`` at each vertex.
    """
    # Build the unit vectors and the triangles of the grid.
    n, triangles = _sphere_grid(ntheta, nphi)

    # Evaluate the quadratic form and place the vertices.
    values = np.einsum("ki,ij,kj->k", n, tensor, n)
    vertices = centre + scale*np.abs(values)[:, np.newaxis]*n

    return vertices, triangles, values


def _ellipsoid_surface(
    semi_axes: np.ndarray,
    axes: np.ndarray,
    centre: np.ndarray,
    ntheta: int=31,
    nphi: int=60,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Triangulate the surface of an ellipsoid.

    Parameters
    ----------
    semi_axes : ndarray
        Semi-axes of the ellipsoid in Å.
    axes : ndarray
        Unit vectors of the principal axes as the columns of a 3x3 array, in the order of ``semi_axes``.
    centre : ndarray
        Centre of the ellipsoid in Å.
    ntheta : int, default=31
        Number of polar angles of the grid.
    nphi : int, default=60
        Number of azimuthal angles of the grid.

    Returns
    -------
    vertices : ndarray
        Vertex coordinates with shape (ntheta*nphi, 3). In the frame of the principal axes, the vertices obey
        ``sum((x/semi_axes)**2) = 1``.
    triangles : ndarray
        Vertex indices of the triangles with shape (ntriangles, 3).
    """
    # Stretch the unit sphere along the principal axes and move it to the centre.
    n, triangles = _sphere_grid(ntheta, nphi)
    vertices = centre + (n*semi_axes) @ axes.T

    return vertices, triangles


def _tensor_traces(
    layer: str,
    tensors: dict,
    labels: dict,
    xyz: np.ndarray,
    scale: float | None,
) -> list:
    """
    Make the surface traces of one tensor layer.

    Parameters
    ----------
    layer : {'shielding', 'efg'}
        Layer that the tensors belong to.
    tensors : dict
        Symmetric 3x3 tensors to be drawn, with the spin indices as keys.
    labels : dict
        Hover text of each tensor, with the spin indices as keys.
    xyz : ndarray
        Cartesian coordinates of the spins in Å.
    scale : float or None
        Length in Å that corresponds to a unit value of the tensors. If None, the largest surface of the layer
        has the radius ``TENSOR_RADIUS``.

    Returns
    -------
    list
        One Plotly mesh trace for each tensor.
    """
    import plotly.graph_objects as go

    # Scale the whole layer by its largest principal value, so that the surfaces are comparable.
    if scale is None:
        scale = TENSOR_RADIUS / max(np.abs(np.linalg.eigvalsh(tensor)).max() for tensor in tensors.values())

    # Colour the negative and positive parts differently.
    negative, positive = TENSOR_COLOURS[layer]
    colourscale = [[0, negative], [0.5, negative], [0.5, positive], [1, positive]]

    # Build one surface for each spin.
    traces = []
    for spin, tensor in tensors.items():
        vertices, triangles, values = _tensor_surface(tensor, xyz[spin], scale)

        # Four decimals in Å are ample for drawing and keep saved figures small.
        vertices = np.round(vertices, 4)
        traces.append(go.Mesh3d(
            x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2],
            i=triangles[:, 0], j=triangles[:, 1], k=triangles[:, 2],
            intensity=np.sign(values).astype(int), cmin=-1, cmax=1, colorscale=colourscale, showscale=False,
            opacity=0.6, hovertext=labels[spin], hoverinfo="text",
        ))

    return traces


def _shielding_traces(
    spin_system: SpinSystem,
    isotropic: bool,
    scale: float | None,
) -> list:
    """
    Make the surface traces of the shielding tensors.

    Parameters
    ----------
    spin_system : SpinSystem
        Spin system to be drawn.
    isotropic : bool
        Whether the isotropic part of the shielding is included in the surfaces.
    scale : float or None
        Length in Å that corresponds to 1 ppm.

    Returns
    -------
    list
        One Plotly mesh trace for each spin with a non-zero tensor.
    """
    # Collect the symmetric part of each shielding tensor, with or without its isotropic part.
    tensors, labels = {}, {}
    for spin, sigma in enumerate(spin_system.shielding):
        symmetric = (sigma + sigma.T) / 2
        sigma_iso = np.trace(symmetric) / 3
        tensor = symmetric if isotropic else symmetric - sigma_iso*np.eye(3)

        # Skip the tensors that have nothing to draw.
        if np.allclose(tensor, 0):
            continue

        principal = ", ".join(f"{value:.2f}" for value in np.linalg.eigvalsh(symmetric))
        tensors[spin] = tensor
        labels[spin] = (f"Shielding of spin {spin} ({spin_system.isotopes[spin]})<br>"
                        f"isotropic: {sigma_iso:.2f} ppm<br>principal values: {principal} ppm")

    if not tensors:
        return []

    return _tensor_traces("shielding", tensors, labels, spin_system.xyz, scale)


def _efg_traces(
    spin_system: SpinSystem,
    scale: float | None,
) -> list:
    """
    Make the surface traces of the electric field gradients of the quadrupolar nuclei.

    Parameters
    ----------
    spin_system : SpinSystem
        Spin system to be drawn.
    scale : float or None
        Length in Å that corresponds to a field gradient of 1 atomic unit.

    Returns
    -------
    list
        One Plotly mesh trace for each quadrupolar spin with a non-zero field gradient.
    """
    # Quadrupolar coupling tensors in rad/s, which give the coupling constants.
    Q_tensors = Q_intr_tensors(spin_system)

    # Collect the field gradients of the spins larger than one half.
    tensors, labels = {}, {}
    for spin, efg in enumerate(spin_system.efg):
        S = spin_system.spins[spin]
        if S <= 1/2 or np.allclose(efg, 0):
            continue

        # Order the principal values by magnitude, so that |xx| <= |yy| <= |zz|.
        principal = np.linalg.eigvalsh((Q_tensors[spin] + Q_tensors[spin].T) / 2)
        xx, yy, zz = principal[np.argsort(np.abs(principal))]

        # Quadrupolar coupling constant e^2qQ/h and asymmetry parameter.
        C_Q = zz*2*S*(2*S - 1) / (2*np.pi)
        eta = (xx - yy) / zz if zz else 0

        tensors[spin] = (efg + efg.T) / 2
        values = ", ".join(f"{value:.4f}" for value in np.linalg.eigvalsh(tensors[spin]))
        labels[spin] = (f"EFG of spin {spin} ({spin_system.isotopes[spin]})<br>principal values: {values} a.u."
                        f"<br>C_Q: {C_Q / 1e6:.3f} MHz, asymmetry: {eta:.3f}")

    if not tensors:
        return []

    return _tensor_traces("efg", tensors, labels, spin_system.xyz, scale)


def _coupling_traces(
    spin_system: SpinSystem,
) -> list:
    """
    Make the line traces that join the pairs of spins.

    Parameters
    ----------
    spin_system : SpinSystem
        Spin system to be drawn.

    Returns
    -------
    list
        One Plotly trace with a dotted line for each pair. Hovering over a line shows the distance and the
        couplings of the pair.
    """
    import plotly.graph_objects as go

    # Distances in Å and couplings in Hz.
    distances = np.linalg.norm(spin_system.xyz[:, np.newaxis] - spin_system.xyz, axis=2)
    J = spin_system.J_couplings
    dd = dd_constants(spin_system) / (2*np.pi)

    # Plotly's 'dash' style appears dotted in a 3D figure, whereas its 'dot' style is too fine to be seen as such.
    line = dict(color=COUPLING_COLOUR, width=5, dash="dash")

    # Draw each pair as its own trace, because the dashes would grow with the length of a joint trace.
    traces = []
    for i, j in [(i, j) for i in range(spin_system.nspins) for j in range(i)]:
        points = np.round(np.linspace(spin_system.xyz[i], spin_system.xyz[j], LINE_POINTS), 4)

        # Every point of the line carries the description of the pair.
        label = (f"Spins {j}-{i} ({spin_system.isotopes[j]}, {spin_system.isotopes[i]})<br>"
                 f"distance: {distances[i, j]:.3f} Å<br>"
                 f"J coupling: {J[i, j]:.2f} Hz<br>"
                 f"dipolar coupling: {dd[i, j]:.1f} Hz")
        traces.append(go.Scatter3d(x=points[:, 0], y=points[:, 1], z=points[:, 2], mode="lines", line=line,
                                   hovertext=LINE_POINTS*[label], hoverinfo="text"))

    return traces


def _structure_traces(
    spin_system: SpinSystem,
    molecule: Molecule | None,
) -> list:
    """
    Make the traces of the bonds and the atoms.

    Parameters
    ----------
    spin_system : SpinSystem
        Spin system to be drawn.
    molecule : Molecule or None
        Parent molecule, whose atoms outside the spin system are drawn faded. If None, only the spins are drawn.

    Returns
    -------
    list
        Plotly traces of the bonds, the other atoms of the molecule and the spins. The diameters of the atom markers
        are proportional to the Bondi van der Waals radii.
    """
    import plotly.graph_objects as go

    traces = []
    source = spin_system if molecule is None else molecule
    elements = np.array([isotope.lstrip("0123456789") for isotope in source.isotopes])

    # Draw all bonds as one trace, separating the segments with gaps.
    segments = []
    for i, j in _bond_pairs(elements, source.xyz):
        segments += [source.xyz[i], source.xyz[j], np.full(3, np.nan)]
    if segments:
        segments = np.array(segments)
        traces.append(go.Scatter3d(x=segments[:, 0], y=segments[:, 1], z=segments[:, 2], mode="lines",
                                   line=dict(color="#909090", width=6), name="Bonds", hoverinfo="skip"))

    # Draw the atoms of the parent molecule that are not spins.
    if molecule is not None:
        distances = np.linalg.norm(molecule.xyz[:, np.newaxis] - spin_system.xyz, axis=2)
        others = np.where(distances.min(axis=1) > 1e-3)[0]
        if len(others):
            sizes = [MARKER_SIZE*VDW_RADII.get(e, OTHER_RADIUS) for e in elements[others]]
            traces.append(go.Scatter3d(
                x=molecule.xyz[others, 0], y=molecule.xyz[others, 1], z=molecule.xyz[others, 2], mode="markers",
                marker=dict(size=sizes, color=[ELEMENT_COLOURS.get(e, OTHER_ELEMENT_COLOUR) for e in elements[others]]),
                opacity=0.4, name="Other atoms", hovertext=list(molecule.isotopes[others]), hoverinfo="text",
            ))

    # Draw the spins with their indices.
    spin_elements = [isotope.lstrip("0123456789") for isotope in spin_system.isotopes]
    sizes = [MARKER_SIZE*VDW_RADII.get(e, OTHER_RADIUS) for e in spin_elements]
    hover = [f"spin {i}: {isotope}<br>chemical shift: {shift:.2f} ppm"
             for i, (isotope, shift) in enumerate(zip(spin_system.isotopes, spin_system.chemical_shifts))]
    traces.append(go.Scatter3d(
        x=spin_system.xyz[:, 0], y=spin_system.xyz[:, 1], z=spin_system.xyz[:, 2], mode="markers+text",
        marker=dict(size=sizes, color=[ELEMENT_COLOURS.get(e, OTHER_ELEMENT_COLOUR) for e in spin_elements],
                    line=dict(color="#404040", width=1)),
        text=[str(i) for i in range(spin_system.nspins)], textposition="middle center",
        textfont=dict(color="black", size=14),
        name="Spins", hovertext=hover, hoverinfo="text",
    ))

    return traces


def _outside_distance(
    points: np.ndarray,
    centres: np.ndarray,
    radii: np.ndarray,
) -> np.ndarray:
    """
    Calculate the distance of points from the union of spheres, positive outside the union.

    Parameters
    ----------
    points : ndarray
        Points with shape (npoints, 3) in Å.
    centres : ndarray
        Centres of the spheres with shape (nspheres, 3) in Å.
    radii : ndarray
        Radii of the spheres in Å.

    Returns
    -------
    ndarray
        Distance of each point from the nearest sphere surface, negative inside a sphere. Infinite without spheres.
    """
    if len(centres) == 0:
        return np.full(len(points), np.inf)

    return (np.linalg.norm(points[:, np.newaxis] - centres, axis=2) - radii).min(axis=1)


def _clip_sphere(
    n: np.ndarray,
    triangles: np.ndarray,
    centre: np.ndarray,
    radius: float,
    others: np.ndarray,
    other_radii: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Cut away the part of a triangulated sphere that lies inside other spheres.

    The triangles that cross the surface of another sphere are cut exactly at the intersection, so that the clipped
    surface ends on the intersection curve and does not reach into the other spheres.

    Parameters
    ----------
    n : ndarray
        Unit vectors of the vertices of the triangulated sphere with shape (nvertices, 3).
    triangles : ndarray
        Vertex indices of the triangles with shape (ntriangles, 3).
    centre : ndarray
        Centre of the sphere in Å.
    radius : float
        Radius of the sphere in Å.
    others : ndarray
        Centres of the other spheres with shape (nspheres, 3) in Å.
    other_radii : ndarray
        Radii of the other spheres in Å.

    Returns
    -------
    vertices : ndarray
        Vertex coordinates in Å, including the new vertices on the intersection curves.
    triangles : ndarray
        Vertex indices of the triangles that remain outside the other spheres.
    """
    nvertices = len(n)
    inside = _outside_distance(centre + radius*n, others, other_radii) < 0

    # Find the edges with one end inside and the other end outside the other spheres.
    edges = np.unique(np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]),
                              axis=1), axis=0)
    edges = edges[inside[edges[:, 0]] != inside[edges[:, 1]]]
    end_out = np.where(inside[edges[:, 0]], edges[:, 1], edges[:, 0])
    end_in = np.where(inside[edges[:, 0]], edges[:, 0], edges[:, 1])

    # Locate the point of each edge where the sphere meets another sphere by bisection along the sphere.
    low, high = np.zeros(len(edges)), np.ones(len(edges))
    for _ in range(CLIP_ITERATIONS):
        middle = (low + high) / 2
        points = (1 - middle)[:, np.newaxis]*n[end_out] + middle[:, np.newaxis]*n[end_in]
        points /= np.linalg.norm(points, axis=1)[:, np.newaxis]
        outside = _outside_distance(centre + radius*points, others, other_radii) >= 0
        low, high = np.where(outside, middle, low), np.where(outside, high, middle)
    cuts = (1 - low)[:, np.newaxis]*n[end_out] + low[:, np.newaxis]*n[end_in]
    cuts /= np.linalg.norm(cuts, axis=1)[:, np.newaxis]
    vertices = centre + radius*np.concatenate([n, cuts])

    # Look up the new vertex of an edge from the keys of the sorted edges.
    keys = edges[:, 0]*nvertices + edges[:, 1]

    def cut(u, v):
        return nvertices + np.searchsorted(keys, np.minimum(u, v)*nvertices + np.maximum(u, v))

    # Keep the triangles outside, and cut the triangles that cross the intersection into one or two triangles.
    count = inside[triangles].sum(axis=1)
    kept = [triangles[count == 0]]

    # One vertex outside, rolled to the first place: the corner of the triangle that remains.
    selected = count == 2
    first = np.argmin(inside[triangles[selected]], axis=1)
    o, p, q = np.take_along_axis(triangles[selected], (first[:, np.newaxis] + np.arange(3)) % 3, axis=1).T
    kept.append(np.stack([o, cut(o, p), cut(q, o)], axis=1))

    # One vertex inside, rolled to the first place: the remaining quadrilateral is split into two triangles.
    selected = count == 1
    first = np.argmax(inside[triangles[selected]], axis=1)
    i, o1, o2 = np.take_along_axis(triangles[selected], (first[:, np.newaxis] + np.arange(3)) % 3, axis=1).T
    kept.append(np.stack([o1, o2, cut(o2, i)], axis=1))
    kept.append(np.stack([o1, cut(o2, i), cut(i, o1)], axis=1))

    return vertices, np.concatenate(kept)


def _solid_traces(
    molecule: Molecule | None,
) -> list:
    """
    Make the surface traces of the van der Waals solid, the union of the spheres of the atoms.

    Parameters
    ----------
    molecule : Molecule or None
        Molecule whose atoms are drawn with the radii of ``Molecule.vdw_radii``.

    Returns
    -------
    list
        One Plotly mesh trace for each atom that has a visible part of its surface. The parts of a sphere inside the
        sphere of another atom are cut away exactly at the intersection, so that only the outer surface of the solid
        is drawn. Empty without a molecule.
    """
    import plotly.graph_objects as go

    if molecule is None:
        return []

    # Look up the elements and the radii of the atoms.
    elements = [isotope.lstrip("0123456789") for isotope in molecule.isotopes]
    radii = np.asarray(molecule.vdw_radii, dtype=float)

    # Triangulate one sphere and use it for every atom.
    n, triangles = _sphere_grid(SOLID_NTHETA, SOLID_NPHI)

    traces = []
    for atom, (element, radius) in enumerate(zip(elements, radii)):

        # Cut the sphere at the other spheres and drop the vertices that remain unused.
        others = np.delete(np.arange(len(elements)), atom)
        vertices, triangles_kept = _clip_sphere(n, triangles, molecule.xyz[atom], radius, molecule.xyz[others],
                                                radii[others])
        if len(triangles_kept) == 0:
            continue

        # Renumber the vertices that the kept triangles use, with four decimals in Å for small saved figures.
        used, renumbered = np.unique(triangles_kept, return_inverse=True)
        vertices = np.round(vertices[used], 4)
        renumbered = renumbered.reshape(-1, 3)
        traces.append(go.Mesh3d(
            x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2],
            i=renumbered[:, 0], j=renumbered[:, 1], k=renumbered[:, 2],
            color=ELEMENT_COLOURS.get(element, OTHER_ELEMENT_COLOUR), opacity=SOLID_OPACITY,
            hovertext=f"atom {atom}: {molecule.isotopes[atom]}<br>van der Waals radius: {radius:.2f} Å",
            hoverinfo="text",
        ))

    return traces


def _correlation_times(
    molecule: Molecule,
    tau_c: float | np.ndarray | None,
) -> tuple[np.ndarray, bool]:
    """
    Obtain the correlation times of the rotation about the principal axes of a molecule.

    Parameters
    ----------
    molecule : Molecule
        Molecule whose ``semi_axes`` define the Perrin ellipsoid.
    tau_c : float or ndarray or None
        Rank-2 correlation times ``1/(6D)`` of the spin system in s, one value or three along the principal axes.

    Returns
    -------
    tau : ndarray
        Correlation times of the three principal axes. If ``tau_c`` is not set, the Perrin friction factors of the
        ellipsoid divided by the largest one, which are the ratios of the correlation times for any temperature and
        viscosity.
    absolute : bool
        Whether ``tau`` is in s, which is the case if ``tau_c`` is set.
    """
    if tau_c is None:
        factors = Perrin_factors(*molecule.semi_axes)
        return factors / factors.max(), False

    return np.broadcast_to(np.asarray(tau_c, dtype=float), 3).copy(), True


def _tau_label(
    tau: np.ndarray,
    absolute: bool,
    axis: int,
) -> str:
    """
    Describe the correlation time of a principal axis for a hover text.

    Parameters
    ----------
    tau : ndarray
        Correlation times as returned by ``_correlation_times``.
    absolute : bool
        Whether ``tau`` is in s.
    axis : int
        Index of the principal axis.

    Returns
    -------
    str
        The diffusion constant and correlation time of the axis, or the relative correlation time if it is not set.
    """
    if absolute:
        return f"D = {1e-9/(6*tau[axis]):.3f}e9 1/s, tau_c = {1e12*tau[axis]:.2f} ps"

    return f"relative tau_c = {tau[axis]:.3f} (Perrin)"


def _outline_trace(
    semi_axes: np.ndarray,
    axes: np.ndarray,
    centre: np.ndarray,
    colour: str,
) -> go.Scatter3d:
    """
    Make the trace of the three principal sections of an ellipsoid, which show its orientation when it rotates.

    Parameters
    ----------
    semi_axes : ndarray
        Semi-axes of the ellipsoid in Å.
    axes : ndarray
        Unit vectors of the principal axes as the columns of a 3x3 array, in the order of ``semi_axes``.
    centre : ndarray
        Centre of the ellipsoid in Å.
    colour : str
        Colour of the lines.

    Returns
    -------
    plotly.graph_objects.Scatter3d
        One closed ellipse in each plane that contains two of the principal axes, separated by gaps.
    """
    import plotly.graph_objects as go

    angle = np.linspace(0, 2*np.pi, OUTLINE_POINTS)
    points = []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        points += list(np.round(centre + np.outer(np.cos(angle), semi_axes[i]*axes[:, i])
                                + np.outer(np.sin(angle), semi_axes[j]*axes[:, j]), 4)) + [np.full(3, np.nan)]
    points = np.array(points)

    return go.Scatter3d(x=points[:, 0], y=points[:, 1], z=points[:, 2], mode="lines",
                        line=dict(color=colour, width=OUTLINE_WIDTH), hoverinfo="skip")


def _rotation_traces(
    molecule: Molecule | None,
    tau_c: float | np.ndarray | None,
    correlation: bool,
) -> list:
    """
    Make the traces of an ellipsoid that describes the rotational diffusion of a molecule.

    Parameters
    ----------
    molecule : Molecule or None
        Molecule that defines the shape and the principal axes of the rotational diffusion.
    tau_c : float or ndarray or None
        Rank-2 correlation times of the spin system, as in ``SpinSystem.relaxation.tau_c``. Isotropic rotational
        diffusion is drawn as a sphere. If None, the Perrin theory of the ellipsoid of the molecule is used.
    correlation : bool
        If False, the hydrodynamic ellipsoid, whose semi-axes are those of ``Molecule.semi_axes``. If True, the
        ellipsoid of the correlation times, whose semi-axes are proportional to the correlation times of the
        rotation about the principal axes, scaled to the volume of the hydrodynamic ellipsoid.

    Returns
    -------
    list
        The mesh of the ellipsoid and the trace of its three principal sections. The hover text of the mesh lists the
        semi-axes with the diffusion constants and correlation times of the principal axes, which are numbered from the
        longest. Empty without a molecule.
    """
    import plotly.graph_objects as go

    if molecule is None:
        return []

    # Isotropic rotational diffusion is drawn as the sphere of equal volume, and anisotropic as an ellipsoid.
    iso = tau_c is not None and np.ndim(tau_c) == 0
    tau, absolute = _correlation_times(molecule, tau_c)
    if iso:
        semi_axes, axes = np.full(3, molecule.hydrodynamic_radius), np.eye(3)
    elif correlation:
        semi_axes, axes = molecule.hydrodynamic_radius*tau/np.exp(np.log(tau).mean()), molecule.principal_axes
    else:
        semi_axes, axes = molecule.semi_axes, molecule.principal_axes
    colour = CORRELATION_COLOUR if correlation else ELLIPSOID_COLOUR
    centre = molecule.centroid

    # Draw the surface of the ellipsoid with its principal sections.
    vertices, triangles = _ellipsoid_surface(semi_axes, axes, centre)
    vertices = np.round(vertices, 4)
    name = "Correlation-time ellipsoid" if correlation else "Hydrodynamic ellipsoid"
    if iso:
        label = f"Hydrodynamic sphere<br>radius: {semi_axes[0]:.3f} Å<br>{_tau_label(tau, absolute, 0)}"
    else:
        label = name + "".join(f"<br>axis {axis + 1}: semi-axis {semi_axes[axis]:.3f} Å, {_tau_label(tau, absolute, axis)}"
                               for axis in range(3))
    traces = [
        go.Mesh3d(x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2], i=triangles[:, 0], j=triangles[:, 1],
                  k=triangles[:, 2], color=colour, opacity=ELLIPSOID_OPACITY, hovertext=label, hoverinfo="text"),
        _outline_trace(semi_axes, axes, centre, colour),
    ]

    return traces


def _grid_traces(
    lower: np.ndarray,
    upper: np.ndarray,
) -> list:
    """
    Make the traces of a coordinate grid on three faces of a box.

    Parameters
    ----------
    lower : ndarray
        Lower corner of the box in Å.
    upper : ndarray
        Upper corner of the box in Å.

    Returns
    -------
    list
        Plotly trace of the grid lines on the faces at the lower end of each axis, and trace of the tick labels and
        axis names.
    """
    import plotly.graph_objects as go

    # Use a whole number of Å between the grid lines.
    step = max(1, int(np.ceil((upper - lower).max() / GRID_INTERVALS)))
    # Adding zero turns a negative zero into a positive one, which would otherwise be labelled "-0".
    ticks = [step*np.arange(np.ceil(low / step), np.floor(high / step) + 1) + 0.0 for low, high in zip(lower, upper)]

    # The lines run at the ticks and along the edges of the box.
    positions = [np.concatenate([[low], tick, [high]]) for low, tick, high in zip(lower, ticks, upper)]

    # Draw the lines of both directions on each face, separating the segments with gaps.
    segments = []
    for normal in range(3):
        u, v = [axis for axis in range(3) if axis != normal]
        for across, along in [(u, v), (v, u)]:
            for position in positions[across]:
                start = lower.copy()
                start[across] = position
                end = start.copy()
                end[along] = upper[along]
                segments += [start, end, np.full(3, np.nan)]
    segments = np.array(segments)

    # Label the x and y axes along the front edges of the floor, and the z axis along a side edge.
    points, labels = [], []
    for axis, (name, side) in enumerate(zip("xyz", [1, 0, 0])):
        edge = lower.copy()
        edge[side] = upper[side]
        for position, offset, label in ([(tick, TICK_OFFSET, f"{tick:g}") for tick in ticks[axis]]
                                        + [((lower[axis] + upper[axis]) / 2, TITLE_OFFSET, f"{name} (Å)")]):
            point = edge.copy()
            point[axis] = position
            point[side] += offset
            points.append(point)
            labels.append(label)
    points = np.array(points)

    return [
        go.Scatter3d(x=segments[:, 0], y=segments[:, 1], z=segments[:, 2], mode="lines",
                     line=dict(color=GRID_COLOUR, width=1), hoverinfo="skip"),
        go.Scatter3d(x=points[:, 0], y=points[:, 1], z=points[:, 2], mode="text", text=labels,
                     textfont=dict(color=GRID_LABEL_COLOUR, size=11), hoverinfo="skip"),
    ]


def _add_layer(
    figure: go.Figure,
    layer: str,
    traces: list,
    visible: bool=False,
):
    """
    Add the traces of a layer to a figure as one legend entry, hidden unless ``visible`` is True.

    Parameters
    ----------
    figure : plotly.graph_objects.Figure
        Figure to which the traces are added.
    layer : str
        Key of the layer in ``LAYER_NAMES``.
    traces : list
        Plotly traces of the layer.
    visible : bool, default=False
        Whether the layer is shown when the figure opens.
    """
    # Group the traces, so that they are switched together.
    for index, trace in enumerate(traces):
        trace.update(name=LAYER_NAMES[layer], legendgroup=layer, showlegend=index == 0,
                     visible=True if visible else "legendonly")
        figure.add_trace(trace)


def _trace_limits(
    figure: go.Figure,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Find the corners of the smallest box that contains all traces of a figure.

    Parameters
    ----------
    figure : plotly.graph_objects.Figure
        Three-dimensional figure.

    Returns
    -------
    lower : ndarray
        Lower corner of the box.
    upper : ndarray
        Upper corner of the box.
    """
    # Hidden traces are included, and the gaps between line segments are ignored.
    points = np.concatenate([np.array([trace.x, trace.y, trace.z], dtype=float) for trace in figure.data], axis=1)

    return np.nanmin(points, axis=1), np.nanmax(points, axis=1)


def plot_spin_system(
    spin_system: SpinSystem,
    molecule: Molecule | None=None,
    isotropic: bool=False,
    shielding_scale: float | None=None,
    efg_scale: float | None=None,
) -> go.Figure:
    """
    Plot a spin system and its interactions as an interactive three-dimensional figure.

    The figure requires Plotly. It opens with the molecule: the bonds, the spins and the other atoms. It has one
    layer for each interaction that is defined in the spin system and one for the coordinate grid, which is shown at
    first. The layers are shown and hidden by clicking their names in the legend. Values are shown by hovering over an
    object.

    - ``'shielding'``: symmetric part of each shielding tensor, by default without its isotropic part. The distance
      of the surface from the nucleus in the direction ``n`` is proportional to ``|n.A.n|``. Red marks directions
      that are more shielded and blue directions that are less shielded than the average (than zero if
      ``isotropic`` is True).
    - ``'efg'``: electric field gradient of each quadrupolar nucleus, drawn in the same way (orange positive,
      purple negative).
    - ``'couplings'``: dotted lines between the pairs of spins. Hovering over a line shows the distance, the J
      coupling and the dipolar coupling of the pair.
    - ``'solid'``: van der Waals solid of the molecule, the union of the spheres of the atoms with their van der Waals
      radii, drawn translucent in the colours of the elements.
    - ``'ellipsoid'``: hydrodynamic ellipsoid of the rotational diffusion, with the semi-axes
      ``Molecule.semi_axes`` along ``Molecule.principal_axes``, centred at the centroid of the van der Waals solid. If
      ``spin_system.relaxation.tau_c`` is isotropic, it is the sphere of ``Molecule.hydrodynamic_radius``. Its three
      principal sections are drawn as lines, which make its orientation easy to follow when the figure is rotated.
    - ``'correlation'``: ellipsoid of the rank-2 correlation times ``tau_c = 1/(6D)`` of the rotation about the
      principal axes, along the same axes. Its semi-axes are proportional to the correlation times and scaled to the
      volume of the hydrodynamic ellipsoid, so it is shortest along the axis of the fastest rotation, which is
      the direction in which the molecule is longest. The correlation times are those of
      ``spin_system.relaxation.tau_c`` if set, otherwise the ratios of the Perrin theory (stick boundary conditions) of
      the molecule, which do not depend on temperature and viscosity, so that this layer and the previous one need no
      relaxation calculation. Hovering over either ellipsoid lists, for the three principal axes
      numbered from the longest, the semi-axis and the diffusion constant and correlation time, or the correlation
      time relative to the longest one if ``tau_c`` is not set.
    - ``'grid'``: coordinate grid in Å.

    The layers ``'solid'``, ``'ellipsoid'`` and ``'correlation'`` describe the molecule as a whole, not the spin
    system, so they need a molecule and are left out if there is none. The molecule is ``molecule`` if given, else
    ``spin_system.relaxation.molecule``. It also supplies the bonds and the faded atoms outside the spin system. A
    spin system that is only part of a molecule therefore needs to be plotted together with its molecule.

    The sizes of the atoms are proportional to their Bondi van der Waals radii.

    The surfaces of one tensor layer share their scale, so their sizes can be compared with each other, but not with
    the surfaces of the other layer.

    This function requires ``spin_system.xyz``. The magnetic field does not need to be set.

    Parameters
    ----------
    spin_system : SpinSystem
        Spin system to be plotted.
    molecule : Molecule, default=None
        Parent molecule in the same coordinate frame as the spin system. By default ``spin_system.relaxation.molecule``
        is used. Its other atoms are drawn faded and the bonds are taken from it, which is useful when the spin
        system does not contain all atoms. It is required for the layers of the molecule.
    isotropic : bool, default=False
        Whether the isotropic part of the shielding is included in the shielding surfaces.
    shielding_scale : float, default=None
        Length in Å that corresponds to 1 ppm. By default the largest shielding surface has a radius of 0.8 Å.
        Increase the scale to see small anisotropies, such as those of protons.
    efg_scale : float, default=None
        Length in Å that corresponds to a field gradient of 1 atomic unit. By default the largest EFG surface has
        a radius of 0.8 Å.

    Returns
    -------
    figure : plotly.graph_objects.Figure
        Figure of the spin system. Show it with ``figure.show()`` or save it with ``figure.write_html()``.

    Raises
    ------
    ValueError
        Raised if the coordinates of the spin system have not been set.
    """
    import plotly.graph_objects as go

    # The positions of the spins are needed for every part of the figure.
    require(spin_system, "xyz", "plotting the spin system")

    # The molecule of the layers that describe the whole molecule, and the correlation times of its rotation.
    if molecule is None:
        molecule = spin_system.relaxation.molecule
    tau_c = spin_system.relaxation.tau_c

    # Make the traces of each layer.
    layers = {
        "shielding": _shielding_traces(spin_system, isotropic, shielding_scale),
        "efg": _efg_traces(spin_system, efg_scale),
        "couplings": _coupling_traces(spin_system),
        "solid": _solid_traces(molecule),
        "ellipsoid": _rotation_traces(molecule, tau_c, correlation=False),
        "correlation": _rotation_traces(molecule, tau_c, correlation=True),
    }

    # The structure is always visible, the layers are switched on in the legend.
    figure = go.Figure(_structure_traces(spin_system, molecule))
    for layer, traces in layers.items():
        _add_layer(figure, layer, traces)

    # Put the grid around all objects, including those of the hidden layers.
    lower, upper = _trace_limits(figure)
    _add_layer(figure, "grid", _grid_traces(lower - FRAME_MARGIN, upper + FRAME_MARGIN), visible=True)

    # Explicit ranges are needed, because automatic ones collapse for a planar molecule when no surface is visible.
    lower, upper = _trace_limits(figure)
    ratio = (upper - lower) / np.prod(upper - lower)**(1/3)

    # Equal axis scales and an orthographic view keep the shapes and angles true. The axes of Plotly stay hidden.
    figure.update_layout(
        scene=dict(
            aspectmode="manual",
            aspectratio=dict(zip("xyz", ratio)),
            xaxis=dict(visible=False, range=[lower[0], upper[0]]),
            yaxis=dict(visible=False, range=[lower[1], upper[1]]),
            zaxis=dict(visible=False, range=[lower[2], upper[2]]),
            camera=dict(projection=dict(type="orthographic")),
        ),
        legend=dict(itemsizing="constant"),
        margin=dict(l=0, r=0, t=30, b=0),
        width=WIDTH,
        height=600,
    )

    return figure
