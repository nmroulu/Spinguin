"""
Tests for the optional visualisation.
"""

import importlib.util
import os
import tempfile
import unittest
import warnings

import numpy as np

import spinguin as sg
from spinguin._core._relaxation import Perrin_factors
from spinguin.visualisation._plot_spin_system import (
    _bond_pairs, _clip_sphere, _ellipsoid_surface, _sphere_grid, _tensor_surface)
from spinguin.visualisation._plot_vector import FRAME_RATE, SLIDER_STEPS, TRAIL_POINTS
from spinguin.visualisation._vector import _cone_mesh, _trail

@unittest.skipUnless(importlib.util.find_spec("plotly"), "Plotly is not installed")
class TestVisualisation(unittest.TestCase):
    """
    Test the spin-system figure.
    """

    def _spin_system(self) -> sg.SpinSystem:
        """
        Create an acetonitrile spin system with shielding tensors, a field gradient and J couplings.

        Returns
        -------
        SpinSystem
            Spin system of the methyl carbon, nitrile carbon, nitrogen and three protons.
        """
        # Set the global parameters.
        sg.parameters.default()

        # Make the spin system with its coordinates (in Å).
        ss = sg.SpinSystem(["13C", "13C", "14N", "1H", "1H", "1H"])
        ss.xyz = [
            [0.000,  0.000,  0.008],
            [0.000,  0.000,  1.458],
            [0.000,  0.000,  2.607],
            [1.025,  0.000, -0.366],
            [-0.512,  0.887, -0.366],
            [-0.512, -0.887, -0.366],
        ]

        # Define one anisotropic shielding tensor (in ppm).
        shielding = np.zeros((6, 3, 3))
        shielding[2] = np.diag([-207.4, -207.4, 310.9])
        ss.shielding = shielding

        # Define the axial field gradient of 14N (in a.u.).
        efg = np.zeros((6, 3, 3))
        efg[2] = np.diag([0.4917, 0.4917, -0.9834])
        ss.efg = efg

        # Define one J coupling (in Hz).
        J = np.zeros((6, 6))
        J[3, 0] = 136.27
        ss.J_couplings = J

        return ss

    def test_tensor_surface(self):
        """
        Test that the surface radius in each direction is the scaled magnitude of n.A.n.
        """
        # Build the surface of a traceless axial tensor.
        tensor = np.diag([-1.0, -1.0, 2.0])
        centre = np.array([1.0, 2.0, 3.0])
        vertices, triangles, values = _tensor_surface(tensor, centre, 0.5)

        # Recover the directions and compare the radii and values with the analytical ones.
        radii = np.linalg.norm(vertices - centre, axis=1)
        self.assertTrue(np.allclose(radii, 0.5*np.abs(values)))
        self.assertTrue(np.isclose(values.max(), 2) and np.isclose(values.min(), -1, atol=1e-2))
        self.assertTrue(np.allclose(vertices[0], centre + [0, 0, 1]))
        self.assertTrue(triangles.max() == len(vertices) - 1)

    def test_bond_pairs(self):
        """
        Test that only the five covalent bonds of acetonitrile are found.
        """
        ss = self._spin_system()
        elements = np.array(["C", "C", "N", "H", "H", "H"])
        bonds = {tuple(sorted(pair)) for pair in _bond_pairs(elements, ss.xyz)}
        self.assertEqual(bonds, {(0, 1), (1, 2), (0, 3), (0, 4), (0, 5)})

    def _layers(self, figure) -> dict:
        """
        Group the traces of a figure by their layer.

        Parameters
        ----------
        figure : plotly.graph_objects.Figure
            Figure of a spin system.

        Returns
        -------
        dict
            Traces of each layer, keyed by the legend group.
        """
        layers = {}
        for trace in figure.data:
            if trace.legendgroup:
                layers.setdefault(trace.legendgroup, []).append(trace)

        return layers

    def test_plot_spin_system(self):
        """
        Test the layers of the figure, their visibility and the quadrupolar coupling constant.
        """
        ss = self._spin_system()
        layers = self._layers(sg.visualisation.plot_spin_system(ss))

        # One surface per tensor, one line per pair of spins and the two traces of the grid. The layers of the molecule
        # are not drawn without a molecule, even though the spin system has coordinates.
        counts = {k: len(v) for k, v in layers.items()}
        self.assertEqual(counts, {"shielding": 1, "efg": 1, "couplings": 15, "grid": 2})

        # With a molecule, the solid has one surface per atom, and the ellipsoids a surface and an outline.
        figure = sg.visualisation.plot_spin_system(ss, molecule=sg.Molecule(ss.isotopes, ss.xyz))
        layers = self._layers(figure)
        counts = {k: len(v) for k, v in layers.items()}
        self.assertEqual(counts, {"shielding": 1, "efg": 1, "couplings": 15, "solid": 6, "ellipsoid": 2,
                                  "correlation": 2, "grid": 2})

        # Every layer is hidden at first, except the grid, and has one legend entry.
        for layer, traces in layers.items():
            expected = True if layer == "grid" else "legendonly"
            self.assertTrue(all(trace.visible == expected for trace in traces))
            self.assertEqual(sum(trace.showlegend for trace in traces), 1)

        # The structure is visible.
        structure = [trace for trace in figure.data if not trace.legendgroup]
        self.assertEqual([trace.name for trace in structure], ["Bonds", "Spins"])
        self.assertTrue(all(trace.visible in (None, True) for trace in structure))

        # The field gradient corresponds to the computed coupling constant of -4.72 MHz.
        self.assertIn("C_Q: -4.7", layers["efg"][0].hovertext)

        # The molecule of the relaxation is used when none is given.
        ss.relaxation.molecule = sg.Molecule(ss.isotopes, ss.xyz)
        self.assertIn("solid", self._layers(sg.visualisation.plot_spin_system(ss)))

    def test_ellipsoid_surface(self):
        """
        Test that the vertices of an ellipsoid obey its equation in the frame of the principal axes.
        """
        # Rotate the principal axes about z and move the centre.
        angle = 0.7
        axes = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
        semi_axes = np.array([3.0, 2.0, 1.0])
        centre = np.array([1.0, -2.0, 0.5])
        vertices, triangles = _ellipsoid_surface(semi_axes, axes, centre)

        # Express the vertices in the principal frame and check the equation of the ellipsoid.
        principal = (vertices - centre) @ axes
        self.assertTrue(np.allclose(np.sum((principal / semi_axes)**2, axis=1), 1))
        self.assertEqual(triangles.max(), len(vertices) - 1)

        # The poles of the grid lie on the third principal axis.
        self.assertTrue(np.allclose(vertices[0], centre + semi_axes[2]*axes[:, 2]))

    def test_van_der_waals_solid(self):
        """
        Test that the solid consists of the outer parts of the atomic spheres, cut exactly at the intersections.
        """
        ss = self._spin_system()
        figure = sg.visualisation.plot_spin_system(ss, molecule=sg.Molecule(ss.isotopes, ss.xyz))
        traces = self._layers(figure)["solid"]

        # Every vertex lies on its sphere and outside the other spheres, and so do the centres of the triangles up to
        # the sagitta of the mesh, so that no part of a sphere reaches into its neighbours.
        radii = np.array([1.70, 1.70, 1.55, 1.20, 1.20, 1.20])
        full = 2*24*48
        for atom, trace in enumerate(traces):
            vertices = np.array([trace.x, trace.y, trace.z]).T
            self.assertTrue(np.allclose(np.linalg.norm(vertices - ss.xyz[atom], axis=1), radii[atom], atol=1e-3))
            triangle_centres = vertices[np.array([trace.i, trace.j, trace.k]).T].mean(axis=1)
            for other in set(range(6)) - {atom}:
                self.assertTrue(np.all(np.linalg.norm(vertices - ss.xyz[other], axis=1) >= radii[other] - 1e-3))
                self.assertTrue(np.all(np.linalg.norm(triangle_centres - ss.xyz[other], axis=1) >= radii[other] - 5e-3))

            # Each sphere has fewer triangles than a full sphere, because its neighbours overlap it.
            self.assertLess(len(trace.i), full)

    def test_clip_sphere(self):
        """
        Test the clipping of a sphere at a second sphere and the case without a second sphere.
        """
        n, triangles = _sphere_grid(25, 48)
        centre, other = np.zeros(3), np.array([0.0, 0.0, 2.0])

        # The part of the unit sphere inside the sphere of radius 1.5 at z = 2 is cut away. The new vertices lie on
        # both spheres, and no vertex is inside the other sphere.
        vertices, kept = _clip_sphere(n, triangles, centre, 1.0, other[np.newaxis], np.array([1.5]))
        used = np.unique(kept)
        self.assertTrue(np.allclose(np.linalg.norm(vertices[used], axis=1), 1.0))
        self.assertTrue(np.all(np.linalg.norm(vertices[used] - other, axis=1) >= 1.5 - 1e-9))
        new = used[used >= len(n)]
        self.assertGreater(len(new), 40)
        self.assertTrue(np.allclose(np.linalg.norm(vertices[new] - other, axis=1), 1.5, atol=1e-9))

        # The cut is the circle of the two spheres at z = (1 + 4 - 2.25)/4, and the cap towards the other sphere is gone.
        self.assertTrue(np.allclose(vertices[new, 2], (1.0 + 4.0 - 2.25) / 4.0, atol=1e-9))
        self.assertLess(vertices[used, 2].max(), (1.0 + 4.0 - 2.25) / 4.0 + 1e-9)

        # Without another sphere nothing is cut, and the triangles are unchanged.
        vertices, kept = _clip_sphere(n, triangles, centre, 1.0, np.zeros((0, 3)), np.zeros(0))
        self.assertEqual(len(kept), len(triangles))
        self.assertEqual(len(vertices), len(n))

    def _diffusion_system(self, model: str) -> sg.SpinSystem:
        """
        Create the acetonitrile spin system with a molecule and correlation times.

        Parameters
        ----------
        model : {'iso', 'aniso'}
            Rotational diffusion model of ``auto_tau_c``.

        Returns
        -------
        SpinSystem
            Spin system with ``relaxation.molecule`` and ``relaxation.tau_c`` set.
        """
        ss = self._spin_system()
        sg.parameters.temperature = 298
        ss.relaxation.molecule = sg.Molecule(ss.isotopes, ss.xyz)
        ss.relaxation.auto_tau_c(0.00037, model=model)

        return ss

    def _principal(self, trace, molecule) -> np.ndarray:
        """
        Express the points of a trace relative to the centroid in the principal frame of a molecule.

        Parameters
        ----------
        trace : plotly trace
            Trace with the coordinates x, y and z.
        molecule : Molecule
            Molecule that defines the frame.

        Returns
        -------
        ndarray
            Coordinates along the principal axes in Å, with NaN for the gaps between lines.
        """
        return (np.array([trace.x, trace.y, trace.z], dtype=float).T - molecule.centroid) @ molecule.principal_axes

    def test_rotational_diffusion_anisotropic(self):
        """
        Test the hydrodynamic ellipsoid, the ellipsoid of the correlation times and their outlines.
        """
        ss = self._diffusion_system("aniso")
        molecule = ss.relaxation.molecule
        layers = self._layers(sg.visualisation.plot_spin_system(ss))
        tau_c = ss.relaxation.tau_c

        # Both layers have a surface and an outline, and are hidden at first.
        for layer in ("ellipsoid", "correlation"):
            self.assertEqual(len(layers[layer]), 2)
            self.assertTrue(all(t.visible == "legendonly" for t in layers[layer]))

        # The surface of the hydrodynamic ellipsoid has the semi-axes of the molecule along its principal axes.
        principal = self._principal(layers["ellipsoid"][0], molecule)
        self.assertTrue(np.allclose(np.sum((principal / molecule.semi_axes)**2, axis=1), 1, atol=1e-3))

        # The semi-axes of the correlation-time ellipsoid are proportional to the correlation times, with the volume
        # of the hydrodynamic ellipsoid. The axis of the fastest rotation, the long axis, is the shortest.
        principal = np.abs(self._principal(layers["correlation"][0], molecule))
        semi_axes = principal.max(axis=0)
        self.assertTrue(np.allclose(semi_axes / semi_axes.max(), tau_c / tau_c.max(), atol=1e-2))
        self.assertTrue(np.isclose(np.prod(semi_axes), molecule.hydrodynamic_radius**3, rtol=2e-2))
        self.assertEqual(np.argmin(semi_axes), 0)

        # The outline holds three closed principal sections, each on the surface and in a principal plane.
        for layer, expected in (("ellipsoid", molecule.semi_axes), ("correlation", semi_axes)):
            principal = self._principal(layers[layer][1], molecule)
            sections = np.split(principal, np.where(np.isnan(principal[:, 0]))[0])
            sections = [s[~np.isnan(s[:, 0])] for s in sections if np.any(~np.isnan(s[:, 0]))]
            self.assertEqual(len(sections), 3)
            for section, flat in zip(sections, (2, 0, 1)):
                self.assertTrue(np.allclose(section[:, flat], 0, atol=1e-3))
                self.assertTrue(np.allclose(np.sum((section / expected)**2, axis=1), 1, atol=2e-2))
                self.assertTrue(np.allclose(section[0], section[-1], atol=1e-3))

        # The hover text of the surface lists D = 1/(6 tau_c) and tau_c of the three axes, and no axis lines are drawn.
        hover = layers["ellipsoid"][0].hovertext
        for index in range(3):
            self.assertIn(f"axis {index + 1}: semi-axis {molecule.semi_axes[index]:.3f} Å", hover)
            self.assertIn(f"D = {1 / (6*tau_c[index]) / 1e9:.3f}e9 1/s", hover)
            self.assertIn(f"tau_c = {tau_c[index]*1e12:.2f} ps", hover)
        self.assertFalse(any(getattr(t, "mode", None) == "lines+text" for t in layers["ellipsoid"] + layers["correlation"]))

    def test_rotational_diffusion_without_correlation_times(self):
        """
        Test that the layers of the molecule need no relaxation calculation and use the Perrin ratios.
        """
        ss = self._spin_system()
        molecule = sg.Molecule(ss.isotopes, ss.xyz)
        self.assertIsNone(ss.relaxation.tau_c)
        layers = self._layers(sg.visualisation.plot_spin_system(ss, molecule=molecule))

        # The ratios of the correlation times follow from the Perrin factors of the semi-axes of the molecule, so that
        # the long axis of this prolate molecule rotates fastest.
        factors = Perrin_factors(*molecule.semi_axes)
        semi_axes = np.abs(self._principal(layers["correlation"][0], molecule)).max(axis=0)
        self.assertTrue(np.allclose(semi_axes / semi_axes.max(), factors / factors.max(), atol=1e-2))
        self.assertEqual(np.argmin(semi_axes), 0)

        # The hover text reports relative correlation times, because the absolute ones need a temperature and viscosity.
        hover = layers["correlation"][0].hovertext
        self.assertIn(f"axis {np.argmax(factors) + 1}: semi-axis", hover)
        self.assertIn("relative tau_c = 1.000", hover)
        self.assertNotIn(" ps", hover)

        # The correlation times of the spin system are not set by the figure.
        self.assertIsNone(ss.relaxation.tau_c)

    def test_rotational_diffusion_isotropic_and_missing(self):
        """
        Test the spheres of isotropic rotational diffusion and the cases where the layers are not drawn.
        """
        # Isotropic correlation time: the sphere of the hydrodynamic radius with three outlines in the axes of the frame
        # of the figure, and no axes, for both layers.
        ss = self._diffusion_system("iso")
        molecule = ss.relaxation.molecule
        layers = self._layers(sg.visualisation.plot_spin_system(ss))
        for layer in ("ellipsoid", "correlation"):
            self.assertEqual(len(layers[layer]), 2)
            for trace in layers[layer]:
                points = np.array([trace.x, trace.y, trace.z], dtype=float).T
                points = points[~np.isnan(points[:, 0])]
                distances = np.linalg.norm(points - molecule.centroid, axis=1)
                self.assertTrue(np.allclose(distances, molecule.hydrodynamic_radius, atol=1e-3))
        outline = np.array([layers["ellipsoid"][1].x, layers["ellipsoid"][1].y, layers["ellipsoid"][1].z]).T
        sections = np.split(outline, np.where(np.isnan(outline[:, 0]))[0])
        sections = [s[~np.isnan(s[:, 0])] for s in sections if np.any(~np.isnan(s[:, 0]))]
        for section, flat in zip(sections, (2, 0, 1)):
            self.assertTrue(np.allclose(section[:, flat], molecule.centroid[flat], atol=1e-3))

        # Without any molecule, no layer of the molecule is drawn, even if the correlation time is set.
        ss = self._spin_system()
        ss.relaxation.tau_c = 50e-12
        layers = self._layers(sg.visualisation.plot_spin_system(ss))
        self.assertFalse({"solid", "ellipsoid", "correlation"} & set(layers))

    def test_grid_and_sizes(self):
        """
        Test the coordinate grid and the sizes of the atoms.
        """
        figure = sg.visualisation.plot_spin_system(self._spin_system())

        # The grid names the three axes, and the axes of Plotly are hidden.
        grid_labels = [t.text for t in figure.data if t.legendgroup == "grid" and t.text is not None][0]
        self.assertTrue({"x (Å)", "y (Å)", "z (Å)", "0"} <= set(grid_labels))
        self.assertFalse(figure.layout.scene.xaxis.visible)

        # The marker sizes follow the Bondi radii of C, N and H.
        sizes = np.array([t for t in figure.data if t.name == "Spins"][0].marker.size)
        self.assertTrue(np.allclose(sizes / sizes[0], np.array([1.70, 1.70, 1.55, 1.20, 1.20, 1.20]) / 1.70))

    def test_planar_frame(self):
        """
        Test that a planar molecule gets finite axis ranges with equal scales.
        """
        # Place two protons and a nitrogen in the yz-plane.
        sg.parameters.default()
        ss = sg.SpinSystem(["1H", "1H", "14N"])
        ss.xyz = [[0, 2, 1], [0, -2, 1], [0, 0, -1]]
        scene = sg.visualisation.plot_spin_system(ss).layout.scene

        # The ratio of the axis lengths equals the ratio of the ranges, and no range vanishes.
        extent = np.array([np.diff(axis.range)[0] for axis in [scene.xaxis, scene.yaxis, scene.zaxis]])
        ratio = np.array([scene.aspectratio.x, scene.aspectratio.y, scene.aspectratio.z])
        self.assertTrue(np.all(extent >= 1))
        self.assertTrue(np.allclose(extent / ratio, extent[0] / ratio[0]))

    def test_coupling_lines(self):
        """
        Test that the couplings are dotted lines without written values and that hovering describes the pair.
        """
        figure = sg.visualisation.plot_spin_system(self._spin_system())
        traces = [t for t in figure.data if t.legendgroup == "couplings"]
        for trace in traces:
            self.assertEqual((trace.mode, trace.line.dash, trace.text), ("lines", "dash", None))

        # The first line joins the two carbons.
        for entry in ["Spins 0-1 (13C, 13C)", "distance: 1.450 Å", "J coupling: 0.00 Hz", "dipolar coupling: "]:
            self.assertIn(entry, traces[0].hovertext[0])

    def test_molecule(self):
        """
        Test that the atoms of the parent molecule outside the spin system are added to the figure.
        """
        # Take a subsystem and give the whole molecule as the parent.
        ss = self._spin_system()
        molecule = sg.Molecule(ss.isotopes, ss.xyz)
        figure = sg.visualisation.plot_spin_system(ss.subsystem([2, 3]), molecule=molecule)

        # The four atoms outside the subsystem are drawn, faded but with the same sizes as the spins.
        others = [trace for trace in figure.data if trace.name == "Other atoms"][0]
        spins = [trace for trace in figure.data if trace.name == "Spins"][0]
        self.assertEqual(len(others.x), 4)
        self.assertLess(others.opacity, 1)
        # The last atom of both traces is a proton.
        self.assertEqual(others.marker.size[-1], spins.marker.size[-1])


class TestVectorComponents(unittest.TestCase):
    """
    Test the parts of the vector plots that need neither Plotly nor Matplotlib.
    """

    def test_pulse(self):
        """
        Test that a pulse about y turns the vector of one spin from z towards x.
        """
        sg.parameters.default()
        ss = sg.SpinSystem(["1H"])
        ss.basis.build()

        # Apply pulses of increasing angle to the z state.
        rho = sg.state(ss, "I(z, 0)")
        angles = np.array([0, 30, 90, 180])
        states = [sg.pulse(ss, "I(y, 0)", angle) @ rho for angle in angles]

        operators = ["I(x, 0)", "I(y, 0)", "I(z, 0)"]
        components = sg.visualisation.vector_components(ss, states, operators, quantity="amplitude")
        radians = np.deg2rad(angles)
        expected = np.column_stack([np.sin(radians), np.zeros(4), np.cos(radians)])
        self.assertTrue(np.allclose(components, expected))

        # The expectation values are the amplitudes times Tr(O^dagger O) = 1/2 and agree with measure.
        expectations = sg.visualisation.vector_components(ss, states, operators)
        self.assertTrue(np.allclose(expectations, expected/2))
        measured = [[sg.measure(ss, rho, operator).real for operator in operators] for rho in states]
        self.assertTrue(np.allclose(expectations, measured))
        with self.assertRaises(ValueError):
            sg.visualisation.vector_components(ss, states, operators, quantity="length")

    def test_operator_states(self):
        """
        Test that the components are the coefficients of the operators for any size of the spin system.
        """
        sg.parameters.default()
        for isotopes in [["1H", "13C"], ["1H", "13C", "1H"]]:
            ss = sg.SpinSystem(isotopes)
            ss.basis.max_spin_order = len(isotopes)
            ss.basis.build()

            # Make two operators that are sums of operator strings and mix them with known coefficients.
            A_1 = sg.state(ss, "I(x, 0) * I(x, 1)") + sg.state(ss, "I(y, 0) * I(y, 1)")
            A_2 = (sg.state(ss, "I(z, 0)") - sg.state(ss, "I(z, 1)"))/2
            rho = 0.3*A_1 - 0.7*A_2

            components = sg.visualisation.vector_components(ss, [rho], [A_1, A_2, "I(z, 0)"], quantity="amplitude")
            self.assertTrue(np.allclose(components, [[0.3, -0.7, -0.35]]))

    def test_trail(self):
        """
        Test the points and the fading of the trail with and without a length.
        """
        values = np.arange(10)*0.1

        # The whole history fades towards the first point.
        indices, opacities = _trail(values, 4, None)
        self.assertTrue(np.array_equal(indices, np.arange(5)))
        self.assertTrue(np.allclose(opacities, [0, 0.25, 0.5, 0.75, 1]))

        # A trail with a length vanishes at its oldest edge.
        indices, opacities = _trail(values, 7, 0.3)
        self.assertTrue(np.array_equal(indices, [4, 5, 6, 7]))
        self.assertTrue(np.allclose(opacities, [0, 1/3, 2/3, 1]))

        # Before the trail has its full length, its first point is still visible.
        indices, opacities = _trail(values, 1, 0.3)
        self.assertTrue(np.allclose(opacities, [2/3, 1]))

        # A trail of zero length is the current point.
        indices, opacities = _trail(values, 7, 0)
        self.assertTrue(np.array_equal(indices, [7]) and np.allclose(opacities, [1]))

        # Thinning keeps the last point, and a single point is fully visible.
        self.assertTrue(np.array_equal(_trail(values, 9, None, 4)[0], [0, 4, 8, 9]))
        self.assertTrue(np.allclose(_trail(values, 0, None)[1], [1]))

    def test_cone_mesh(self):
        """
        Test that the head of a short vector does not reach beyond the origin and that a zero vector has no head.
        """
        # A long vector: the apex is at its end and the base one head length below.
        vertices, triangles = _cone_mesh(np.array([0.0, 0.0, 1.0]), 0.2, 0.05)
        self.assertTrue(np.allclose(vertices[:2], [[0, 0, 1], [0, 0, 0.8]]))
        self.assertEqual(triangles.max(), len(vertices) - 1)

        # A vector shorter than the head: the base is at the origin.
        vertices, _ = _cone_mesh(np.array([0.0, 0.0, 0.1]), 0.2, 0.05)
        self.assertTrue(np.allclose(vertices[1], 0))
        self.assertTrue(np.allclose(np.hypot(vertices[2:, 0], vertices[2:, 1]), 0.025))

        # A vanishing vector gives a cone of zero size.
        vertices, _ = _cone_mesh(np.zeros(3), 0.2, 0.05)
        self.assertTrue(np.allclose(vertices, 0))


def _precession(npoints: int) -> np.ndarray:
    """
    Make the components of a vector that turns a quarter of a circle from x to y.

    Parameters
    ----------
    npoints : int
        Number of points.

    Returns
    -------
    ndarray
        Components of the vector, one row for each point.
    """
    angles = np.linspace(0, np.pi/2, npoints)
    return np.column_stack([np.cos(angles), np.sin(angles), np.zeros(npoints)])


@unittest.skipUnless(importlib.util.find_spec("plotly"), "Plotly is not installed")
class TestPlotVector(unittest.TestCase):
    """
    Test the interactive vector figure.
    """

    def test_slider_and_trail(self):
        """
        Test that a frame moves the vector to its point and that the trail grows up to it.
        """
        figure = sg.visualisation.plot_vector(_precession(4), values=[0, 1, 2, 3], xlabel="Time (s)", trail=1)
        self.assertEqual(len(figure.frames), 4)
        self.assertEqual(figure.layout.xaxis.title.text, "Time (s)")

        # The vector of the last frame points along y, and the shaft ends at the base of the head.
        trail, shaft, head = figure.frames[-1].data[:3]
        self.assertTrue(np.allclose([head.x[0], head.y[0], head.z[0]], [0, 1, 0]))
        self.assertTrue(np.allclose([shaft.x[1], shaft.y[1], shaft.z[1]], [head.x[1], head.y[1], head.z[1]]))

        # The trail has all points up to the current one, or only those within its length, and fades with their age.
        self.assertEqual(len(trail.x), 4)
        self.assertEqual(len(figure.frames[1].data[0].x), 2)
        self.assertTrue(np.allclose(trail.line.color, [0, 1/3, 2/3, 1]))
        figure = sg.visualisation.plot_vector(_precession(9), trail=0.5)
        self.assertTrue(np.allclose(figure.frames[-1].data[0].line.color, [0, 0.25, 0.5, 0.75, 1]))

        # By default the trail is a quarter of the plotted range.
        figure = sg.visualisation.plot_vector(_precession(9))
        self.assertTrue(np.allclose(figure.frames[-1].data[0].line.color, [0, 0.5, 1]))

    def test_axis_titles_name_the_quantity(self):
        """
        Test that the titles of the vertical axes give the quantity and its unit before the name of the vector.
        """
        figure = sg.visualisation.plot_vector(
            _precession(4),
            vector_names=["1H"],
            ylabel="⟨a<sub>k</sub>⟩ / M<sub>0</sub>",
        )
        titles = [axis.title.text for axis in figure.select_yaxes() if axis.title.text]
        self.assertEqual(titles, ["⟨a<sub>k</sub>⟩ / M<sub>0</sub> (1H)"])
        figure = sg.visualisation.plot_vector(_precession(4), vector_names=["1H"])
        self.assertEqual([axis.title.text for axis in figure.select_yaxes() if axis.title.text], ["1H"])

    def test_playing(self):
        """
        Test that the play button plays the series once, that the pause button stops it and that the duration sets the
        speed.
        """
        figure = sg.visualisation.plot_vector(_precession(100), duration=20)
        button = figure.layout.updatemenus[0]
        self.assertEqual((len(figure.layout.updatemenus), len(button.buttons)), (1, 2))
        self.assertEqual((button.buttons[0].label, button.buttons[1].label), ("▶", "⏸"))
        self.assertEqual(list(button.buttons[1].args[0]), [None])

        # All points are played once, 200 ms apart.
        series = list(button.buttons[0].args[0])
        self.assertEqual((len(figure.frames), len(series)), (100, 100))
        self.assertEqual((series[:2], series[-1]), (["0", "1"], "99"))
        self.assertEqual(button.buttons[0].args[1]["frame"]["duration"], 200)

        # A shorter duration uses fewer frames, so that the browser can keep up.
        figure = sg.visualisation.plot_vector(_precession(100), duration=2)
        self.assertEqual(len(figure.frames), 2*FRAME_RATE)
        self.assertEqual(figure.layout.updatemenus[0].buttons[0].args[1]["frame"]["duration"], round(1000/FRAME_RATE))
        self.assertEqual((figure.frames[0].name, figure.frames[-1].name), ("0", "99"))

    def test_long_series(self):
        """
        Test that long series are thinned for the slider and the trail but keep their first and last points.
        """
        npoints = 3*TRAIL_POINTS
        figure = sg.visualisation.plot_vector(_precession(npoints), duration=100, trail=1)
        self.assertEqual(len(figure.frames), SLIDER_STEPS)
        self.assertEqual((figure.frames[0].name, figure.frames[-1].name), ("0", str(npoints - 1)))
        trail = figure.frames[-1].data[0]
        self.assertLessEqual(len(trail.x), TRAIL_POINTS + 1)
        self.assertTrue(np.allclose([trail.x[0], trail.y[-1]], [1, 1]))

    def test_several_vectors(self):
        """
        Test that each vector has its own component plot and colour and that the components share legend entries.
        """
        vectors = [_precession(5), 0.5*_precession(5)[:, [1, 0, 2]]]
        figure = sg.visualisation.plot_vector(vectors, vector_names=["I", "S"])

        # The vertical axes of the two component plots name the vectors in their colours.
        self.assertEqual([figure.layout.yaxis.title.text, figure.layout.yaxis2.title.text], ["I", "S"])
        self.assertNotEqual(figure.layout.yaxis.title.font.color, figure.layout.yaxis2.title.font.color)

        # The legend of the sphere has only its axes, because the vectors are named by their plots.
        legend = [trace.name for trace in figure.data if trace.name and trace.showlegend is not False]
        self.assertEqual(legend, ["a<sub>1</sub>: r1", "a<sub>2</sub>: r2", "a<sub>3</sub>: r3"])

        # Three traces of each vector on the sphere and two on each component plot move.
        self.assertEqual(len(figure.frames[0].data), 10)
        heads = [trace for trace in figure.frames[-1].data if trace.type == "mesh3d"]
        self.assertTrue(np.allclose([heads[1].x[0], heads[1].y[0]], [0.5, 0]))
        self.assertNotEqual(heads[0].color, heads[1].color)

    def test_rotation_axis(self):
        """
        Test that the rotation axis is drawn only when it is given, with the length of the radius of the sphere.
        """
        names = [trace.name for trace in sg.visualisation.plot_vector(_precession(3)).data]
        self.assertNotIn("Rotation axis", names)

        figure = sg.visualisation.plot_vector(_precession(3), axis=[0, 0, 628.3])
        trace = [trace for trace in figure.data if trace.name == "Rotation axis"][0]
        self.assertTrue(np.allclose(trace.z, [0, 1]))


@unittest.skipUnless(importlib.util.find_spec("matplotlib"), "Matplotlib is not installed")
class TestSaveVectorMovie(unittest.TestCase):
    """
    Test the vector movie.
    """

    def test_gif(self):
        """
        Test that a movie of two vectors is written with the requested number of frames and size.
        """
        from PIL import Image

        vectors = [_precession(5), 0.5*_precession(5)]
        with tempfile.TemporaryDirectory() as folder:
            filename = os.path.join(folder, "movie.gif")
            sg.visualisation.save_vector_movie(vectors, filename, axis=[0, 0, 1], trail=0.5, duration=1, fps=4, dpi=40)
            with Image.open(filename) as movie:
                self.assertEqual(movie.n_frames, 4)
                # A loop count of zero repeats the GIF endlessly.
                self.assertEqual(movie.info["loop"], 0)
                # The movie is 11 inches wide, and its height follows from the two vectors and four legend entries.
                self.assertEqual(movie.size, (440, 191))


    def test_subscript_glyphs(self):
        """
        Test that subscript digits in the names and in the label of the values are drawn without missing glyphs.
        """
        with tempfile.TemporaryDirectory() as folder, warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with self.assertNoLogs("matplotlib", level="WARNING"):
                sg.visualisation.save_vector_movie(_precession(3), os.path.join(folder, "movie.gif"), xlabel="τ₁ (ms)",
                                                   names=["r₂", "r₃", "r₁"], vector_names=["S₀"], duration=0.5, fps=4,
                                                   dpi=40)
        self.assertEqual([str(item.message) for item in caught if "Glyph" in str(item.message)], [])

    def test_subscripts(self):
        """
        Test that the subscripts and superscripts of Plotly and Unicode subscript digits become mathtext.
        """
        from spinguin.visualisation._save_vector_movie import _to_mathtext

        self.assertEqual(_to_mathtext("I<sub>x</sub>"), r"I$\mathregular{_{x}}$")
        self.assertEqual(_to_mathtext("10<sup>3</sup><br>r₁₂"),
                         "10$\\mathregular{^{3}}$\nr$\\mathregular{_{12}}$")


@unittest.skipUnless(importlib.util.find_spec("matplotlib"), "Matplotlib is not installed")
class TestPlotExperiment(unittest.TestCase):
    """
    Test the pulse sequence diagram of an experiment.
    """

    def test_rows_and_texts(self):
        """
        Test that the diagram has a row for each driven isotope, each used field component, the acquisition and the
        durations, and that the flip angles and the repetition appear.
        """

        # Use a non-interactive backend and import the plotting module.
        import matplotlib
        matplotlib.use("Agg")

        # Describe an experiment with two drives, a field change and a repetition.
        experiment = sg.Experiment(
            sg.Initial(field=2.0),
            sg.Rotate("1H", 90, phase=90),
            sg.Rotate("13C", 90),
            sg.SetField((3e-6, 0, 0)),
            sg.Repeat(3, [sg.Delay(1e-3), sg.Pulse("13C", 180, nu1=20e3)]),
            sg.Acquire("I(z,0)", dwell=1e-3, npoints=10),
        )
        fig = sg.visualisation.plot_experiment(experiment)

        # The rows are 1H, 13C, Bx, Bz, acquire and the durations, and the last axis is the column of the initial state.
        self.assertEqual(len(fig.axes), 7)
        labels = [ax.get_ylabel() for ax in fig.axes[:-1]]
        self.assertEqual(labels[:5], ["$^{1}$H", "$^{13}$C", "B$_x$", "B$_z$", "acquire"])

        # The flip angles, the repetition and the durations are written in the figure.
        texts = [text.get_text() for ax in fig.axes for text in ax.texts]
        self.assertIn("90°, φ=90°", texts)
        self.assertIn("180°, φ=0°", texts)
        self.assertIn("× 3", texts)
        self.assertIn("1 ms", texts)
        self.assertEqual(labels[5], "delays")
        self.assertEqual(fig.axes[-1].texts[0].get_text(), "initial: thermal equilibrium at 2 T")

    def test_ramp(self):
        """
        Test that a ramp is drawn with its ends, and with heights that tell values of different size apart.
        """

        import matplotlib
        matplotlib.use("Agg")

        experiment = sg.Experiment(
            sg.Initial(field=1e-3),
            sg.Ramp(0.1, 1e-8, shape="exponential", tau=0.01),
            sg.SetField(0),
            sg.Delay(0.01),
        )
        fig = sg.visualisation.plot_experiment(experiment)
        ax = fig.axes[0]
        texts = [text.get_text() for text in ax.texts]
        self.assertIn("1 mT → 10 nT", texts)
        self.assertIn("0 T", texts)

        # Zero is in the middle of the row, and 10 nT and 1 mT are evenly spaced above it.
        heights = ax.lines[0].get_ydata()
        self.assertAlmostEqual(heights[0], 1.0)
        self.assertAlmostEqual(min(heights), 0.5)
        self.assertTrue(any(np.isclose(heights, 0.75)))

        # The vector view of the experiment writes the ramp as one element.
        sg.parameters.default()
        sg.parameters.verbose = False
        sg.parameters.temperature = 298
        spin_system = sg.SpinSystem(["1H"])
        spin_system.basis.max_spin_order = 1
        spin_system.basis.build()
        result = sg.simulate(spin_system, experiment, record_points=10)
        figure = sg.visualisation.plot_experiment_vectors(spin_system, experiment, result, [{"vectors": ["1H"]}])
        texts = [annotation.text for annotation in figure.layout.annotations]
        self.assertIn("ramp 100 ms<br>B<sub>z</sub> = 1 mT → 10 nT", texts)

    def test_replaced_initial_field(self):
        """
        Test that an initial field replaced at the start by a ramp with its own start is not drawn, so that the line
        starts at the ramp without a jump and the initial field takes no height.
        """

        import matplotlib
        matplotlib.use("Agg")

        experiment = sg.Experiment(
            sg.Initial(field=1.0),
            sg.Ramp(0.05, 1e-7, start=1e-3, shape="exponential", tau=0.01),
            sg.Delay(1.0),
            sg.SetField((0, 3e-5, 1e-7)),
            sg.Delay(1e-4),
            sg.SetField(1e-7),
            sg.Delay(1.0),
        )
        fig = sg.visualisation.plot_experiment(experiment)

        # The B_y row writes the pulse field and the return to zero, but not the zero at the start.
        texts_y = [text.get_text() for text in fig.axes[0].texts]
        self.assertEqual(texts_y, ["30 \u00b5T", "0 T"])

        # The B_z line starts at 1 mT, the highest level, and falls without a jump to 100 nT, where it stays.
        heights = fig.axes[1].lines[0].get_ydata()
        self.assertAlmostEqual(heights[0], 1.0)
        self.assertTrue(np.all(np.diff(heights) <= 1e-12))
        self.assertAlmostEqual(heights[-1], 0.75)
        self.assertEqual(fig.axes[-1].texts[0].get_text(), "initial: thermal equilibrium at 1 T")

    def test_acquisition_on_the_channel_of_its_isotope(self):
        """
        Test that an acquisition of a sum of single-spin operators of one isotope is drawn on the row of the isotope,
        and any other acquisition on a row of its own.
        """

        # Use a non-interactive backend.
        import matplotlib
        matplotlib.use("Agg")

        # Build a carbon and a proton, and rotate only the proton.
        sg.parameters.default()
        sg.parameters.verbose = False
        spin_system = sg.SpinSystem(["13C", "1H"])
        spin_system.basis.max_spin_order = 2
        spin_system.basis.build()

        # The carbon is detected by its index, which needs the spin system, and by its isotope, which does not.
        for observable, given in [("I(-,0)", spin_system), ("I(-,13C)", None)]:
            experiment = sg.Experiment(sg.Rotate("1H", 90), sg.Acquire(observable, 1e-3, 10))
            fig = sg.visualisation.plot_experiment(experiment, spin_system=given)
            self.assertEqual([ax.get_ylabel() for ax in fig.axes[:-1]], ["$^{1}$H", "$^{13}$C", "delays"])
            self.assertTrue(any(observable in text.get_text() for text in fig.axes[1].texts))

        # An operator of both spins, a product and an index without the spin system have a row of their own.
        for observable, given in [("I(z,0)+I(z,1)", spin_system), ("I(z,0)*I(z,1)", spin_system), ("I(-,0)", None)]:
            experiment = sg.Experiment(sg.Rotate("1H", 90), sg.Acquire(observable, 1e-3, 10))
            fig = sg.visualisation.plot_experiment(experiment, spin_system=given)
            self.assertEqual([ax.get_ylabel() for ax in fig.axes[:-1]], ["$^{1}$H", "acquire", "delays"])


@unittest.skipUnless(importlib.util.find_spec("plotly"), "Plotly is not installed")
class TestSeveralSpheres(unittest.TestCase):
    """
    Test the vector figure with several spheres, labels and segments.
    """

    def test_input_forms(self):
        """
        Test that lists of arrays are the vectors of one sphere and lists of lists are spheres.
        """
        from spinguin.visualisation._vector import _parse_spheres

        one, two = _precession(5), 0.5*_precession(5)
        spheres = _parse_spheres([one, two], None, None, None, None, None)[0]
        self.assertEqual([sphere.shape for sphere in spheres], [(2, 5, 3)])
        spheres = _parse_spheres([[one, two], one], None, None, None, None, None)[0]
        self.assertEqual([sphere.shape for sphere in spheres], [(2, 5, 3), (1, 5, 3)])

        # Names are shared or given for each sphere, and wrong lengths are rejected.
        parsed = _parse_spheres([[one, two], one], None, None, ["x", "y", "z"], ["a", "b", "c"],
                                [None, [0, 0, 1]])
        self.assertEqual(parsed[3], [["x", "y", "z"]]*2)
        self.assertEqual(parsed[4], [["a", "b"], ["c"]])
        with self.assertRaises(ValueError):
            _parse_spheres([[one, two], one], None, None, None, ["a", "b"], None)
        with self.assertRaises(ValueError):
            _parse_spheres([one, _precession(4)], None, None, None, None, None)
        with self.assertRaises(ValueError):
            _parse_spheres([[one], [one]], None, None, None, None, [0, 0, 1])

    def test_figure_of_two_spheres(self):
        """
        Test that each sphere has its own scene, that the vectors move in their sphere and that the labels are used.
        """
        one, two = _precession(6), 0.5*_precession(6)[:, [1, 0, 2]]
        labels = [f"point {k}" for k in range(6)]
        figure = sg.visualisation.plot_vector([[one], [two]], values=np.arange(6)*0.1, labels=labels,
                                              vector_names=["a", "b"],
                                              segments=[(0, 0.2, "first"), (0.2, 0.5, "second")])
        self.assertIn("scene2", figure.layout)
        self.assertEqual([step.label for step in figure.layout.sliders[0].steps], labels)

        # Each sphere has the radius of its own vector, and the heads are on their own scenes.
        self.assertTrue(np.allclose(figure.layout.scene.xaxis.range, [-1.25, 1.25]))
        self.assertTrue(np.allclose(figure.layout.scene2.xaxis.range, [-0.625, 0.625]))
        heads = [trace for trace in figure.frames[-1].data if trace.type == "mesh3d"]
        self.assertEqual(len(heads), 2)
        self.assertTrue(np.allclose([heads[1].x[0], heads[1].y[0]], [0.5, 0.0]))
        scenes = [trace.scene for trace in figure.data if trace.type == "mesh3d"]
        self.assertEqual(scenes, ["scene", "scene2"])

        # The segments are written above the first component plot, and a common scale equalises the spheres.
        texts = [annotation.text for annotation in figure.layout.annotations]
        self.assertTrue({"first", "second"} <= set(texts))
        common = sg.visualisation.plot_vector([[one], [two]], common_scale=True)
        self.assertTrue(np.allclose(common.layout.scene2.xaxis.range, [-1.25, 1.25]))

    def test_experiment_vectors_follow_the_diagram(self):
        """
        Test that the axis of the vector figure of an experiment is the schematic axis of its diagram, with the points
        of an instantaneous rotation spread over the width of its bar.
        """
        from spinguin.visualisation._plot_experiment import WIDTH_MINIMUM, WIDTH_ROTATION

        # Simulate a rotation and a delay of a proton and a carbon, recording five states in each.
        sg.parameters.default()
        sg.parameters.verbose = False
        sg.parameters.magnetic_field = 1e-4
        sg.parameters.temperature = 295
        ss = sg.SpinSystem(["1H", "13C"])
        ss.basis.max_spin_order = 2
        ss.basis.build()
        experiment = sg.Experiment(sg.Rotate("1H", 90), sg.Rotate("13C", 90), sg.Delay(1e-3))
        result = sg.simulate(ss, experiment, record_points=5)
        spheres = [
            {"name": "Cartesian", "vectors": ["1H", 1]},
            {"vectors": [("Order", ["I(z,0)", "I(z,1)", "I(x,0)"])], "axes": ["Zeeman H", "Zeeman C", "x H"]},
        ]
        figure = sg.visualisation.plot_experiment_vectors(ss, experiment, result, spheres)

        # The values of the points lie on the diagram: the initial state at the start, the group of
        # rotations over one bar, and the delay over its width.
        component_x = [trace.x for trace in figure.data if trace.type == "scatter" and trace.x is not None
                       and len(trace.x) == 11][0]
        rotation = [WIDTH_ROTATION * k / 5 for k in range(1, 6)]
        delay = [WIDTH_ROTATION + WIDTH_MINIMUM * k / 5 for k in range(1, 6)]
        self.assertTrue(np.allclose(component_x, [0, *rotation, *delay]))

        # The segments name the elements and the slider the element that is going on.
        texts = [annotation.text for annotation in figure.layout.annotations]
        self.assertNotIn("initial", texts)
        self.assertIn("90° ¹H, φ=0°<br>90° ¹³C, φ=0°", texts)
        self.assertIn("1 ms", texts)
        self.assertTrue(figure.layout.sliders[0].steps[3].label.startswith("Rotation ¹H by 90°"))

        # The slider does not track the progress in percent, and the axis has no title, because the segments name it.
        self.assertNotIn("%", figure.layout.sliders[0].steps[3].label)
        self.assertIsNone(figure.layout.xaxis2.title.text)

        # An experiment without recorded states is rejected.
        with self.assertRaises(ValueError):
            sg.visualisation.plot_experiment_vectors(ss, experiment, sg.simulate(ss, experiment), spheres)

    def test_experiment_vectors_title_the_axes(self):
        """
        Test that the vertical axes of the vector figure of an experiment give the quantity and its unit.
        """
        sg.parameters.default()
        sg.parameters.verbose = False
        sg.parameters.magnetic_field = 1e-4
        sg.parameters.temperature = 295
        ss = sg.SpinSystem(["1H", "13C"])
        ss.basis.max_spin_order = 2
        ss.basis.build()
        experiment = sg.Experiment(sg.Rotate("1H", 90), sg.Delay(1e-3))
        result = sg.simulate(ss, experiment, record_points=3)
        for options, expected in (
            ({}, "⟨a<sub>k</sub>⟩ (¹H)"),
            ({"quantity": "amplitude"}, "c(a<sub>k</sub>) (¹H)"),
            ({"unit": 2.0, "unit_label": "M<sub>0</sub>"}, "⟨a<sub>k</sub>⟩ / M<sub>0</sub> (¹H)"),
            ({"unit": 2.0}, "⟨a<sub>k</sub>⟩ / 2 (¹H)"),
        ):
            figure = sg.visualisation.plot_experiment_vectors(ss, experiment, result, [{"vectors": ["1H"]}], **options)
            titles = [axis.title.text for axis in figure.select_yaxes() if axis.title.text]
            self.assertEqual(titles, [expected])

    def test_experiment_vectors_take_state_vectors(self):
        """
        Test that a vector of the experiment figure can be given by state vectors, such as an operator with a
        coefficient, and that its components are those of ``vector_components``.
        """

        # Simulate a delay of a coupled proton and carbon after a rotation, recording five states.
        sg.parameters.default()
        sg.parameters.verbose = False
        sg.parameters.magnetic_field = 1e-4
        sg.parameters.temperature = 295
        ss = sg.SpinSystem(["1H", "13C"])
        ss.basis.max_spin_order = 2
        ss.basis.build()
        ss.J_couplings = [[0, 0], [100.0, 0]]
        experiment = sg.Experiment(sg.Rotate("1H", 90), sg.Delay(1e-3))
        result = sg.simulate(ss, experiment, record_points=5)

        # Give one axis as half the difference of the z operators, with and without names of the axes.
        operators = [sg.state(ss, "I(z,0) - I(z,1)") / 2, "I(x,0)*I(y,1) - I(y,0)*I(x,1)", "I(x,0)"]
        for spheres, names in (
            ([{"vectors": [("zero-quantum", operators)], "axes": ["A2", "A3", "x"]}], "A2"),
            ([{"vectors": [("zero-quantum", operators)]}], "r1"),
        ):
            figure = sg.visualisation.plot_experiment_vectors(ss, experiment, result, spheres, quantity="amplitude")
            legend = [trace.name for trace in figure.data if trace.name and trace.showlegend is not False]
            self.assertEqual(legend[0], f"a<sub>1</sub>: {names}")

        # The components are those of vector_components.
        expected = sg.visualisation.vector_components(ss, result.trajectory, operators, quantity="amplitude")
        plotted = [np.asarray(trace.y) for trace in figure.data if trace.type == "scatter" and trace.y is not None
                   and len(trace.y) == len(result.trajectory)]
        self.assertTrue(any(np.allclose(y, expected[:, 0]) for y in plotted))

    def test_texts_name_the_field_if_it_changes(self):
        """
        Test that the texts of the experiment figure give the field that is on during a delay and an acquisition when the
        field changes during the experiment, as the diagram does, and not when it is the same everywhere.
        """
        sg.parameters.default()
        sg.parameters.verbose = False
        sg.parameters.temperature = 295
        ss = sg.SpinSystem(["1H", "13C"])
        ss.basis.max_spin_order = 2
        ss.basis.build()
        experiment = sg.Experiment(
            sg.Initial(field=1e-4), sg.SetField((5e-6, 0, 0)), sg.Delay(1e-4), sg.SetField(0),
            sg.Acquire(["I(y,0)", "I(y,1)"], 1e-3, 8),
        )
        result = sg.simulate(ss, experiment, record_points=4)
        figure = sg.visualisation.plot_experiment_vectors(ss, experiment, result, [{"vectors": ["1H"]}],
                                                          acquisition=True)
        texts = [annotation.text for annotation in figure.layout.annotations]
        self.assertIn("100 µs<br>B<sub>x</sub> = 5 µT", texts)
        self.assertIn("acquire I(y,0), I(y,1)<br>8 × 1 ms, B = 0 T", texts)
        self.assertTrue(any(step.label.startswith("Delay of 100 µs, Bx = 5 µT") for step in
                            figure.layout.sliders[0].steps))

    def test_text_of_the_acquired_operators(self):
        """
        Test that the diagram writes short operators in full and long lists as a range, a count or a pointer.
        """
        from spinguin.visualisation._plot_experiment import _observable_text

        def text(observables):
            return _observable_text(sg.Acquire(observables, 1e-3, 4))

        self.assertEqual(text("I(-,0)"), "I(-,0)")
        self.assertEqual(text(["I(z,0)", "I(z,1)"]), "I(z,0), I(z,1)")
        self.assertEqual(text([f"I(y,{k})" for k in range(4)]), "I(y,k), k = 0-3")
        self.assertEqual(text([f"I(y,{k})" for k in (0, 2, 3, 5)]), "I(y,k), k = 0, 2, 3, 5")
        self.assertEqual(text(["I(z,0)*I(x,1)", "I(x,0)*I(z,1)", "I(x,0)*I(x,1)"]), "3 operators, first I(z,0)*I(x,1)")
        self.assertEqual(text("I(z,0)*I(x,1)+I(z,0)*I(x,2)+I(z,0)*I(x,3)"), "1 operator, see describe()")

    def test_widths_grow_with_the_duration(self):
        """
        Test that each element of the diagram has a minimum width and that longer elements are wider by the same
        amount for each decade of duration.
        """
        from spinguin.visualisation._plot_experiment import WIDTH_MINIMUM, WIDTH_PER_DECADE, _layout

        # Place a pulse of 10 us, a delay of 1 ms, a delay of 1 s and a second pulse of 10 us.
        sg.parameters.default()
        sg.parameters.verbose = False
        experiment = sg.Experiment(
            sg.Pulse("1H", 90, nu1=25e3), sg.Delay(1e-3), sg.Delay(1.0),
            sg.Pulse("1H", 90, nu1=25e3),
        )
        placed = []
        _layout(experiment.items, 0.0, placed, [])
        widths = [width for element, _, width in placed if width > 0]

        # The shortest elements have the minimum width, and each decade adds the same amount.
        self.assertTrue(np.allclose(widths, [WIDTH_MINIMUM, WIDTH_MINIMUM + 2*WIDTH_PER_DECADE,
                                             WIDTH_MINIMUM + 5*WIDTH_PER_DECADE, WIDTH_MINIMUM]))

    def test_acquisition_and_playing_clock(self):
        """
        Test that the acquisition is shown only on request and that playing moves along the axis of the diagram at a
        constant speed, with the ideal rotations at a fixed speed.
        """
        from spinguin.visualisation._plot_vector import FRAME_RATE

        # Simulate a rotation, two delays that differ by a factor of three and an acquisition, with ten points each.
        sg.parameters.default()
        sg.parameters.verbose = False
        sg.parameters.magnetic_field = 1e-4
        sg.parameters.temperature = 295
        ss = sg.SpinSystem(["1H", "13C"])
        ss.basis.max_spin_order = 2
        ss.basis.build()
        experiment = sg.Experiment(sg.Rotate("1H", 90), sg.Delay(1e-3), sg.Delay(3e-3), sg.Acquire("I(-,0)", 1e-3, 40))
        result = sg.simulate(ss, experiment, record_points=10)
        self.assertEqual(len(result.trajectory), 1 + 10 + 10 + 10 + 10)
        spheres = [{"vectors": ["1H"]}]

        # Without the acquisition, its points and its band are left out. The axes are named by the operators.
        figure = sg.visualisation.plot_experiment_vectors(ss, experiment, result, spheres)
        self.assertEqual(len(figure.frames[0].data), 5)
        self.assertEqual(len(figure.layout.sliders[0].steps), 31)
        self.assertEqual([a.text for a in figure.layout.scene.annotations],
                         ["a<sub>1</sub>", "a<sub>2</sub>", "a<sub>3</sub>"])
        with_acquisition = sg.visualisation.plot_experiment_vectors(ss, experiment, result, spheres, acquisition=True)
        self.assertEqual(len(with_acquisition.layout.sliders[0].steps), 41)
        self.assertTrue(any(a.text.startswith("acquire I(-,0)<br>40 × 1 ms") for a in with_acquisition.layout.annotations))

        # The rotation is played for a second, and the delays share the ten seconds in the ratio of their widths in the
        # diagram, which grow with the logarithm of their durations.
        series = [int(name) for name in figure.layout.updatemenus[0].buttons[0].args[0]]
        one_pass = series
        counts = [sum(1 for i in one_pass if lower <= i <= upper) for lower, upper in [(1, 10), (11, 20), (21, 30)]]
        self.assertAlmostEqual(counts[0] / FRAME_RATE, 1.0, delta=0.2)
        widths = np.array([1.0, 1.0 + 0.5 * np.log10(3)])
        self.assertAlmostEqual(counts[1] / FRAME_RATE, 10 * widths[0] / widths.sum(), delta=0.5)
        self.assertAlmostEqual(counts[2] / FRAME_RATE, 10 * widths[1] / widths.sum(), delta=0.5)

    def test_axes_have_general_names_that_the_legend_explains(self):
        """
        Test that the axes of a sphere have general names with the numbers of the sphere and the axis, and that the
        legend of the sphere gives the operator of each axis, also when its name is long.
        """
        names = ["I<sub>z</sub>(0) I<sub>x</sub>(1) + I<sub>z</sub>(0) I<sub>x</sub>(2)", "b", "c"]
        points = np.random.default_rng(0).normal(size=(5, 3))

        # With one sphere the names have only the number of the axis.
        figure = sg.visualisation.plot_vector(points, names=names)
        self.assertEqual([a.text for a in figure.layout.scene.annotations],
                         ["a<sub>1</sub>", "a<sub>2</sub>", "a<sub>3</sub>"])
        legend = [trace.name for trace in figure.data if trace.legendrank == 2 and trace.showlegend]
        self.assertEqual(legend, [f"a<sub>{k + 1}</sub>: {name}" for k, name in enumerate(names)])

        # With several spheres, each has its own legend and the numbers of the sphere in its axis names.
        figure = sg.visualisation.plot_vector([[points], [points]], names=[names, ["x", "y", "z"]])
        self.assertEqual([a.text for a in figure.layout.scene2.annotations],
                         ["a<sub>2,1</sub>", "a<sub>2,2</sub>", "a<sub>2,3</sub>"])
        second = [trace.name for trace in figure.data if trace.legend == "legend2" and trace.legendrank == 2
                  and trace.showlegend]
        self.assertEqual(second, ["a<sub>2,1</sub>: x", "a<sub>2,2</sub>: y", "a<sub>2,3</sub>: z"])

    def test_layout_of_spheres_and_plots(self):
        """
        Test that the sphere of each row is on the right of its component plots, that the legends of the spheres stand
        side by side above the plots with equal space between them and that the texts above the plots are horizontal
        and without lines.
        """
        one, two = _precession(6), 0.5*_precession(6)[:, [1, 0, 2]]
        figure = sg.visualisation.plot_vector(
            [[one, two], [one]], values=np.arange(6)*0.1, vector_names=["a", "b", "c"],
            segments=[(0, 0.01, "narrow<br>text"), (0.01, 0.02, "touching<br>text"), (0.02, 0.5, "wide")],
        )

        # The scenes are on the right of the component plots, one row of scenes below the other.
        self.assertLessEqual(figure.layout.xaxis.domain[1], figure.layout.scene.domain.x[0])
        self.assertLess(figure.layout.scene2.domain.y[1], figure.layout.scene.domain.y[0] + 1e-9)
        self.assertEqual(figure.layout.xaxis.domain[0], figure.layout.xaxis3.domain[0])

        # The legends are at the same height above the plots, one after the other with the same space at the edges.
        self.assertGreater(figure.layout.legend.y, 1.0)
        self.assertEqual(figure.layout.legend.y, figure.layout.legend2.y)
        self.assertGreater(figure.layout.legend.x, 0)
        self.assertGreater(figure.layout.legend2.x, figure.layout.legend.x)

        # The texts above the first plot are horizontal and have no lines. Texts that would touch are at different
        # heights, and the others are at the same height.
        texts = {a.text: a for a in figure.layout.annotations}
        self.assertTrue(all(a.textangle in (None, 0) and not a.showarrow for a in texts.values()))
        self.assertNotEqual(texts["narrow<br>text"].yshift, texts["touching<br>text"].yshift)
        self.assertEqual(texts["narrow<br>text"].yshift, texts["wide"].yshift)

    def test_formatting_of_labels(self):
        """
        Test the subscripts of operators and the superscripts of isotopes in the labels.
        """
        from spinguin.visualisation._vector import format_isotope, format_operator

        self.assertEqual(format_isotope("13C"), "¹³C")
        self.assertEqual(format_isotope("129Xe"), "¹²⁹Xe")
        self.assertEqual(format_operator("I(x,1H)"), "I<sub>x</sub>(¹H)")
        self.assertEqual(format_operator("I(-, 0)"), "I<sub>−</sub>(0)")
        self.assertEqual(format_operator("I(z,0)*I(x,1)"), "I<sub>z</sub>(0) I<sub>x</sub>(1)")
        self.assertEqual(format_operator("I(z,0)*I(x,1)-I(y,0)"),
                         "I<sub>z</sub>(0) I<sub>x</sub>(1) − I<sub>y</sub>(0)")
        self.assertEqual(format_operator("I(z,0)+I(z,1)+I(z,2)"),
                         "I<sub>z</sub>(0) + I<sub>z</sub>(1) + I<sub>z</sub>(2)")
        self.assertEqual(format_operator("T(1,0,2)"), "T<sub>10</sub>(2)")


@unittest.skipUnless(importlib.util.find_spec("matplotlib"), "Matplotlib is not installed")
class TestPlotEnergyLevels(unittest.TestCase):
    """
    Test the energy-level diagram.
    """

    def setUp(self):
        import matplotlib
        matplotlib.use("Agg")

    @staticmethod
    def _bars(ax) -> list:
        """
        Collect the bars (energy, left end, right end) of a diagram, as drawn with ``hlines``.
        """
        bars = []
        for collection in ax.collections:
            for segment in collection.get_segments():
                bars.append((segment[0][1], segment[0][0], segment[1][0]))

        return bars

    def test_one_column(self):
        """
        Test that each level is a bar at its energy, and that degenerate levels share the width of the column.
        """
        import matplotlib.pyplot as plt

        # Zero-field levels of two coupled protons: a singlet and a triplet.
        fig = sg.visualisation.plot_energy_levels([-7.5, 2.5, 2.5, 2.5], labels_right=["s", "a", "b", "c"])
        bars = self._bars(fig.axes[0])
        self.assertEqual(len(bars), 4)
        self.assertTrue(np.allclose(sorted(bar[0] for bar in bars), [-7.5, 2.5, 2.5, 2.5]))

        # The singlet takes the whole column, and the three triplet bars a third of it each, side by side.
        widths = {bar[0]: bar[2] - bar[1] for bar in bars if bar[0] == -7.5}
        self.assertAlmostEqual(widths[-7.5], 1 - 2 * 0.03)
        triplet = sorted((bar[1], bar[2]) for bar in bars if bar[0] == 2.5)
        self.assertAlmostEqual(triplet[0][1] - triplet[0][0], 1 / 3 - 2 * 0.03)
        self.assertTrue(all(triplet[k][1] < triplet[k + 1][0] for k in range(2)))

        # The labels of the triplet are written together on one line.
        texts = [text.get_text() for text in fig.axes[0].texts]
        self.assertIn("a, b, c", texts)
        plt.close(fig)

    def test_links_follow_the_order(self):
        """
        Test that the lines join the levels of the same position, also where the levels cross.
        """
        import matplotlib.pyplot as plt

        # Two levels that cross between the columns, given in the order in which they are followed.
        energies = np.array([[0.0, 1.0], [2.0, 1.5]])
        fig = sg.visualisation.plot_energy_levels(energies)
        lines = [line.get_ydata() for line in fig.axes[0].lines]
        self.assertEqual(len(lines), 2)
        self.assertTrue(any(np.allclose(y, [0.0, 2.0]) for y in lines))
        self.assertTrue(any(np.allclose(y, [1.0, 1.5]) for y in lines))
        plt.close(fig)

        # No lines are drawn if the links are switched off.
        fig = sg.visualisation.plot_energy_levels(energies, link=False)
        self.assertEqual(len(fig.axes[0].lines), 0)
        plt.close(fig)

    def test_axes_arrows_and_texts(self):
        """
        Test the given axes, the arrow of a transition and the written energies and labels of both sides.
        """
        import matplotlib.pyplot as plt

        # Draw a transition between two levels into given axes, with the energies and the labels written.
        _, ax = plt.subplots()
        fig = sg.visualisation.plot_energy_levels(
            [-1.0, 3.0],
            labels_left=["down", "up"],
            labels_right=["D", "U"],
            energy_format="{:.1f}",
            arrows=[(0, 0, 1)],
            ylabel="Energy (Hz)",
            ax=ax,
        )
        self.assertIs(fig, ax.figure)
        texts = [text.get_text() for text in ax.texts]
        for expected in ["-1.0", "3.0", "down", "up", "D", "U", "4"]:
            self.assertIn(expected, texts)
        self.assertEqual(ax.get_ylabel(), "Energy (Hz)")
        plt.close(fig)
