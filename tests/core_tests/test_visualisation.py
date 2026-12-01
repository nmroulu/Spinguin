"""
Tests for the optional visualisation.
"""

import importlib.util
import os
import tempfile
import unittest

import numpy as np

import spinguin as sg
from spinguin.visualisation._plot_spin_system import _bond_pairs, _tensor_surface
from spinguin.visualisation._plot_vector import FRAME_RATE, REPEATS, SLIDER_STEPS, TRAIL_POINTS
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

    def test_plot_spin_system(self):
        """
        Test the layers of the figure, their visibility and the quadrupolar coupling constant.
        """
        figure = sg.visualisation.plot_spin_system(self._spin_system())

        # Count the traces of each layer.
        layers = {}
        for trace in figure.data:
            if trace.legendgroup:
                layers.setdefault(trace.legendgroup, []).append(trace)

        # One surface per tensor, one line per pair of spins and the two traces of the grid.
        counts = {k: len(v) for k, v in layers.items()}
        self.assertEqual(counts, {"shielding": 1, "efg": 1, "couplings": 15, "grid": 2})

        # Every layer is hidden at first and has one legend entry.
        for traces in layers.values():
            self.assertTrue(all(trace.visible == "legendonly" for trace in traces))
            self.assertEqual(sum(trace.showlegend for trace in traces), 1)

        # The structure is visible.
        structure = [trace for trace in figure.data if not trace.legendgroup]
        self.assertEqual([trace.name for trace in structure], ["Bonds", "Spins"])
        self.assertTrue(all(trace.visible in (None, True) for trace in structure))

        # The field gradient corresponds to the computed coupling constant of -4.72 MHz.
        self.assertIn("C_Q: -4.7", layers["efg"][0].hovertext)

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

        components = sg.visualisation.vector_components(ss, states, ["I(x, 0)", "I(y, 0)", "I(z, 0)"])
        radians = np.deg2rad(angles)
        expected = np.column_stack([np.sin(radians), np.zeros(4), np.cos(radians)])
        self.assertTrue(np.allclose(components, expected))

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

            components = sg.visualisation.vector_components(ss, [rho], [A_1, A_2, "I(z, 0)"])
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
        figure = sg.visualisation.plot_vector(_precession(4), values=[0, 1, 2, 3], xlabel="Time (s)")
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
        figure = sg.visualisation.plot_vector(_precession(9), trail=4)
        self.assertTrue(np.allclose(figure.frames[-1].data[0].line.color, [0, 0.25, 0.5, 0.75, 1]))

    def test_playing(self):
        """
        Test that one button plays the series repeatedly and that the duration sets the speed.
        """
        figure = sg.visualisation.plot_vector(_precession(100), duration=20)
        button = figure.layout.updatemenus[0]
        self.assertEqual((len(figure.layout.updatemenus), len(button.buttons), button.active), (1, 1, -1))
        self.assertEqual(list(button.buttons[0].args2[0]), [None])

        # All points are played, 200 ms apart, again and again.
        series = list(button.buttons[0].args[0])
        self.assertEqual((len(figure.frames), len(series)), (100, REPEATS*100))
        self.assertEqual(series[:2] + series[100:102], ["0", "1", "0", "1"])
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
        figure = sg.visualisation.plot_vector(_precession(npoints), duration=100)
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

        # The titles of the two component plots name the vectors.
        self.assertEqual([annotation.text for annotation in figure.layout.annotations], ["I", "S"])
        legend = [trace.name for trace in figure.data if trace.name and trace.showlegend is not False]
        self.assertEqual(legend, ["r1", "r2", "r3", "I", "S"])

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
            sg.visualisation.save_vector_movie(vectors, filename, axis=[0, 0, 1], trail=2, duration=1, fps=4, dpi=40)
            with Image.open(filename) as movie:
                self.assertEqual(movie.n_frames, 4)
                # A loop count of zero repeats the GIF endlessly.
                self.assertEqual(movie.info["loop"], 0)
                self.assertEqual(movie.size, (480, 256))
