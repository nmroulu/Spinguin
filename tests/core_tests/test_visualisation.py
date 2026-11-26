"""
Tests for the optional molecular visualisation.
"""

import importlib.util
import unittest

import numpy as np

import spinguin as sg
from spinguin._core._interactions import dd_constants
from spinguin.visualisation._plot_spin_system import _bond_pairs, _tensor_surface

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

    def test_thresholds(self):
        """
        Test that a pair gets a line only if it passes all thresholds.
        """
        ss = self._spin_system()

        def pairs(**thresholds) -> set:
            figure = sg.visualisation.plot_spin_system(ss, **thresholds)
            traces = [t for t in figure.data if t.legendgroup == "couplings"]
            return {label.split(" (")[0] for trace in traces for label in trace.hovertext}

        # All 15 pairs are joined by default.
        self.assertEqual(len(pairs()), 15)

        # Only the three C-H and the C-N distances are below 1.2 Å.
        self.assertEqual(pairs(distance_threshold=1.2), {"Spins 0-3", "Spins 0-4", "Spins 0-5", "Spins 1-2"})

        # The dipolar couplings that remain are those whose magnitude reaches the threshold.
        strong = np.abs(np.tril(dd_constants(ss), -1)) / (2*np.pi) >= 5000
        self.assertTrue(0 < strong.sum() < 15)
        self.assertEqual(len(pairs(dd_threshold=5000)), strong.sum())

        # A J coupling equal to the threshold in magnitude is kept, also when it is negative.
        ss.J_couplings = -ss.J_couplings
        self.assertEqual(pairs(J_threshold=136.27), {"Spins 0-3"})

        # No trace is made when no pair remains.
        self.assertEqual(pairs(J_threshold=200), set())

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
