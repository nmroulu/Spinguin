"""
Tests for following the eigenstates along the field and for naming them.
"""

import unittest
import warnings

import numpy as np
import spinguin as sg


class TestEigenstates(unittest.TestCase):

    def setUp(self):
        sg.parameters.default()
        sg.parameters.verbose = False

    @staticmethod
    def _three_spins() -> sg.SpinSystem:
        """
        Create two protons and a carbon with the couplings of a small molecule.
        """
        ss = sg.SpinSystem(["1H", "1H", "13C"])
        ss.chemical_shifts = [0, 0.5, 0]
        ss.J_couplings = [[0, 0, 0], [12.0, 0, 0], [150.0, 4.0, 0]]

        return ss

    def test_zero_field_labels_two_spins(self):
        """
        Test that the states of a zero field are the singlet and the triplet states |F, m_F>.
        """
        ss = sg.SpinSystem(["1H", "13C"])
        ss.chemical_shifts = [0, 0]
        ss.J_couplings = [[0, 0], [222.0, 0]]
        fields = np.linspace(0, 2e-5, 5)
        energies, states, overlap = sg.track_eigenstates(ss, fields, ["zeeman", "J_coupling"])

        # The energies of the zero field are those of the Hamiltonian without the field: singlet -3J/4, triplet J/4.
        self.assertTrue(np.allclose(energies[0] / (2 * np.pi), [-166.5, 55.5, 55.5, 55.5]))
        self.assertEqual(energies.shape, (5, 4))
        self.assertEqual(states.shape, (5, 4, 4))

        # The states are those of definite F and m_F, and the singlet is the lowest.
        labels = sg.state_labels(ss, states[0], basis="coupled")
        self.assertEqual(labels[0], r"$|0, 0\rangle$")
        self.assertEqual(sorted(labels[1:]),
                         sorted([r"$|1, {+}1\rangle$", r"$|1, 0\rangle$", r"$|1, {-}1\rangle$"]))
        self.assertGreater(overlap, 0.9)

    def test_tracking_follows_the_states(self):
        """
        Test that the matched states are continuous, that levels of the same m do not cross and that the energies
        are those of the diagonalisation.
        """
        ss = self._three_spins()
        fields = np.linspace(0, 3e-5, 201)
        energies, states, overlap = sg.track_eigenstates(ss, fields, ["zeeman", "J_coupling"])

        # The overlap of neighbouring states is high, and the matched states have the energies of each field.
        self.assertGreater(overlap, 0.95)
        for k in (50, 200):
            expected = np.linalg.eigvalsh(sg.hamiltonian_hilbert(ss, ["zeeman", "J_coupling"], B=fields[k]))
            self.assertTrue(np.allclose(np.sort(energies[k]), expected))

        # Levels with the same total m_z keep their order of energy, which is the non-crossing rule, while levels of
        # different m_z do cross somewhere.
        from spinguin._core._hamiltonian_hilbert import _dense
        from spinguin._core._operators import operator
        Fz = sum(_dense(operator(ss, f"I(z, {n})")) for n in range(3))
        m = np.array([np.real(states[-1][:, j].conj() @ Fz @ states[-1][:, j]) for j in range(8)]).round(2)
        crossing = False
        for value in np.unique(m):
            chains = np.where(m == value)[0]
            self.assertTrue(np.all(np.diff(energies[:, chains], axis=1) >= -1e-6))
        order = np.argsort(energies[0])
        for k in range(len(fields)):
            crossing = crossing or not np.array_equal(np.argsort(energies[k]), order)
        self.assertTrue(crossing)

    def test_coarse_fields_warn(self):
        """
        Test that fields that are too far apart give a warning and a small overlap.
        """
        ss = self._three_spins()
        with self.assertWarns(UserWarning):
            _, _, overlap = sg.track_eigenstates(ss, [0, 1e-5, 1e-1], ["zeeman", "J_coupling"])
        self.assertLess(overlap, 0.5)

    def test_labels(self):
        """
        Test the labels of the states in the product and the coupled bases, including the shared |F, m_F> of states.
        """
        ss = self._three_spins()
        fields = np.linspace(0, 3e-5, 201)
        _, states, _ = sg.track_eigenstates(ss, fields, ["zeeman", "J_coupling"])

        # At the high end every state is one product ket, and the lowest has the two protons and the carbon down...
        high = sg.state_labels(ss, states[-1])
        self.assertTrue(all("," in label and "+" not in label.replace("{+}", "") for label in high))
        self.assertEqual(len(set(high)), 8)

        # ...and at zero field the states of the doublets with the same F and m_F get an index.
        zero = sg.state_labels(ss, states[0], basis="coupled")
        self.assertEqual(len(set(zero)), 8)
        self.assertEqual(sum("_{1}" in label for label in zero), 2)
        self.assertEqual(sum("_{2}" in label for label in zero), 2)

        # A state that has no definite F is written in the product basis in the coupled option, and a superposition
        # has the coefficients of its largest components.
        mixed = sg.state_labels(ss, states[5], basis="coupled")
        self.assertTrue(any("0." in label for label in mixed))

        # An unknown basis is rejected.
        with self.assertRaises(ValueError):
            sg.state_labels(ss, states[0], basis="spherical")

    def test_labels_render(self):
        """
        Test that the labels are valid Matplotlib math text.
        """
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            self.skipTest("Matplotlib is not installed")
        ss = self._three_spins()
        _, states, _ = sg.track_eigenstates(ss, np.linspace(0, 3e-5, 41), ["zeeman", "J_coupling"])
        fig = plt.figure()
        for label in sg.state_labels(ss, states[0]) + sg.state_labels(ss, states[0], "coupled"):
            fig.text(0.5, 0.5, label)
        fig.canvas.draw()
        plt.close(fig)

    def test_energy_level_labels_fit(self):
        """
        Test that the labels of the energy-level diagram end just inside the axes, for short and for long labels.
        """
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            self.skipTest("Matplotlib is not installed")
        ss = self._three_spins()
        fields = np.linspace(0, 3e-5, 41)
        energies, states, _ = sg.track_eigenstates(ss, fields, ["zeeman", "J_coupling"])
        columns = [0, 1, -1]
        for labels in (["a"] * 8, sg.state_labels(ss, states[-1])):
            fig = sg.visualisation.plot_energy_levels(energies[columns], labels_left=labels, labels_right=labels,
                                                      column_labels=[f"{B:g} T" for B in fields[columns]])
            ax = fig.axes[0]
            box_axes = ax.get_window_extent()
            boxes = [text.get_window_extent() for text in ax.texts]

            # Each label lies inside the axes, and the outermost ones end a few points from its edges.
            margin = fig.dpi / 72 * 6
            self.assertTrue(all(box.x0 >= box_axes.x0 - 0.5 and box.x1 <= box_axes.x1 + 0.5 for box in boxes))
            self.assertLess(min(box.x0 for box in boxes) - box_axes.x0, margin)
            self.assertLess(box_axes.x1 - max(box.x1 for box in boxes), margin)
            plt.close(fig)


if __name__ == "__main__":
    unittest.main()
