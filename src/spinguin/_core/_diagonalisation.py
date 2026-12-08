"""
Energy levels and eigenstates of the Hilbert-space Hamiltonian.

This module diagonalises the spin Hamiltonian of a spin system in Hilbert space
for a given static magnetic field. The result is returned as an
:class:`EnergyLevels` object, which holds the energies, the eigenstates in the
product (Zeeman) basis and the magnetic quantum numbers of that basis. The same
container is meant to hold a field scan later, with one more leading axis for
the scan points (see :class:`EnergyLevels`).
"""

# Imports
from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np
import scipy.sparse as sp

from spinguin._core._hamiltonian import _validate_interactions
from spinguin._core._interactions import field_vector, resonance_frequencies
from spinguin._core._operators import operator

if TYPE_CHECKING:
    from spinguin._core._spin_system import SpinSystem


class EnergyLevels:
    """
    Energies and eigenstates of the spin Hamiltonian at one static magnetic field.

    The levels are sorted by ascending energy. The eigenstates are given in the product basis of the spin system, in
    which the first spin varies slowest and each spin runs from m = +S down to m = -S, as in ``operator()``.

    Planned extension to a field scan: the same attributes with one more leading axis over the scan points, so that
    ``energies`` has the shape (n_points, dim) and ``states`` the shape (n_points, dim, dim). The levels would be
    sorted by energy at every point, with an optional tracking of the levels from point to point by the largest
    overlap of the eigenstates.

    Parameters
    ----------
    energies : ndarray
        Energies of the levels in ascending order, in the given unit.
    states : ndarray
        Eigenstates as columns in the product basis, ``states[:, k]`` belonging to ``energies[k]``.
    m_values : ndarray
        Magnetic quantum numbers m of each spin for each state of the product basis, of the shape (dim, nspins).
    B : ndarray
        Static magnetic field components along x, y and z in T.
    unit : {'Hz', 'rad/s'}
        Unit of the energies.

    Attributes
    ----------
    energies : ndarray
        Energies of the levels in ascending order, in the given unit.
    states : ndarray
        Eigenstates as columns in the product basis.
    m_values : ndarray
        Magnetic quantum numbers of the product-basis states, of the shape (dim, nspins).
    B : ndarray
        Static magnetic field components along x, y and z in T.
    unit : str
        Unit of the energies.
    """

    def __init__(
        self,
        energies: np.ndarray,
        states: np.ndarray,
        m_values: np.ndarray,
        B: np.ndarray,
        unit: str,
    ) -> None:
        self.energies = energies
        self.states = states
        self.m_values = m_values
        self.B = B
        self.unit = unit

    @property
    def transition_frequencies(self) -> np.ndarray:
        """
        Energy differences between all pairs of levels, ``E[j] - E[i]``, in the unit of the energies.

        Returns
        -------
        ndarray
            Matrix of the shape (dim, dim) whose element (i, j) is the energy of level j minus that of level i. It is
            positive above the diagonal, because the levels are sorted by ascending energy.
        """

        return self.energies[..., None, :] - self.energies[..., :, None]

    def __repr__(self) -> str:
        return (
            f"EnergyLevels(dim={len(self.energies)}, B={tuple(float(b) for b in self.B)} T, "
            f"unit={self.unit!r})"
        )


def _dense(op: np.ndarray | sp.csc_array) -> np.ndarray:
    """
    Convert an operator to a dense array.

    Parameters
    ----------
    op : ndarray or csc_array
        Operator in the configured storage format.

    Returns
    -------
    ndarray
        Dense operator.
    """

    return op.toarray() if sp.issparse(op) else np.asarray(op)


def _hamiltonian_hilbert(
    spin_system: SpinSystem,
    interactions: list[Literal["zeeman", "chemical_shift", "J_coupling"]],
    B: float | tuple | list | np.ndarray | None,
) -> np.ndarray:
    """
    Construct the Hilbert-space spin Hamiltonian in the product basis, in rad/s.

    Parameters
    ----------
    spin_system : SpinSystem
        Spin system for which the Hamiltonian is constructed.
    interactions : list
        Interactions to include, as in ``hamiltonian()``.
    B : float or array-like of length 3 or None
        Static magnetic field in T, as in ``hamiltonian()``.

    Returns
    -------
    H : ndarray
        Dense Hamiltonian matrix of the dimension of the Hilbert space.
    """

    # Validate the requested interactions and resolve the field into its components.
    _validate_interactions(interactions)
    B_vec = field_vector(B)

    # Allocate the Hamiltonian over the Hilbert space of the spin system.
    dim = int(np.prod(spin_system.mults))
    H = np.zeros((dim, dim), dtype=complex)

    # Add the Zeeman and chemical-shift terms, -gamma (1 + delta) B . I, for every spin and field component.
    zeeman = "zeeman" in interactions
    cs = "chemical_shift" in interactions
    if zeeman or cs:
        omegas = resonance_frequencies(spin_system, zeeman, cs, B=1.0)
        for n in range(spin_system.nspins):
            for component, B_component in zip("xyz", B_vec):

                # Components of the field that vanish do not contribute.
                if B_component == 0:
                    continue

                H += omegas[n] * B_component * _dense(operator(spin_system, f"I({component}, {n})"))

    # Add the scalar couplings 2 pi J I_n . I_k, with the couplings on the lower triangle of the matrix.
    if "J_coupling" in interactions:
        for n in range(spin_system.nspins):
            for k in range(n):

                # Skip uncoupled pairs.
                J = spin_system.J_couplings[n][k]
                if J == 0:
                    continue

                # Add the dot product of the two spin operators.
                for component in "xyz":
                    H += 2 * np.pi * J * _dense(operator(spin_system, f"I({component}, {n})*I({component}, {k})"))

    return H


def diagonalise(
    spin_system: SpinSystem,
    interactions: list[
        Literal["zeeman", "chemical_shift", "J_coupling"]
    ] = ["zeeman", "chemical_shift", "J_coupling"],
    B: float | tuple | list | np.ndarray | None = None,
    unit: Literal["Hz", "rad/s"] = "Hz",
) -> EnergyLevels:
    """
    Calculate the energy levels and eigenstates of the Hilbert-space Hamiltonian of a spin system.

    Usage::

        levels = sg.diagonalise(spin_system, B=1e-6)
        levels.energies   # ascending, in Hz
        levels.states     # columns are the eigenstates in the product basis

    The Hamiltonian is ``H = sum_n -gamma_n (1 + delta_n) B . I_n + sum_(n>k) 2 pi J_nk I_n . I_k``, built with the
    same conventions as ``hamiltonian()``. It is diagonalised as a dense Hermitian matrix, so the cost grows with the
    cube of the Hilbert-space dimension, and no basis set is needed. The energies are those of ``H`` divided by
    Planck's constant, i.e. in Hz by default.

    At zero field the levels are degenerate (for example, the multiplets of the total spin). The eigenvectors of a
    degenerate level are then an arbitrary orthonormal basis of its subspace, which is not the |F, m_F> basis. The
    energies are well defined, and so are any quantities summed over a degenerate subspace.

    Parameters
    ----------
    spin_system : SpinSystem
        Spin system for which the Hamiltonian is diagonalised.
    interactions : list, default=["zeeman", "chemical_shift", "J_coupling"]
        Interactions to include in the Hamiltonian, as in ``hamiltonian()``.
    B : float or array-like of length 3, default=None
        Static magnetic field in T. A scalar is the component along z and an array holds the components along x, y
        and z. Zero is allowed. If None, ``parameters.magnetic_field`` is used along z.
    unit : {'Hz', 'rad/s'}, default='Hz'
        Unit of the energies.

    Returns
    -------
    levels : EnergyLevels
        Energies sorted in ascending order, the eigenstates in the product basis, the magnetic quantum numbers of the
        basis states, and the transition frequencies.

    Raises
    ------
    ValueError
        Raised if the interactions or the field are invalid or if the unit is unknown.
    """

    # Check the requested unit of the energies.
    if unit not in ("Hz", "rad/s"):
        raise ValueError(f"Invalid unit: {unit}. Valid units are 'Hz' and 'rad/s'.")

    # Build the Hamiltonian in the product basis and diagonalise it, with the eigenvalues in ascending order.
    H = _hamiltonian_hilbert(spin_system, interactions, B)
    energies, states = np.linalg.eigh(H)

    # Convert the energies from rad/s to the requested unit.
    if unit == "Hz":
        energies = energies / (2 * np.pi)

    # Collect the magnetic quantum numbers of each spin for every state of the product basis.
    m_values = np.column_stack([
        np.real(np.diag(_dense(operator(spin_system, f"I(z, {n})")))) for n in range(spin_system.nspins)
    ])

    return EnergyLevels(energies, states, m_values, field_vector(B), unit)
