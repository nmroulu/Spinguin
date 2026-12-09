"""
Hilbert-space Hamiltonian of a spin system.

The Hamiltonian superoperator of ``hamiltonian`` acts on the density operator in the Liouville space of the basis set.
This module builds the Hamiltonian itself as a matrix in the product basis, which small systems can diagonalise
directly, for example with ``numpy.linalg.eigh`` to obtain energy levels and eigenstates.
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


def hamiltonian_hilbert(
    spin_system: SpinSystem,
    interactions: list[
        Literal["zeeman", "chemical_shift", "J_coupling"]
    ] = ["zeeman", "chemical_shift", "J_coupling"],
    B: float | tuple | list | np.ndarray | None = None,
) -> np.ndarray:
    """
    Construct the Hilbert-space Hamiltonian of a spin system as a matrix in the product basis, in rad/s.

    Usage::

        H = sg.hamiltonian_hilbert(spin_system, interactions=["J_coupling"], B=0)
        energies, states = np.linalg.eigh(H)
        energies / (2 * np.pi)    # ascending, in Hz

    The Hamiltonian is ``H = sum_n -gamma_n (1 + delta_n) B . I_n + sum_(n>k) 2 pi J_nk I_n . I_k``, built with the same
    conventions as ``hamiltonian``. It is the Hamiltonian itself and not the commutation superoperator of
    ``hamiltonian``, so its dimension is that of the Hilbert space (the product of the multiplicities) and no basis set
    is needed. The product basis has the first spin varying slowest, and each spin runs from m = +S down to m = -S, as
    in ``operator``.

    At zero field the levels are degenerate (for example, the multiplets of the total spin). The eigenvectors of a
    degenerate level that a diagonalisation returns are then an arbitrary orthonormal basis of its subspace, which is
    not the |F, m_F> basis. The energies are well defined, and so are any quantities summed over a degenerate subspace.

    Parameters
    ----------
    spin_system : SpinSystem
        Spin system for which the Hamiltonian is constructed.
    interactions : list, default=["zeeman", "chemical_shift", "J_coupling"]
        Interactions to include in the Hamiltonian, as in ``hamiltonian``.
    B : float or array-like of length 3, default=None
        Static magnetic field in T. A scalar is the component along z and an array holds the components along x, y
        and z. Zero is allowed. If None, ``parameters.magnetic_field`` is used along z.

    Returns
    -------
    H : ndarray
        Dense Hermitian Hamiltonian matrix of the dimension of the Hilbert space, in rad/s.

    Raises
    ------
    ValueError
        Raised if the interactions or the field are invalid.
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
