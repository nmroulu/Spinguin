"""
Representation of superoperators in a chosen set of operators.

A spin-dynamics problem is often followed in a few operators of interest, such as the operators of a vector model.
This module expresses a superoperator of the spin system in such a set and measures how far the set is from closed
under it.
"""

# Imports
from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np
import scipy.sparse as sp

from spinguin._core._states import state

if TYPE_CHECKING:
    from spinguin._core._spin_system import SpinSystem


def project_superoperator(
    spin_system: SpinSystem,
    superoperator: np.ndarray | sp.csc_array,
    operators: list[str | np.ndarray | sp.csc_array],
    quantity: Literal["expectation", "amplitude"]="expectation",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Express a superoperator in a chosen set of operators and find how fast the set leaks out of itself.

    Usage::

        operators = ["I(z,0) + I(z,1)", "I(z,0)*I(z,1)"]
        matrix, leakage = sg.project_superoperator(spin_system, -R, operators)

    The operators need not be normalised or orthogonal to each other. With the state vectors of the operators as the
    columns of ``V``, the overlaps ``G = V^dagger V`` and the superoperator ``M``, the matrix is

    - ``V^dagger M V G^-1`` for the expectation values ``Tr(O_k^dagger rho)``, as given by ``measure``,
    - ``G^-1 V^dagger M V`` for the amplitudes, the coefficients of the operators in the density operator.

    The two differ if the operators have different norms. If ``M`` generates the motion, as ``-1j*H``, ``-R`` or the
    Liouvillian do, then ``d/dt values = matrix @ values``. This is exact if the leakage vanishes, and otherwise the
    projection of the motion onto the set.

    The leakage of the operator ``O_k`` is the norm of the part that falls outside the set, divided by the norm of
    ``O_k``, so it has the unit of the superoperator. For the amplitudes this is the part of ``M O_k`` outside the
    set. For the expectation values it is that of ``M^dagger O_k``, which tells how strongly the rate of change of
    ``<O_k>`` depends on operators outside the set. Note two limits:

    - Only the operators of the basis set are seen. In a truncated basis a set can appear closed although the full
      dynamics leaves it.
    - With thermalised relaxation (the default, see ``spin_system.relaxation.thermalization``), include the unit
      operator ``""`` in the set. The drive towards equilibrium is in its column, and the leakage of the amplitudes
      does not show that it is missing.

    Parameters
    ----------
    spin_system : SpinSystem
        Spin system of the superoperator. Its basis set must be built.
    superoperator : ndarray or csc_array
        Superoperator in the basis set of the spin system, for example from ``hamiltonian``, ``relaxation`` or
        ``liouvillian``.
    operators : list of str or ndarray or csc_array
        Linearly independent operators, each given as an operator string (see ``state``) or as a state vector.
    quantity : {'expectation', 'amplitude'}, default='expectation'
        Whether the matrix acts on the expectation values or on the amplitudes of the operators, as in
        ``spinguin.visualisation.vector_components``.

    Returns
    -------
    matrix : ndarray
        Complex matrix of the superoperator in the operators. Element ``(i, j)`` couples operator ``j`` to the rate of
        change of operator ``i``.
    leakage : ndarray
        Rate at which each operator leaks out of the set, in the unit of the superoperator.

    Raises
    ------
    ValueError
        Raised if the quantity is not known or the operators are linearly dependent.
    """

    # Check the quantity.
    if quantity not in ("expectation", "amplitude"):
        raise ValueError("Invalid value for 'quantity'. Must be 'expectation' or 'amplitude'.")

    # Collect the state vectors of the operators as the columns of a dense matrix.
    vectors = [state(spin_system, operator) if isinstance(operator, str) else operator for operator in operators]
    V = np.column_stack([vector.toarray() if sp.issparse(vector) else vector for vector in vectors])

    # A dependent set has no unique matrix and could give wrong numbers without an error.
    if np.linalg.matrix_rank(V) < V.shape[1]:
        raise ValueError("The operators must be linearly independent.")

    # The amplitudes evolve with the superoperator and the expectation values with its adjoint.
    if quantity == "expectation":
        superoperator = superoperator.conj().T

    # Apply it to the operators and project the result back onto the set.
    applied = superoperator @ V
    matrix = np.linalg.solve(V.conj().T @ V, V.conj().T @ applied)

    # Find the part of the result that lies outside the set, relative to the size of each operator.
    leakage = np.linalg.norm(applied - V @ matrix, axis=0) / np.linalg.norm(V, axis=0)

    # Turn the matrix of the adjoint into that of the expectation values.
    if quantity == "expectation":
        matrix = matrix.conj().T

    return matrix, leakage
