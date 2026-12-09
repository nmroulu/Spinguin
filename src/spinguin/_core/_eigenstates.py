"""
Eigenstates of the Hilbert-space Hamiltonian along a parameter, and labels for them.

The energy levels of a spin system change with the magnetic field. To follow one state from one field to the next, the
eigenstates of neighbouring fields are matched by their overlap, so that each state keeps its identity when levels
approach each other. Levels of the same symmetry avoid each other and levels of different symmetry cross, and the
matching follows the continuous change of the states. It is the path of an infinitely slow sweep of the field, which
is the bookkeeping of a correlation diagram and not a simulation of a real sweep, where non-adiabatic transitions
depend on the sweep rate.
"""

# Imports
from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Literal

import numpy as np
from scipy.optimize import linear_sum_assignment

from spinguin._core._hamiltonian_hilbert import _dense, hamiltonian_hilbert
from spinguin._core._interactions import field_vector
from spinguin._core._operators import operator

if TYPE_CHECKING:
    from spinguin._core._spin_system import SpinSystem

# Field in T that fixes the states of a degenerate zero-field level. It must be far below the smallest splitting of the
# zero-field levels, so that the states are not mixed, and far above the numerical precision of the diagonalisation.
LIMIT_FIELD = 1e-12

# Smallest overlap between the matched states of neighbouring fields below which the steps are reported as too large.
OVERLAP_WARNING = 0.5

# Largest variance of F^2 and F_z for which a state is called a state of definite F and m_F.
PURITY_TOLERANCE = 1e-6


def track_eigenstates(
    spin_system: SpinSystem,
    fields: list | np.ndarray,
    interactions: list[
        Literal["zeeman", "chemical_shift", "J_coupling"]
    ] = ["zeeman", "chemical_shift", "J_coupling"],
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Calculate the energy levels and eigenstates along a series of magnetic fields and follow each state.

    Usage::

        energies, states, overlap = sg.track_eigenstates(spin_system, fields, interactions=["zeeman", "J_coupling"])

    The Hamiltonian of ``hamiltonian_hilbert`` is diagonalised at every field. The states of the first field define the
    chains, and the states of each next field are assigned to the chains by the largest total overlap with the states of
    the previous field (the assignment problem, solved exactly). The result is the correlation diagram of the levels:
    the path that each state would follow in an infinitely slow change of the field. Levels of the same symmetry, such
    as the same total m_z, do not cross, and levels of different symmetry do. This is a way to identify the states
    and it does not describe a real sweep, in which the populations depend on the rate of the change.

    The fields must be close enough for the states to change little from one field to the next. The smallest overlap
    between the matched states, ``overlap``, tells how well this holds. A value close to one is safe, and a warning is
    given below 0.5.

    At zero field the eigenvectors of a degenerate level are an arbitrary basis of its subspace, and the first field
    may be zero. The states of a zero field are then taken from the limit of an infinitesimal field of 1e-12 T along
    the direction of the first non-zero field (along z if there is none), which fixes the subspace uniquely. For
    ordinary systems these are the states of definite total angular momentum F and m_F. The energies of the zero field
    are those of the Hamiltonian without the field. Put the zero field or the high field first to choose whether the
    chains are identified at zero field or at high field.

    Parameters
    ----------
    spin_system : SpinSystem
        Spin system whose levels are followed.
    fields : array-like
        Magnetic fields in T in the order of the scan. Each is a scalar (along z) or a vector of three components, as in
        ``hamiltonian_hilbert``.
    interactions : list, default=["zeeman", "chemical_shift", "J_coupling"]
        Interactions in the Hamiltonian, as in ``hamiltonian_hilbert``.

    Returns
    -------
    energies : ndarray
        Energies in rad/s of shape (n_fields, n_levels). Column ``j`` is the chain that starts from the ``j``-th lowest
        level of the first field.
    states : ndarray
        Eigenstates in the product basis of shape (n_fields, dimension, n_levels), so that ``states[k, :, j]`` is the
        state of the chain ``j`` at field ``k``. Their phases are those of the diagonalisation.
    overlap : float
        Smallest squared overlap between the states matched for neighbouring fields.
    """

    # Resolve the fields and the direction of the limit field for the zero field.
    vectors = [field_vector(B) for B in fields]
    nonzero = [vector for vector in vectors if vector.any()]
    direction = nonzero[0] / np.linalg.norm(nonzero[0]) if nonzero else np.array([0.0, 0.0, 1.0])

    # Diagonalise at every field.
    energies = []
    states = []
    for vector in vectors:
        H = hamiltonian_hilbert(spin_system, interactions, B=vector)
        energy, state = np.linalg.eigh(H)

        # Take the states of a zero field from the infinitesimal field.
        if not vector.any() and "zeeman" in interactions:
            _, state = np.linalg.eigh(hamiltonian_hilbert(spin_system, interactions, B=LIMIT_FIELD * direction))
        energies.append(energy)
        states.append(state)

    # Assign the states of each field to the chains of the previous field by the largest overlap.
    smallest_overlap = 1.0
    for k in range(1, len(vectors)):
        overlaps = np.abs(states[k - 1].conj().T @ states[k]) ** 2
        rows, columns = linear_sum_assignment(-overlaps)
        smallest_overlap = min(smallest_overlap, overlaps[rows, columns].min())
        energies[k] = energies[k][columns]
        states[k] = states[k][:, columns]
    if smallest_overlap < OVERLAP_WARNING:
        warnings.warn(f"The smallest overlap between neighbouring fields is {smallest_overlap:.2f}. The fields are too "
                      f"far apart to follow the states reliably.")

    return np.array(energies), np.array(states), float(smallest_overlap)


def _fraction(value: float, signed: bool=False) -> str:
    """
    Write an integer or half-integer in Matplotlib math text, such as ``\\frac{1}{2}``.

    Parameters
    ----------
    value : float
        Integer or half-integer.
    signed : bool, default=False
        If True, write the sign, also for a positive value.

    Returns
    -------
    text : str
        Number as math text.
    """

    # Write the sign in braces so that it is not spaced as an operator.
    twice = int(round(2 * abs(value)))
    sign = "" if twice == 0 else "{-}" if value < 0 else "{+}" if signed else ""
    number = str(twice // 2) if twice % 2 == 0 else f"\\frac{{{twice}}}{{2}}"

    return sign + number


def _product_label(
    amplitudes: np.ndarray,
    kets: list,
    threshold: float,
) -> str:
    """
    Write a state as a superposition of its largest components in the product basis.

    Parameters
    ----------
    amplitudes : ndarray
        Amplitudes of the state in the product basis.
    kets : list of str
        Math text of the product-basis kets.
    threshold : float
        Smallest squared amplitude of a component that is written.

    Returns
    -------
    text : str
        Label in Matplotlib math text.
    """

    # Choose the components and turn the phase so that the largest one is real and positive.
    weights = np.abs(amplitudes) ** 2
    order = [i for i in np.argsort(-weights, kind="stable") if weights[i] >= threshold]
    amplitudes = amplitudes * np.exp(-1j * np.angle(amplitudes[order[0]]))
    if len(order) == 1:
        return f"${kets[order[0]]}$"

    # Write the components with their signs, or as complex numbers if the amplitude is not real.
    text = ""
    for position, i in enumerate(order):
        c = amplitudes[i]
        if abs(c.imag) < 1e-6:
            sign = "-" if c.real < 0 else "+"
            coefficient = f"{abs(c.real):.2f}"
        else:
            sign = "+"
            coefficient = f"({c.real:.2f}{c.imag:+.2f}i)"
        text += (sign if position > 0 or sign == "-" else "") + coefficient + kets[i]

    return f"${text}$"


def state_labels(
    spin_system: SpinSystem,
    states: np.ndarray,
    basis: Literal["product", "coupled"]="product",
    threshold: float=0.1,
) -> list[str]:
    """
    Name eigenstates by their components in the product basis or by their total angular momentum.

    Usage::

        labels = sg.state_labels(spin_system, states[0], basis="coupled")

    With ``basis="product"`` a state is written as the superposition of the product-basis kets ``|m_1, m_2, ...>``
    (the Zeeman states of the spins) whose squared amplitude is at least ``threshold``, with the largest component made
    real and positive. A state of a high field is usually one ket, and a state of a zero field is a superposition such
    as ``0.71|+1/2, -1/2> + 0.71|-1/2, +1/2>``.

    With ``basis="coupled"`` a state of definite total angular momentum and m_F along z, as the states of a zero field
    are, is written as ``|F, m_F>``. If several states have the same F and m_F, their labels get an index in the order
    of the list. A state that does not have a definite F and m_F, such as a state at a field where the coupling is
    broken, is written in the product basis instead. For three or more spins the F and m_F do not identify a state
    uniquely, and the index is only a convention.

    The labels are Matplotlib math text and can be used as the labels of ``spinguin.visualisation.plot_energy_levels``.

    Parameters
    ----------
    spin_system : SpinSystem
        Spin system of the states.
    states : ndarray
        Eigenstates in the product basis as columns, for example ``states[k]`` of ``track_eigenstates``.
    basis : {"product", "coupled"}, default="product"
        Basis of the labels.
    threshold : float, default=0.1
        Smallest squared amplitude of a product-basis component that is written.

    Returns
    -------
    labels : list of str
        Label of each state, in the order of the columns of ``states``.

    Raises
    ------
    ValueError
        Raised if ``basis`` is not valid.
    """

    # Write the product-basis kets, the first spin varying slowest and each spin from +S down to -S.
    spins = [(mult - 1) / 2 for mult in spin_system.mults]
    grids = np.meshgrid(*[np.arange(S, -S - 1, -1) for S in spins], indexing="ij")
    m_values = np.array(grids).reshape(len(spins), -1).T
    kets = [f"|{', '.join(_fraction(m, signed=True) for m in row)}\\rangle" for row in m_values]
    if basis == "product":
        return [_product_label(states[:, i], kets, threshold) for i in range(states.shape[1])]
    if basis != "coupled":
        raise ValueError("The basis must be 'product' or 'coupled'.")

    # Build the total angular momentum operators.
    components = {
        c: sum(_dense(operator(spin_system, f"I({c}, {n})")) for n in range(spin_system.nspins))
        for c in "xyz"
    }
    F2 = sum(components[c] @ components[c] for c in "xyz")
    Fz = components["z"]

    # Find F and m_F of each state, or fall back to the product basis if they are not definite.
    labels = []
    numbers = []
    for i in range(states.shape[1]):
        v = states[:, i]
        f2 = np.real(v.conj() @ F2 @ v)
        mean_Fz = np.real(v.conj() @ Fz @ v)
        variance = max(np.real(v.conj() @ F2 @ (F2 @ v)) - f2 ** 2, np.real(v.conj() @ Fz @ (Fz @ v)) - mean_Fz ** 2)
        F = (-1 + np.sqrt(1 + 4 * max(f2, 0))) / 2
        if variance < PURITY_TOLERANCE:
            numbers.append((round(2 * F) / 2, round(2 * mean_Fz) / 2))
            labels.append(None)
        else:
            numbers.append(None)
            labels.append(_product_label(v, kets, threshold))

    # Write the |F, m_F> labels, with an index for states that share both numbers.
    for i, number in enumerate(numbers):
        if number is not None:
            total = numbers.count(number)
            index = numbers[:i + 1].count(number)
            subscript = f"_{{{index}}}" if total > 1 else ""
            labels[i] = f"$|{_fraction(number[0])}, {_fraction(number[1], signed=True)}\\rangle{subscript}$"

    return labels
