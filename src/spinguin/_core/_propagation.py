"""
Time-propagation utilities for Hilbert-space and Liouville-space simulations.

The module contains helpers for constructing time propagators, pulse
superoperators, and rotating-frame propagators used in spin-dynamics
simulations.
"""

from __future__ import annotations

import time
import warnings
from typing import TYPE_CHECKING, Literal

import numpy as np
import scipy.sparse as sp

from spinguin._core._hide_prints import HidePrints
from spinguin._core._la import expm
from spinguin._core._parameters import parameters
from spinguin._core._specutils import offset_to_chemical_shift
from spinguin._core._status import status
from spinguin._core._superoperators import superoperator
from spinguin._core._utils import projections
from spinguin._core._validation import require

if TYPE_CHECKING:
    from spinguin._core._spin_system import SpinSystem


def propagator(
    L: np.ndarray | sp.csc_array,
    t: float,
) -> np.ndarray | sp.csc_array:
    """
    Construct the time propagator ``exp(L*t)``.

    Parameters
    ----------
    L : ndarray or csc_array
        Liouvillian superoperator, ``L = -iH - R + K``.
    t : float
        Time step of the simulation in seconds.

    Returns
    -------
    P : ndarray or csc_array
        Time propagator ``exp(L*t)``.
    """

    # Report the start of the propagator construction.
    status("Constructing the time propagator...")
    time_start = time.time()

    # Evaluate the propagator from the Liouvillian matrix exponential.
    P = expm(L * t, parameters.zero_propagator)

    # Determine the density of the propagator for storage selection.
    if sp.issparse(P):
        density = P.nnz / (P.shape[0] ** 2)
    else:
        density = np.count_nonzero(P) / (P.shape[0] ** 2)
    status(f"Propagator density: {100 * density:.4f}%")

    # Convert sparse propagators to dense form if they are sufficiently full.
    if sp.issparse(P) and density > parameters.propagator_density:
        status(
            "Propagator density exceeds threshold. "
            "Converting from sparse to dense array..."
        )
        P = P.toarray()

    # Convert dense propagators to sparse form if they are sufficiently empty.
    elif not sp.issparse(P) and density < parameters.propagator_density:
        status(
            "Propagator density below threshold. "
            "Converting from dense to sparse array..."
        )
        P = sp.csc_array(P)

    # Report the completion of the propagator construction.
    status(f"Completed in {time.time() - time_start:.4f} seconds.\n")

    return P


def pulse(
    spin_system: SpinSystem,
    operator: str,
    angle: float,
) -> np.ndarray | sp.csc_array:
    """
    Construct a pulse superoperator that acts from the left on a state.

    Parameters
    ----------
    spin_system : SpinSystem
        Spin system for which the pulse superoperator is created.
    operator : str
        Operator definition of the pulse. The supported syntax is summarised
        below:

        - Cartesian or ladder operator at specific index, for all spins, or for
          all spins of the same isotope::

            operator = "I(component, index)"
            operator = "I(component)"
            operator = "I(component, isotope)"

        - Spherical tensor operator at specific index, for all spins, or for
          all spins of the same isotope::

            operator = "T(l, q, index)"
            operator = "T(l, q)"
            operator = "T(l, q, isotope)"

        - Product operators::

            operator = "I(component1, index1) * I(component2, index2)"

        - Sum of operators::

            operator = "I(component1, index1) + I(component2, index2)"

        - Unit operators are ignored in the input. These are identical::

            operator = "E * I(component, index)"
            operator = "I(component, index)"

        Special case: An empty `operator` string is considered as unit operator.

        Whitespace will be ignored in the input.

        NOTE: Python indexing starting from 0 is used.
    angle : float
        Pulse angle in degrees.

    Returns
    -------
    P : ndarray or csc_array
        Pulse superoperator.

    Warns
    -----
    UserWarning
        Raised if the pulse is generated from a product operator, which does
        not straightforwardly correspond to a rotation operator.
    """
    # Ensure that the working basis has been constructed.
    require(spin_system, "basis.basis", "constructing pulse superoperators")

    # Report the start of the pulse-superoperator construction.
    time_start = time.time()
    status("Constructing the pulse superoperator...")

    # Warn if the requested pulse uses a product operator.
    if '*' in operator:
        warnings.warn("Using a product operator to define a pulse does not "
                      "straightforwardly correspond to a rotation operator.")

    # Construct the commutation superoperator for the pulse generator.
    op = superoperator(spin_system, operator, side="comm")

    # Convert the pulse angle from degrees to radians.
    angle = angle * np.pi / 180

    # Evaluate the pulse propagator while silencing nested status messages.
    with HidePrints():
        P = expm(-1j * angle * op, parameters.zero_pulse)

    # Report the completion of the pulse-superoperator construction.
    status(f"Completed in {time.time() - time_start:.4f} seconds.\n")

    return P


def _frame_diagonal(
    spin_system: SpinSystem,
    centers: np.ndarray,
    B: float | None=None,
) -> np.ndarray:
    """
    Return the diagonal of the commutation superoperator of the frame Hamiltonian, the frequencies in rad/s by which
    the basis states turn in a frame where each spin rotates at the frequency of its reference shift.

    The frame Hamiltonian is ``sum_n omega_n I_z(n)`` with ``omega_n = -gamma_n B (1 + delta_n 1e-6)``. Its
    commutation superoperator is diagonal in the spherical-tensor basis, where the element of a basis state is the
    sum of ``q_n omega_n`` over its spins.

    Parameters
    ----------
    spin_system : SpinSystem
        Spin system whose basis is used.
    centers : ndarray
        Reference chemical shift of each spin in ppm.
    B : float, default=None
        Magnetic field along z in T. If None, ``parameters.magnetic_field`` is used.

    Returns
    -------
    omega : ndarray
        Frequencies of the basis states in rad/s.
    """

    # Use the global magnetic field if no field is given.
    if B is None:
        require(parameters, "magnetic_field", "building the rotating frame")
        B = parameters.magnetic_field

    # Combine the frame frequencies of the spins with the projections of the basis states.
    omegas = -spin_system.gammas * B * (1 + np.asarray(centers)*1e-6)

    return projections(spin_system.basis.basis) @ omegas


def propagator_to_rotframe(
    spin_system: SpinSystem,
    P: np.ndarray | sp.csc_array,
    t: float,
    center_frequencies: dict[str, float] | None=None,
    unit: Literal["ppm", "Hz"]="ppm",
) -> np.ndarray | sp.csc_array:
    """
    Transform a time propagator to the rotating frame defined by the
    center frequencies (Zeeman + chemical shift interactions)
    of each spin.

    Parameters
    ----------
    spin_system : SpinSystem
        Spin system whose time propagator is transformed.
    P : ndarray or csc_array
        Time propagator in the laboratory frame.
    t : float
        Time step of the propagator in seconds.
    center_frequencies : dict, default=None
        Dictionary of centre frequencies for each isotope, in the unit given
        by ``unit``. Isotopes not in the dictionary are put in a frame that
        rotates at their frequency at zero chemical shift.
    unit : {'ppm', 'Hz'}, default='ppm'
        Unit of the centre frequencies. A centre frequency in Hz is the offset
        from the reference frequency at zero chemical shift, positive in the
        direction of increasing chemical shift (see
        ``offset_to_chemical_shift``).

    Returns
    -------
    P_rot : ndarray or csc_array
        Time propagator transformed into the rotating frame.

    Raises
    ------
    ValueError
        Raised if ``unit`` is invalid, or if ``unit`` is ``'Hz'`` and the magnetic field is zero. At zero field, the
        default ``'ppm'`` leaves the propagator in the laboratory frame.
    """

    # Replace a missing centre-frequency dictionary with an empty mapping.
    if center_frequencies is None:
        center_frequencies = {}

    # Convert centre frequencies given in Hz to the chemical-shift scale.
    if unit == "Hz":
        center_frequencies = {
            isotope: offset_to_chemical_shift(center_frequency, isotope)
            for isotope, center_frequency in center_frequencies.items()
        }
    elif unit != "ppm":
        raise ValueError("Invalid value for 'unit'. Must be 'ppm' or 'Hz'.")

    # Report the start of the rotating-frame transformation.
    status("Applying rotating frame transformation...")
    time_start = time.time()

    # Assemble the isotope-dependent centre-frequency array.
    center = np.zeros(spin_system.nspins)
    for spin in range(spin_system.nspins):
        isotope = spin_system.isotopes[spin]
        if isotope in center_frequencies:
            center[spin] = center_frequencies[isotope]

    # The frame Hamiltonian is diagonal in the basis, so its propagator is the diagonal of phase factors.
    omega = _frame_diagonal(spin_system, center)
    expm_H0t = sp.diags_array(np.exp(1j * omega * t), format="csc")

    # Left-transform the laboratory-frame propagator into the rotating frame.
    P_rot = expm_H0t @ P

    # Report the completion of the rotating-frame transformation.
    status(f"Completed in {time.time() - time_start:.4f} seconds.\n")

    return P_rot