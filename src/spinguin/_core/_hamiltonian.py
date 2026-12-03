"""
Hamiltonian-construction functions.

This module provides helper functions for constructing Hamiltonian
superoperators from the interactions present in a spin system.
"""

# Imports
from __future__ import annotations

import time
from typing import TYPE_CHECKING, Literal

import numpy as np
from scipy.sparse import csc_array

from spinguin._core._interactions import field_vector, resonance_frequencies
from spinguin._core._la import eliminate_small
from spinguin._core._nmr_isotopes import gamma
from spinguin._core._parameters import parameters
from spinguin._core._status import status
from spinguin._core._superoperators import superoperator
from spinguin._core._validation import require

if TYPE_CHECKING:
    from spinguin._core._spin_system import SpinSystem


def _empty_hamiltonian(spin_system: SpinSystem) -> np.ndarray | csc_array:
    """
    Create an empty Hamiltonian superoperator.

    Parameters
    ----------
    spin_system : SpinSystem
        Spin system whose basis dimension determines
        the size of the Hamiltonian superoperator.

    Returns
    -------
    ndarray or csc_array
        Empty Hamiltonian superoperator.
    """

    # Obtain the Liouville-space dimension from the current basis.
    dim = spin_system.basis.dim

    # Allocate the Hamiltonian in sparse or dense format.
    if parameters.sparse_superoperator:
        return csc_array((dim, dim), dtype=complex)
    return np.zeros((dim, dim), dtype=complex)


def _validate_interactions(
    interactions: list[Literal["zeeman", "chemical_shift", "J_coupling"]],
) -> None:
    """
    Validate the list of requested Hamiltonian interactions.

    Parameters
    ----------
    interactions : list
        Requested interaction labels.
    """

    # Check that each requested interaction appears only once.
    if len(set(interactions)) != len(interactions):
        raise ValueError("Duplicate interactions were specified.")

    # Check that at least one interaction has been requested.
    if len(interactions) == 0:
        raise ValueError(
            "Cannot compute Hamiltonian, as no interactions were specified."
        )
    
    # Define the set of valid interactions
    valid_interactions = ("zeeman", "chemical_shift", "J_coupling")

    # Check that every requested interaction is recognised.
    for interaction in interactions:
        if interaction not in valid_interactions:
            raise ValueError(
                f"Invalid interaction: {interaction}. "
                f"Valid interactions are: {valid_interactions}."
            )


def _sop_H_Z_CS(
    spin_system: SpinSystem,
    side: Literal["comm", "left", "right"],
    zeeman: bool,
    cs: bool,
    B: float | tuple | list | np.ndarray | None,
) -> np.ndarray | csc_array:
    """
    Constructs the Zeeman (bare nucleus-field interaction) and chemical-shift
    (isotropic shielding interaction) contributions to the Hamiltonian
    superoperator. 

    Parameters
    ----------
    spin_system : SpinSystem
        Spin system for which to calculate the Hamiltonian.
    side : {'comm', 'left', 'right'}
        Type of superoperator:

        - 'comm' -- commutation superoperator
        - 'left' -- left multiplication superoperator
        - 'right' -- right multiplication superoperator

    zeeman : bool
        If True, include the Zeeman Hamiltonian.
    cs : bool
        If True, include the chemical-shift Hamiltonian.
    B : float or array-like of length 3 or None
        Static magnetic field in T. See ``field_vector``.

    Returns
    -------
    sop_H : ndarray or csc_array
        Hamiltonian superoperator contribution from the Zeeman interaction and
        the chemical shift.
    """

    # Resolve the magnetic field into its components along x, y and z.
    B_vec = field_vector(B)

    # Initialise the requested Hamiltonian contribution.
    sop_H = _empty_hamiltonian(spin_system)

    # Calculate the requested frequencies per tesla.
    omegas = resonance_frequencies(spin_system, zeeman, cs, B=1.0)

    # Accumulate the single-spin Zeeman and chemical-shift terms, -gamma (1 + delta) B . I.
    for n in range(spin_system.nspins):
        for component, B_component in zip("xyz", B_vec):

            # Components of the field that vanish do not contribute.
            if B_component == 0:
                continue

            # Build the superoperator of the component for the current spin.
            sop_I = superoperator(spin_system, f"I({component}, {n})", side)

            # Add the single-spin contribution to the Hamiltonian.
            sop_H += omegas[n] * B_component * sop_I

    return sop_H


def _sop_H_J(
    spin_system: SpinSystem,
    side: Literal["comm", "left", "right"],
) -> np.ndarray | csc_array:
    """
    Construct the scalar J-coupling (isotropic indirect spin-spin coupling)
    contribution to the Hamiltonian.

    Parameters
    ----------
    spin_system : SpinSystem
        Spin system for which to calculate the Hamiltonian.
    side : {'comm', 'left', 'right'}
        Type of superoperator:

        - 'comm' -- commutation superoperator
        - 'left' -- left multiplication superoperator
        - 'right' -- right multiplication superoperator

    Returns
    -------
    sop_H : ndarray or csc_array
        J-coupling Hamiltonian superoperator contribution.
    """

    # Initialise the J-coupling contribution.
    sop_H = _empty_hamiltonian(spin_system)

    # Accumulate pairwise scalar-coupling terms over unique spin pairs.
    # NOTE: It is assumed that the J-coupling matrix in spin_system.J_couplings
    # contains the coupling constants on the lower triangle.
    for n in range(spin_system.nspins):
        for k in range(n):

            # Obtain the coupling constant and skip uncoupled pairs.
            J = spin_system.J_couplings[n][k]
            if J == 0:
                continue

            # Build the required operator products.
            IzIz = superoperator(spin_system, f"I(z,{n})*I(z,{k})", side)
            IpIm = superoperator(spin_system, f"I(+,{n})*I(-,{k})", side)
            ImIp = superoperator(spin_system, f"I(-,{n})*I(+,{k})", side)

            # Add the isotropic scalar-coupling term for the spin pair.
            sop_H += 2 * np.pi * J * (IzIz + 1 / 2 * (IpIm + ImIp))

    return sop_H


def rotating_frame_irradiation_hamiltonian(
    spin_system: SpinSystem,
    isotope: str,
    B1: float,
    phase: float=0,
    side: Literal["comm", "left", "right"]="comm",
) -> np.ndarray | csc_array:
    """
    Construct the rotating-frame Hamiltonian for continuous-wave transverse
    irradiation of all spins of the given isotope. The Hamiltonian is defined
    as

    $$
    H_rf = w1 * sum_k [cos(phase) * I_x(k) + sin(phase) * I_y(k)],
    $$

    where the sum runs over the spins of the irradiated isotope and the
    nutation frequency w1 = |gamma| * B1 / 2 is positive for both signs of
    the gyromagnetic ratio gamma. Irradiation with a given phase for time t
    therefore produces the same rotation as `pulse()` with the corresponding
    transverse operator and the angle w1 * t. For gamma < 0, the phase equals
    the phase of the laboratory-frame field B1 * cos(W * t + phase). For
    gamma > 0, the x component of the laboratory-frame field is reversed with
    respect to this convention.

    NOTE:
    The Hamiltonian is time-independent only in the frame that rotates at the
    irradiation frequency. The Liouvillian must therefore be transformed with
    `rotating_frame()`, using the irradiation frequency as the centre
    frequency of the irradiated isotope, before the irradiation Hamiltonian is
    added, for example ``L = rotating_frame(...) - 1j * H_rf``. Transforming
    the propagator with `propagator_to_rotframe()` is not compatible with
    irradiation. The rotating-wave approximation is assumed, and the
    irradiation field is taken to be linearly polarised, so that only its
    co-rotating component of amplitude B1/2 is retained. Spins of other
    isotopes are not irradiated. A relaxation superoperator calculated with
    Redfield theory does not include the effect of the irradiation on the
    relaxation, which is valid when w1 is much smaller than the inverse of the
    rotational correlation time.

    Parameters
    ----------
    spin_system : SpinSystem
        Spin system for which the irradiation Hamiltonian is constructed.
    isotope : str
        Isotope whose spins are irradiated (e.g. '1H').
    B1 : float
        Amplitude of the linearly polarised transverse irradiation field in T.
    phase : float, default=0
        Phase angle of the irradiation in degrees.
    side : {'comm', 'left', 'right'}
        Type of superoperator:

        - 'comm' -- commutation superoperator (default)
        - 'left' -- left multiplication superoperator
        - 'right' -- right multiplication superoperator

    Returns
    -------
    H_rf : ndarray or csc_array
        Irradiation Hamiltonian superoperator.

    Raises
    ------
    ValueError
        Raised if the irradiated isotope is not present in the spin system.
    """

    # Ensure that the basis has been built before constructing the Hamiltonian.
    require(
        spin_system,
        "basis.basis",
        "constructing the irradiation Hamiltonian",
    )

    # Check that the irradiated isotope exists in the spin system.
    if isotope not in spin_system.isotopes:
        raise ValueError(
            f"Isotope {isotope} is not present in the spin system."
        )

    # Convert the irradiation phase angle from degrees to radians.
    phase = phase * np.pi / 180

    # Calculate the nutation frequency of the co-rotating field component, which
    # is positive for both signs of the gyromagnetic ratio.
    omega_1 = 1 / 2 * B1 * abs(gamma(isotope, "rad/s"))

    # Construct the transverse superoperators for all spins of the isotope.
    Ix = superoperator(spin_system, f"I(x, {isotope})", side)
    Iy = superoperator(spin_system, f"I(y, {isotope})", side)

    # Combine the transverse superoperators according to the irradiation phase.
    sop_H = omega_1 * (np.cos(phase)*Ix + np.sin(phase)*Iy)

    # Remove very small values to improve sparsity and numerical cleanliness.
    eliminate_small(sop_H, parameters.zero_hamiltonian)

    # Notify the user of the completion of the irradiation Hamiltonian construction.
    status("Irradiation Hamiltonian constructed.\n")

    return sop_H


def hamiltonian(
    spin_system: SpinSystem,
    interactions: list[
        Literal["zeeman", "chemical_shift", "J_coupling"]
    ] = ["zeeman", "chemical_shift", "J_coupling"],
    side: Literal["comm", "left", "right"] = "comm",
    B: float | tuple | list | np.ndarray | None = None,
) -> np.ndarray | csc_array:
    """
    Construct the Hamiltonian superoperator for a spin system.

    Parameters
    ----------
    spin_system : SpinSystem
        Spin system for which the Hamiltonian is constructed.
    interactions : list, default=["zeeman", "chemical_shift", "J_coupling"]
        Interactions to include in the Hamiltonian. The available options are:

        - 'zeeman' -- Zeeman interaction
        - 'chemical_shift' -- Isotropic chemical shift
        - 'J_coupling' -- Scalar J-coupling
        
    side : {'comm', 'left', 'right'}
        Type of superoperator:

        - 'comm' -- commutation superoperator (default)
        - 'left' -- left multiplication superoperator
        - 'right' -- right multiplication superoperator

    B : float or array-like of length 3, default=None
        Static magnetic field in T. A scalar is the component along z and an array holds the components along x, y
        and z. The Zeeman and chemical-shift terms are ``-gamma (1 + delta) B . I`` for each spin. If None,
        ``parameters.magnetic_field`` is used along z.

    Returns
    -------
    H : ndarray or csc_array
        Hamiltonian superoperator.
    """

    # Record the start time for status reporting.
    time_start = time.time()
    status("Constructing the Hamiltonian...")

    # Ensure that the basis has been built before constructing the Hamiltonian.
    require(spin_system, "basis.basis", "constructing the Hamiltonian")

    # Validate the list of requested interactions.
    _validate_interactions(interactions)

    # Initialise the full Hamiltonian superoperator.
    sop_H = _empty_hamiltonian(spin_system)

    # Add the Zeeman and chemical-shift contributions if requested.
    zeeman = "zeeman" in interactions
    cs = "chemical_shift" in interactions
    if zeeman or cs:
        sop_H += _sop_H_Z_CS(spin_system, side, zeeman, cs, B)

    # Add the scalar J-coupling contribution if requested.
    if "J_coupling" in interactions:
        sop_H += _sop_H_J(spin_system, side)

    # Remove very small values to improve sparsity and numerical cleanliness.
    eliminate_small(sop_H, parameters.zero_hamiltonian)

    # Report the completion of the Hamiltonian construction.
    status(
        f"Hamiltonian constructed in {time.time() - time_start:.4f} "
        "seconds.\n"
    )

    return sop_H