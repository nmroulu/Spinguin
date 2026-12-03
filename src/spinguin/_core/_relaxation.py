"""
Relaxation-theory functions for Spinguin spin-dynamics simulations.

This module provides helper functions for constructing phenomenological and
Redfield relaxation superoperators together with supporting routines for
interaction tensors and different motional models. 
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Literal

import numpy as np
import scipy.constants as const
import scipy.sparse as sp
from scipy.special import elliprd

from spinguin._core._hamiltonian import hamiltonian
from spinguin._core._hide_prints import HidePrints
from spinguin._core._interactions import (
    dd_coupling_tensors,
    field_vector,
    Q_intr_tensors,
    resonance_frequencies,
    shielding_intr_tensors,
)
from spinguin._core._la import (
    auxiliary_matrix_expm,
    cartesian_tensor_to_spherical_tensor,
    decompose_matrix,
    eliminate_small,
    expm,
    rotation_matrix_to_align_axes,
)
from spinguin._core._operators import op_Sx, op_Sy, op_Sz
from spinguin._core._parameters import parameters
from spinguin._core._status import status
from spinguin._core._superoperators import sop_T_coupled, superoperator
from spinguin._core._utils import parse_operator_string, projections
from spinguin._core._validation import require

if TYPE_CHECKING:
    from spinguin._core._spin_system import SpinSystem

def tau_c_l(tau_c: float | np.ndarray, l: int) -> float | np.ndarray:
    """
    Calculate the rank-dependent rotational correlation time from the
    "molecular tumbling" correlation time, which is commonly used in
    NMR literature but actually refers to the rank-2 correlation time.

    This function is used to convert the input molecular correlation
    time to the rank-dependent correlation times required for the relaxation
    superoperator construction. 

    The expression applies to anisotropic rotationally modulated interactions
    with ``l > 0``.

    Source: Eq. 70 from Hilla & Vaara: Rela2x: Analytic and automatic NMR
    relaxation theory
    https://doi.org/10.1016/j.jmr.2024.107828

    Parameters
    ----------
    tau_c : float or ndarray
        Rotational correlation time.
    l : int
        Interaction rank.

    Returns
    -------
    t_cl : float or ndarray
        Rotational correlation time for the given rank.

    Raises
    ------
    ValueError
        Raised if ``l`` is zero.
    """

    # Evaluate the rank-dependent correlation time for anisotropic motion.
    if l != 0:
        t_cl = 6 * tau_c / (l * (l + 1))

    # Reject the undefined isotropic ``l = 0`` case explicitly.
    else:
        raise ValueError("Rank l must be different from 0 in tau_c_l().")
    
    return t_cl


def rotational_diffusion_constant_SED(
    T: float,
    eta: float,
    r: float | np.ndarray,
) -> float | np.ndarray:
    """
    Calculate the rotational diffusion constant from the SED relation.

    Parameters
    ----------
    T : float
        Temperature in Kelvin.
    eta : float
        Solvent viscosity in Pa·s.
    r : float or ndarray
        Effective radius of the molecule in Ångströms (Å).

    Returns
    -------
    D_r : float or ndarray
        Rotational diffusion constant in units of 1/s.
    """
    # Convert the effective radius from ångströms to metres.
    r_meters = r * 1e-10

    # Evaluate the Stokes-Einstein-Debye rotational diffusion constant.
    D_r = const.k * T / (8 * np.pi * eta * r_meters**3)

    return D_r

def rotational_correlation_time(
    l: int,
    D_r: float | np.ndarray,
) -> float | np.ndarray:
    """
    Calculate the rotational correlation time for a given rank.

    Parameters
    ----------
    l : int
        Interaction rank.
    D_r : float or ndarray
        Rotational diffusion constant in units of 1/s.

    Returns
    -------
    tau_c : float or ndarray
        Rotational correlation time for the given rank in seconds.
    """
    # Evaluate the rotational correlation time for the given rank.
    tau_c = 1 / (l * (l + 1) * D_r)

    return tau_c

def rotational_correlation_time_SED(
    T: float,
    eta: float,
    r: float | np.ndarray,
    l: int,
) -> float | np.ndarray:
    """
    Calculate the rotational correlation time from the SED relation.

    Parameters
    ----------
    T : float
        Temperature in Kelvin.
    eta : float
        Solvent viscosity in Pa·s.
    r : float or ndarray
        Effective radius of the molecule in Ångströms (Å).
    l : int
        Rank of the tensor.

    Returns
    -------
    tau_c : float or ndarray
        Rotational correlation time for the given rank in seconds.
    """
    # Calculate the rotational diffusion constant using the SED relation.
    D_r = rotational_diffusion_constant_SED(T, eta, r)

    # Convert the diffusion constant to a rank-dependent correlation time.
    tau_c = rotational_correlation_time(l, D_r)

    return tau_c

def Perrin_integrals(
    a_x: float,
    a_y: float,
    a_z: float,
) -> tuple[float, float, float]:
    """
    Calculate the Perrin integrals for an ellipsoid.

    The integral ``P = int_0^inf ds / [(a_x^2 + s) Delta(s)]``, with
    ``Delta(s) = sqrt((a_x^2 + s)(a_y^2 + s)(a_z^2 + s))``, and the analogous
    integrals ``Q`` and ``R`` are evaluated exactly with the Carlson symmetric
    elliptic integral of the second kind, ``P = 2/3 R_D(a_y^2, a_z^2, a_x^2)``.

    Parameters
    ----------
    a_x : float
        Semi-axis a_x of the ellipsoid in units of Å.
    a_y : float
        Semi-axis a_y of the ellipsoid in units of Å.
    a_z : float
        Semi-axis a_z of the ellipsoid in units of Å.

    Returns
    -------
    P : float
        Perrin P integral for the ellipsoid.
    Q : float
        Perrin Q integral for the ellipsoid.
    R : float
        Perrin R integral for the ellipsoid.
    """
    # Evaluate the three integrals as Carlson elliptic integrals.
    P = 2/3 * elliprd(a_y**2, a_z**2, a_x**2)
    Q = 2/3 * elliprd(a_z**2, a_x**2, a_y**2)
    R = 2/3 * elliprd(a_x**2, a_y**2, a_z**2)

    return P, Q, R

def Perrin_factors(
    a_x: float,
    a_y: float,
    a_z: float,
) -> np.ndarray:
    """
    Calculate the Perrin factors for an ellipsoid.

    Parameters
    ----------
    a_x : float
        Semi-axis a_x of the ellipsoid in units of Å.
    a_y : float
        Semi-axis a_y of the ellipsoid in units of Å.
    a_z : float
        Semi-axis a_z of the ellipsoid in units of Å.

    Returns
    -------
    factors : ndarray
        Array containing the Perrin factors for the x, y, and z axes.
    """
    # Evaluate the Perrin integrals for the ellipsoid.
    P, Q, R = Perrin_integrals(a_x, a_y, a_z)

    # Convert the integrals to rotational friction factors along each axis.
    f_x = (a_y**2 + a_z**2) / (a_y**2 * Q + a_z**2 * R)
    f_y = (a_x**2 + a_z**2) / (a_z**2 * R + a_x**2 * P)
    f_z = (a_x**2 + a_y**2) / (a_x**2 * P + a_y**2 * Q)

    return np.array([f_x, f_y, f_z])

def rotational_diffusion_constants_Perrin(
    T: float,
    eta: float,
    a_x: float,
    a_y: float,
    a_z: float,
) -> np.ndarray:
    """
    Calculate Perrin rotational diffusion constants along the principal axes.

    Parameters
    ----------
    T : float
        Temperature in Kelvin.
    eta : float
        Solvent viscosity in Pa·s.
    a_x : float
        Semi-axis a_x of the ellipsoid in units of Å.
    a_y : float
        Semi-axis a_y of the ellipsoid in units of Å.
    a_z : float
        Semi-axis a_z of the ellipsoid in units of Å.

    Returns
    -------
    D_rs : ndarray
        Rotational diffusion constants along the principal axes in units of 1/s.
    """
    # Evaluate the Perrin factors for the ellipsoid.
    perrin_factors = Perrin_factors(a_x, a_y, a_z)

    # Convert the Perrin factors from ``Å^3`` to ``m^3``.
    perrin_factors *= 1e-30

    # Convert the Perrin factors to rotational diffusion constants.
    D_rs = (const.k * T / perrin_factors) / (16 * np.pi * eta / 3)

    return D_rs

def rotational_correlation_times_Perrin(
    semi_axes: np.ndarray,
    T: float,
    eta: float,
    l: int,
) -> np.ndarray:
    """
    Calculate Perrin rotational correlation times for a given tensor rank.

    Parameters
    ----------
    semi_axes : ndarray
        Semi-axes of the ellipsoid in Å along the principal axes, for example
        `Molecule.semi_axes`.
    T : float
        Temperature in Kelvin.
    eta : float
        Solvent viscosity in Pa·s.
    l : int
        Rank of the tensor (must be greater than 0).

    Returns
    -------
    tau_cs : ndarray
        Rotational correlation times ``1/(l(l+1) D_i)`` about the three
        principal axes in seconds.
    """
    # Calculate the principal-axis rotational diffusion constants.
    D_rs = rotational_diffusion_constants_Perrin(
        T,
        eta,
        semi_axes[0],
        semi_axes[1],
        semi_axes[2],
    )

    # Convert the diffusion constants to rank-dependent correlation times.
    tau_cs = rotational_correlation_time(l, D_rs)

    return tau_cs

def _rot_diff_gen(spin_system: SpinSystem) -> dict:
    """
    Generate the rotational diffusion generator for a spin system.

    Parameters
    ----------
    spin_system : SpinSystem
        Spin system for which the rotational diffusion generator is going to
        be generated.
    
    Returns
    -------
    G : dict
        Rotational diffusion generator for ranks l = 1 and l = 2 (keys). The
        values are 3x3 and 5x5 NumPy arrays, respectively.
    """
    # Report the start of the rotational-diffusion calculation.
    status("Calculating the rotational diffusion generator...")
    time_start = time.time()

    # Obtain the rotational correlation time specification.
    tau_c = spin_system.relaxation.tau_c
    
    # Initialise the dictionary that stores the generators by rank.
    G = {}

    # Build the rotational diffusion generator for each relevant rank.
    for l in [1, 2]:

        # Construct the rank-``l`` angular momentum operators.
        Jx = op_Sx(l)
        Jy = op_Sy(l)
        Jz = op_Sz(l)

        # Convert sparse operators to dense arrays for matrix products.
        if parameters.sparse_operator:
            Jx = Jx.toarray()
            Jy = Jy.toarray()
            Jz = Jz.toarray()

        # Convert the input correlation times to the current tensor rank.
        tau_cl = tau_c_l(tau_c, l)

        # Assemble the isotropic rotational diffusion generator.
        if np.isscalar(tau_c):
            D = 1 / (tau_cl * l * (l + 1))
            G[l] = D * (Jx @ Jx + Jy @ Jy + Jz @ Jz)

        # Assemble the anisotropic rotational diffusion generator, which includes the symmetric top.
        else:
            D1 = 1 / (tau_cl[0] * l * (l + 1))
            D2 = 1 / (tau_cl[1] * l * (l + 1))
            D3 = 1 / (tau_cl[2] * l * (l + 1))
            G[l] = D1 * Jx @ Jx + D2 * Jy @ Jy + D3 * Jz @ Jz

    # Report the completion of the rotational-diffusion calculation.
    status(f"Completed in {time.time() - time_start:.4f} seconds.\n")

    return G

def _process_interaction_tensor(
    V: np.ndarray,
    R: np.ndarray,
    dge: dict,
    anti: bool,
) -> dict:
    """
    Decompose an interaction tensor into rotational-diffusion components.

    The first key of the returned dictionary is the interaction rank ``l`` and
    the second key is the component ``p`` associated with the eigenvectors of
    the rotational diffusion generator. Ranks with negligible norm are omitted.

    Parameters
    ----------
    V : ndarray
        Cartesian interaction tensor.
    R : ndarray
        Rotation matrix whose columns are the rotational principal axes in the
        laboratory frame. The tensor is transformed to the principal-axis frame
        as ``R.T @ V @ R``. For isotropic rotational diffusion, R is a unit
        matrix.
    dge : dict
        Eigenvectors of the rotational diffusion generator for ranks l = 1 and
        l = 2 (keys).
    anti : bool
        Defines whether to return antisymmetric part.

    Returns
    -------
    V_lp : dict
        Interaction tensor as a dictionary of dictionaries. The first keys are
        the interaction rank ``l``, and the second keys are the components
        ``p``.
    """
    # Initialise the dictionary that stores the rank-resolved tensor parts.
    V_lp = {}

    # Decompose the Cartesian tensor into antisymmetric and symmetric parts.
    _, V1, V2 = decompose_matrix(V)

    # Retain only tensor parts whose norm exceeds the interaction threshold.
    if anti and np.linalg.norm(V1, ord=2) > parameters.zero_interaction:
        V_lp[1] = {}
    if np.linalg.norm(V2, ord=2) > parameters.zero_interaction:
        V_lp[2] = {}

    # Return immediately if no tensor part survives the threshold.
    if len(V_lp) == 0:
        return V_lp

    # Rotate the tensor into the rotational principal-axis frame.
    V = R.T @ V @ R

    # Express the rotated tensor in spherical tensor notation.
    V = cartesian_tensor_to_spherical_tensor(V)

    # Project the tensor components onto the diffusion-generator eigenbasis.
    for l in V_lp.keys():
        for p in range(2 * l + 1):
            V_lp[l][p] = sum(
                V[l, m] * dge[l][l - m, p]
                for m in range(-l, l + 1)
            )

    return V_lp

def _process_interactions(spin_system: SpinSystem, dge: dict, B: float | None=None) -> dict:
    """
    Collect and rank-sort all relevant interaction tensors.

    Interaction tensors whose norm falls below the global threshold are
    disregarded.

    Parameters
    ----------
    spin_system : SpinSystem
        SpinSystem whose interactions are to be processed.
    dge : dict
        Eigenvectors of the rotational diffusion generator for ranks l = 1 and
        l = 2 (keys).
    B : float, default=None
        Magnitude of the magnetic field in T, along z. If None, ``parameters.magnetic_field`` is used.

    Returns
    -------
    interactions : dict
        A dictionary where the interactions are organized by rank ``l``. The
        values are lists containing all interactions with meaningful
        strength. The interactions are tuples in the format::
        
            (interaction, spin_1, spin_2, tensor).
    """
    # Report the start of the interaction processing.
    status("Processing interactions for relaxation...")
    time_start = time.time()

    # Determine whether isotropic or anisotropic rotational diffusion is used.
    iso = np.isscalar(spin_system.relaxation.tau_c)

    # Build the rotation from the laboratory frame to the rotational axes.
    if iso:
        R = np.eye(3)
    else:
        rot_principal_axes = spin_system.relaxation.molecule.principal_axes
        lab_frame = np.eye(3)
        R = rotation_matrix_to_align_axes(lab_frame, rot_principal_axes.T)

    # Initialise the dictionary of interactions grouped by tensor rank.
    interactions = {1: [], 2: []}

    # Process all dipole-dipole interaction tensors.
    if spin_system.xyz is not None:

        # Get the dipole-dipole coupling tensors.
        dd_tensors = dd_coupling_tensors(spin_system)

        # Add all non-negligible dipole-dipole interaction components.
        for spin_1 in range(spin_system.nspins):
            for spin_2 in range(spin_1):
                V = dd_tensors[spin_1, spin_2]
                V = _process_interaction_tensor(V, R, dge, anti=False)
                for l in V.keys():
                    interactions[l].append(("DD", spin_1, spin_2, V[l]))

    # Process all shielding interaction tensors.
    if np.any(spin_system.shielding):

        # Get the shielding interaction tensors.
        sh_tensors = shielding_intr_tensors(spin_system, B)

        # Choose whether the antisymmetric CSA contribution is retained.
        anti = spin_system.relaxation.antisymmetric
        
        # Add all non-negligible shielding interaction components.
        for spin_1 in range(spin_system.nspins):
            V = sh_tensors[spin_1]
            V = _process_interaction_tensor(V, R, dge, anti=anti)
            for l in V.keys():
                interactions[l].append(("CSA", spin_1, None, V[l]))

    # Process all quadrupolar interaction tensors.
    if np.any(spin_system.efg):

        # Get the quadrupolar interaction tensors.
        q_tensors = Q_intr_tensors(spin_system)

        # Add all non-negligible quadrupolar interaction components.
        for spin_1 in range(spin_system.nspins):
            if spin_system.spins[spin_1] > 1 / 2:
                V = q_tensors[spin_1]
                V = _process_interaction_tensor(V, R, dge, anti=False)
                for l in V.keys():
                    interactions[l].append(("Q", spin_1, None, V[l]))

    # Remove ranks for which no interaction survived the threshold.
    for l in [1, 2]:
        if len(interactions[l]) == 0:
            del interactions[l]

    # Report the completion of the interaction processing.
    status(f"Completed in {time.time() - time_start:.4f} seconds.\n")

    return interactions

def _get_sop_T(
    spin_system: SpinSystem,
    l: int,
    q: int,
    interaction_type: Literal["CSA", "Q", "DD"],
    spin_1: int,
    spin_2: int | None = None,
) -> np.ndarray | sp.csc_array:
    """
    Calculate the coupled spherical tensor superoperator for one interaction.

    Parameters
    ----------
    spin_system : SpinSystem
        SpinSystem object containing the basis and spins information.
    l : int
        Operator rank.
    q : int
        Operator projection.
    interaction_type : {'CSA', 'Q', 'DD'}
        Describes the interaction type. Possible options are "CSA", "Q", and
        "DD", which stand for chemical shift anisotropy, quadrupolar coupling,
        and dipole-dipole coupling, respectively.
    spin_1 : int
        Index of the first spin.
    spin_2 : int, optional
        Index of the second spin. Leave empty for single-spin interactions
        (e.g., CSA).

    Returns
    -------
    sop : ndarray or csc_array
        Coupled spherical tensor superoperator of rank ``l`` and projection
        ``q``.
    """

    # Construct the superoperator for single-spin linear interactions.
    if interaction_type == "CSA":
        sop = sop_T_coupled(spin_system, l, q, spin_1)

    # Construct the superoperator for single-spin quadratic interactions.
    elif interaction_type == "Q":
        sop = superoperator(spin_system, f"T({l},{q},{spin_1})")

    # Construct the superoperator for two-spin bilinear interactions.
    elif interaction_type == "DD":
        sop = sop_T_coupled(spin_system, l, q, spin_1, spin_2)

    # Reject unsupported interaction labels explicitly.
    else:
        raise ValueError(
            f"Invalid interaction type '{interaction_type}' for relaxation "
            "superoperator. Possible options are 'CSA', 'Q', and 'DD'."
        )

    return sop

# TODO
def sop_R_random_field() -> None:
    """
    Placeholder for a random-field relaxation superoperator.
    """

    # This functionality has not yet been implemented.
    return None

def _sop_R_phenomenological(
    basis: np.ndarray,
    R1: np.ndarray,
    R2: np.ndarray,
) -> np.ndarray | sp.csc_array:
    """
    Construct the phenomenological relaxation superoperator.

    Parameters
    ----------
    basis : ndarray
        A 2-dimensional array containing the basis set that contains sequences
        of integers describing the Kronecker products of irreducible spherical
        tensors.
    R1 : ndarray
        A one-dimensional array containing the longitudinal relaxation rates
        in 1/s for each spin. For example: ``np.array([1.0, 2.0, 2.5])``.
    R2 : ndarray
        A one-dimensional array containing the transverse relaxation rates
        in 1/s for each spin. For example: ``np.array([2.0, 4.0, 5.0])``.

    Returns
    -------
    sop_R : ndarray or csc_array
        Relaxation superoperator.
    """

    # Report the start of the phenomenological relaxation construction.
    time_start = time.time()
    status("Constructing the phenomenological relaxation superoperator...")

    # Sum the rates of the spins in each basis state, the longitudinal rate for a spin with projection zero and the
    # transverse rate otherwise. Unit operators do not relax.
    q = projections(basis)
    nonunit = basis != 0
    rates = (nonunit & (q == 0)) @ np.asarray(R1, dtype=float) + (nonunit & (q != 0)) @ np.asarray(R2, dtype=float)

    # Place the rates on the diagonal of the relaxation superoperator.
    if parameters.sparse_superoperator:
        sop_R = sp.diags_array(rates, format="csc")
    else:
        sop_R = np.diag(rates)

    # Report the completion of the phenomenological construction.
    status(f"Completed in {time.time() - time_start:.4f} seconds.\n")

    return sop_R

def _sop_R_sr2k(
    spin_system: SpinSystem,
    R: sp.csc_array,
    B: float | None=None,
) -> np.ndarray | sp.csc_array:
    """
    Calculate scalar relaxation of the second kind from Abragam's formula.

    The quadrupolar nuclei stay in the spin system, so their relaxation and J couplings already produce the same
    relaxation in the spin dynamics. Adding this contribution therefore counts it twice.

    Parameters
    ----------
    spin_system : SpinSystem
        SpinSystem for which the SR2K contribution is to be calculated.
    R : ndarray or csc_array
        Relaxation superoperator without scalar relaxation of the second kind.
    B : float, default=None
        Magnitude of the magnetic field in T, along z. If None, ``parameters.magnetic_field`` is used.

    Returns
    -------
    R : ndarray or csc_array
        Relaxation superoperator containing only the contribution from scalar
        relaxation of the second kind.
    """

    # Report the start of the SR2K calculation.
    status("Processing scalar relaxation of the second kind...")
    time_start = time.time()

    # Build a lookup dictionary for rapid basis-state indexing.
    basis_lookup = {
        tuple(row): idx
        for idx, row in enumerate(spin_system.basis.basis)
    }

    # Initialise the target-spin longitudinal and transverse rates.
    R1 = np.zeros(spin_system.nspins)
    R2 = np.zeros(spin_system.nspins)

    # Identify all quadrupolar nuclei in the spin system.
    quadrupolar = [
        i
        for i, spin in enumerate(spin_system.spins)
        if spin > 0.5
    ]

    # Calculate the resonance frequencies for all spins.
    omegas = resonance_frequencies(spin_system, zeeman=True, cs=True, B=B)
    
    # Accumulate SR2K contributions from each quadrupolar nucleus.
    for quad in quadrupolar:

        # Find the operator definitions of the longitudinal and transverse
        # states
        op_def_z, _ = parse_operator_string(spin_system, f"I(z, {quad})")
        op_def_p, _ = parse_operator_string(spin_system, f"I(+, {quad})")

        # Convert operator definitions to tuples for dictionary lookup.
        op_def_z = tuple(op_def_z[0])
        op_def_p = tuple(op_def_p[0])

        # Locate the longitudinal and transverse basis states.
        idx_long = basis_lookup[op_def_z]
        idx_trans = basis_lookup[op_def_p]

        # Extract the effective longitudinal and transverse relaxation times.
        T1 = 1 / R[idx_long, idx_long]
        T2 = 1 / R[idx_trans, idx_trans]

        # Retain only the real components of the relaxation times.
        T1 = np.real(T1)
        T2 = np.real(T2)

        # Get the resonance frequency of the quadrupolar nucleus.
        omega_quad = omegas[quad]

        # Get the spin quantum number of the quadrupolar nucleus.
        S = spin_system.spins[quad]

        # Add the SR2K contribution induced on each target spin.
        for target, gamma in enumerate(spin_system.gammas):

            # Skip the degenerate case of identical gyromagnetic ratios.
            if not spin_system.gammas[quad] == gamma:

                # Get the resonance frequency of the target spin.
                omega_target = omegas[target]

                # Convert the scalar coupling from hertz to rad/s.
                J = 2 * np.pi * spin_system.J_couplings[max(quad, target), min(quad, target)]

                # Add the longitudinal and transverse SR2K rate contributions.
                R1[target] += (
                    (J**2) * S * (S + 1) / 3
                    * (2 * T2) / (1 + (omega_target - omega_quad)**2 * T2**2)
                )
                R2[target] += (
                    (J**2) * S * (S + 1) / 3
                    * (T1 + T2 / (1 + (omega_target - omega_quad)**2 * T2**2))
                )

    # Convert the accumulated rates to a phenomenological superoperator.
    with HidePrints():
        sop_R = _sop_R_phenomenological(spin_system.basis.basis, R1, R2)

    # Report the completion of the SR2K calculation.
    status(f"Completed in {time.time() - time_start:.4f} seconds.\n")
    
    return sop_R

def _ldb_thermalization(
    R: np.ndarray | sp.csc_array,
    H_left: np.ndarray | sp.csc_array,
    T: float,
) -> np.ndarray | sp.csc_array:
    """
    Apply Levitt-di Bari thermalization to a relaxation superoperator.

    Parameters
    ----------
    R : ndarray or csc_array
        Relaxation superoperator to be thermalized.
    H_left : ndarray or csc_array
        Left-side coherent Hamiltonian superoperator.
    T : float
        Temperature of the spin bath in Kelvin.
    
    Returns
    -------
    R : ndarray or csc_array
        Thermalized relaxation superoperator.
    """
    # Report the start of the thermalization step.
    status("Applying thermalization to the relaxation superoperator...")
    time_start = time.time()

    # Build the Boltzmann-distribution matrix exponential.
    with HidePrints():
        P = expm(
            const.hbar / (const.k * T) * H_left,
            parameters.zero_thermalization,
        )

    # Right-multiply the relaxation superoperator by the thermalization map.
    R = R @ P

    # Report the completion of the thermalization step.
    status(f"Completed in {time.time() - time_start:.4f} seconds.\n")

    return R

def _basis_is_rotation_invariant(basis: np.ndarray) -> bool:
    """
    Check that a basis is invariant under rotations of all spins.

    The basis is invariant if, for each combination of ranks, it contains all combinations of projections. A rotation
    mixes the projections of each rank.

    Parameters
    ----------
    basis : ndarray
        Basis, with a row of tensor indices for each basis state.

    Returns
    -------
    invariant : bool
        True if the basis is invariant under rotations.
    """

    # Convert the tensor indices to ranks, l = ceil(-1 + sqrt(1 + idx)).
    ranks = np.ceil(-1 + np.sqrt(1 + basis)).astype(int)

    # Compare the number of states of each combination of ranks with the number of projections.
    combinations, counts = np.unique(ranks, axis=0, return_counts=True)

    return bool(np.all(counts == np.prod(2 * combinations + 1, axis=1)))


def _rotate_to_field(
    spin_system: SpinSystem,
    R: np.ndarray | sp.csc_array,
    B_vec: np.ndarray,
) -> np.ndarray | sp.csc_array:
    """
    Rotate a superoperator built for a field along z onto the direction of a field vector.

    The rotation is the one that takes the z axis to the direction of the field, acting on all spins. For isotropic
    rotational tumbling, the relaxation superoperator depends on the field only through its magnitude and the
    rotation. The basis must be invariant under the rotation, which holds for the full basis and for truncation by
    spin order, but not for truncation by coherence order.

    Parameters
    ----------
    spin_system : SpinSystem
        Spin system whose basis is used.
    R : ndarray or csc_array
        Superoperator built for the field of magnitude ``|B_vec|`` along z.
    B_vec : ndarray
        Field components along x, y and z in T.

    Returns
    -------
    R : ndarray or csc_array
        The superoperator rotated onto the direction of the field.
    """

    # Resolve the angle between z and the field and the rotation axis in the xy plane.
    sin_theta = np.hypot(B_vec[0], B_vec[1])
    theta = np.arctan2(sin_theta, B_vec[2])
    if sin_theta > 0:
        axis = np.array([-B_vec[1], B_vec[0]]) / sin_theta
    else:
        axis = np.array([1.0, 0.0])

    # A field along +z needs no rotation.
    if theta == 0:
        return R

    # The rotation is exact only if the basis contains all projections of each rank, which is the case for the full
    # basis and for truncation by spin order.
    if not _basis_is_rotation_invariant(spin_system.basis.basis):
        raise ValueError(
            "The relaxation superoperator can be rotated onto a field that is not along +z only in a basis that is "
            "invariant under rotations, such as the full basis or a basis truncated by spin order."
        )

    # Build the generator of the rotation as the commutation superoperator of the total angular momentum.
    generator = (
        axis[0] * superoperator(spin_system, "I(x)", "comm")
        + axis[1] * superoperator(spin_system, "I(y)", "comm")
    )

    # Rotate the superoperator.
    with HidePrints():
        U = expm(-1j * theta * generator, parameters.zero_pulse)
        U_inv = expm(1j * theta * generator, parameters.zero_pulse)

    return U @ R @ U_inv


def relaxation(
    spin_system: SpinSystem,
    B: float | tuple | list | np.ndarray | None=None,
) -> np.ndarray | sp.csc_array:
    """
    Create the relaxation superoperator using the requested level
    of theory.

    Requires that the following spin system properties are set:

    - spin_system.relaxation.theory : must be specified
    - spin_system.basis : must be built

    If ``phenomenological`` relaxation theory is requested, the following must
    be set:

    - spin_system.relaxation.T1
    - spin_system.relaxation.T2

    If ``redfield`` relaxation theory is requested, the following must be set:

    - spin_system.relaxation.tau_c
    - parameters.magnetic_field

    If ``sr2k`` is requested, the following must be set:

    - parameters.magnetic_field

    Note that ``sr2k`` counts scalar relaxation of the second kind twice if the Hamiltonian contains the J couplings
    of the quadrupolar nuclei, see ``spin_system.relaxation.sr2k``.

    If ``thermalization`` is requested, the following must be set:

    - parameters.magnetic_field
    - parameters.temperature

    Parameters
    ----------
    spin_system : SpinSystem
        Spin system for which the relaxation superoperator is going to be
        generated.
    B : float or array-like of length 3, default=None
        Static magnetic field in T, a scalar along z or the components along x, y and z. If None,
        ``parameters.magnetic_field`` is used along z. The superoperator is built for the magnitude of the field
        along z and rotated onto its direction (``_rotate_to_field``), which assumes isotropic tumbling.

    Returns
    -------
    R : ndarray or csc_array
        Relaxation superoperator.
    """

    # Require that the relaxation theory has been specified and basis built.
    require(
        spin_system,
        ["relaxation.theory", "basis.basis"],
        "constructing the relaxation superoperator",
    )

    # Resolve the magnitude of the field, which sets the relaxation superoperator built along z.
    B_magnitude = None if B is None else np.linalg.norm(field_vector(B))

    # Construct the phenomenological relaxation superoperator if requested.
    if spin_system.relaxation.theory == "phenomenological":
        require(
            spin_system,
            ["relaxation.T1", "relaxation.T2"],
            "constructing the phenomenological relaxation superoperator",
        )
        R = _sop_R_phenomenological(
            basis=spin_system.basis.basis,
            R1=spin_system.relaxation.R1,
            R2=spin_system.relaxation.R2,
        )

    # Construct the Redfield relaxation superoperator if requested.
    elif spin_system.relaxation.theory == "redfield":
        require(
            spin_system,
            "relaxation.tau_c",
            "constructing the Redfield relaxation superoperator",
        )
        if B is None:
            require(
                parameters,
                "magnetic_field",
                "constructing the Redfield relaxation superoperator",
            )
        R = _sop_R_redfield(spin_system, B_magnitude)
    
    # Add scalar relaxation of the second kind if requested.
    if spin_system.relaxation.sr2k:
        if B is None:
            require(
                parameters,
                "magnetic_field",
                "applying scalar relaxation of the second kind",
            )
        R += _sop_R_sr2k(spin_system, R, B_magnitude)

    # Rotate the superoperator onto the direction of the field if it is not along z.
    if B is not None:
        R = _rotate_to_field(spin_system, R, field_vector(B))
        
    # Apply Levitt-di Bari thermalization if requested.
    if spin_system.relaxation.thermalization:
        require(parameters, "temperature", "applying thermalization")
        if B is None:
            require(parameters, "magnetic_field", "applying thermalization")
        
        # Build the left Hamiltonian superoperator.
        with HidePrints():
            H_left = hamiltonian(spin_system, side="left", B=B)
            
        # Thermalize the relaxation superoperator.
        R = _ldb_thermalization(
            R=R,
            H_left=H_left,
            T=parameters.temperature,
        )

    return R

def _get_all_sop_T(spin_system: SpinSystem, interactions: dict) -> dict:
    """
    Build all coupled spherical tensor superoperators needed for relaxation.

    Parameters
    ----------
    spin_system : SpinSystem
        Spin system for which the superoperators are going to be built.
    interactions : dict
        A dictionary that contains the interaction ranks as the keys. The values
        are lists where each interaction is represented by a tuple. The keys do
        not exist if there are no interactions of that specific rank.

    Returns
    -------
    sop_Ts : dict
        A dictionary that contains the coupled spherical tensor superoperators.
        The keys are tuples: (l, q, itype, spin1, spin2).
    """
    # Report the start of the coupled-superoperator construction.
    status("Building the coupled spherical tensor operators...")
    time_start = time.time()

    # Initialise the dictionary of coupled spherical tensor superoperators.
    sop_Ts = {}

    # Build the required superoperators for each interaction rank.
    for l in interactions.keys():

        # Iterate over the interactions.
        for interaction in interactions[l]:

            # Extract the interaction information.
            itype = interaction[0]
            spin1 = interaction[1]
            spin2 = interaction[2]

            # Build the coupled superoperator for each tensor projection.
            for q in range(-l, l + 1):

                # Construct the coupled spherical tensor superoperator.
                sop_T = _get_sop_T(spin_system, l, q, itype, spin1, spin2)

                # Store the superoperator in the lookup dictionary.
                sop_Ts[(l, q, itype, spin1, spin2)] = sop_T

    # Report the completion of the coupled-superoperator construction.
    status(f"Completed in {time.time() - time_start:.4f} seconds.\n")
    return sop_Ts

def _sop_R_redfield(spin_system: SpinSystem, B: float | None=None) -> sp.csc_array:
    """
    Calculate the relaxation superoperator using Redfield theory.

    Parameters
    ----------
    spin_system : SpinSystem
        SpinSystem for which the relaxation superoperator is to be calculated.
    B : float, default=None
        Magnitude of the magnetic field in T, along z. If None, ``parameters.magnetic_field`` is used.

    Returns
    -------
    R : csc_array
        Relaxation superoperator calculated using the Redfield theory.
    """
    # Report the start of the Redfield relaxation calculation.
    time_start_R = time.time()
    status("Constructing the Redfield relaxation superoperator...\n")

    # Extract the basis dimension and the relative integration tolerance.
    dim = spin_system.basis.dim
    relative_error = spin_system.relaxation.relative_error

    # Calculate the rotational diffusion generator.
    G = _rot_diff_gen(spin_system)

    # Diagonalise the rotational diffusion generators for each rank.
    G_eval = {}
    G_evec = {}
    for l in [1, 2]:
        G_eval[l], G_evec[l] = np.linalg.eigh(G[l])

    # Process the interaction tensors in the diffusion-generator basis.
    interactions = _process_interactions(spin_system, G_evec, B)

    # Build all coupled spherical tensor superoperators.
    sop_Ts = _get_all_sop_T(spin_system, interactions)
    
    # Build the coherent Hamiltonian superoperator.
    with HidePrints():
        H = hamiltonian(spin_system, B=B)

    # Construct the top-left block of the auxiliary matrix.
    top_left = 1j * H

    # Initialise the Redfield relaxation superoperator accumulator.
    status("Calculating the relaxation superoperator terms...")
    time_start = time.time()
    R = sp.csc_array((dim, dim), dtype=complex)

    # Accumulate all Redfield terms over ranks, eigenmodes, and projections.
    for l in interactions.keys():

        # Loop over the diffusion-generator eigenmodes.
        for p in range(2 * l + 1):

            # Set the finite integration limit for the auxiliary-matrix method.
            t_max = np.log(1 / relative_error) * (1 / G_eval[l][p])

            # Build the diagonal block containing the diffusion eigenvalue.
            G_eval_diag = G_eval[l][p] * sp.eye_array(dim, format="csc")

            # Construct the bottom-right block of the auxiliary matrix.
            bottom_right = 1j * H - G_eval_diag

            # Loop over the tensor projections of the current rank.
            for q in range(-l, l + 1):

                # Report the current Redfield-term indices.
                status(f"l = {l}, p = {p}, q = {q}")

                # Construct the three-index superoperator for the current mode.
                sop_X_lpq = sp.csc_array((dim, dim), dtype=complex)
                for interaction in interactions[l]:

                    # Extract the interaction information.
                    itype = interaction[0]
                    spin1 = interaction[1]
                    spin2 = interaction[2]
                    V_lpu = interaction[3][p]

                    # Retrieve the precomputed coupled spherical tensor term.
                    sop_T_u = sop_Ts[(l, q, itype, spin1, spin2)]

                    # Add the weighted contribution to the mode-specific sum.
                    sop_X_lpq = sop_X_lpq + V_lpu * sop_T_u.conj().T

                # Evaluate the Redfield integral with the auxiliary matrix.
                aux_expm = auxiliary_matrix_expm(
                    A=top_left,
                    B=sop_X_lpq.conj().T,
                    C=bottom_right,
                    t=t_max,
                    zero_value=parameters.zero_aux,
                )
                aux_top_l = aux_expm[:dim, :dim]
                aux_top_r = aux_expm[:dim, dim:]
                integral = aux_top_l.conj().T @ aux_top_r

                # Add the current Redfield term to the total superoperator.
                R = R + (1 / (2*l + 1)) * sop_X_lpq @ integral

    # Report the completion of the Redfield-term accumulation.
    status(f"Completed in {time.time() - time_start:.4f} seconds.\n")

    # Remove the dynamic frequency shifts unless they were requested.
    if not spin_system.relaxation.dynamic_frequency_shift:
        status("Removing dynamic frequency shifts...")
        time_start = time.time()
        R = R.real
        status(f"Completed in {time.time() - time_start:.4f} seconds.\n")

    # Remove numerically negligible matrix elements.
    status("Eliminating small values from the relaxation superoperator...")
    time_start = time.time()
    eliminate_small(R, parameters.zero_relaxation)
    status(f"Completed in {time.time() - time_start:.4f} seconds.\n")
    
    # Report the total time required for the Redfield construction.
    status(
        f"Redfield relaxation superoperator constructed in "
        f"{time.time() - time_start_R:.4f} seconds.\n"
    )

    return R