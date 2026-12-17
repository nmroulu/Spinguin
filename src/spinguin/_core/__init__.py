"""
Internal core namespace of Spinguin.

This module centralises the re-export of the internal core functionality of
Spinguin. In normal use, the public package namespace should be preferred::

	import spinguin as sg

Direct imports from :mod:`spinguin._core` remain possible, but they are
intended primarily for internal use, testing, and advanced development
workflows.
"""

from ._cache import clear_cache
from ._chem import (
    associate,
    dissociate,
    elementary_reaction,
    equilibrium_concentrations,
    equilibrium_two_site_populations,
    exchange_liouvillian,
    exchange_state,
    permute_spins,
    split_exchange_state,
    two_site_exchange_matrix,
)
from ._experiment import (
    Acquire,
    Delay,
    Drive,
    Initial,
    Experiment,
    Field,
    Ramp,
    Pulse,
    Repeat,
    Result,
    Rotate,
    SetField,
    Step,
)
from ._hamiltonian import (
    rotating_frame_irradiation_hamiltonian,
    hamiltonian,
)
from ._eigenstates import state_labels, track_eigenstates
from ._hamiltonian_hilbert import hamiltonian_hilbert
from ._interactions import (
    dd_coupling_tensors,
    dd_constants,
    Q_intr_tensors,
    resonance_frequencies,
    resonance_frequency,
    shielding_intr_tensors,
)
from ._liouvillian import liouvillian
from ._molecule import Molecule
from ._nmr_isotopes import (
    add_isotope,
    atomic_mass,
    gamma,
    natural_abundance,
    quadrupole_moment,
    spin,
)
from ._operators import (
    op_E,
    op_Sm,
    op_Sp,
    op_Sx,
    op_Sy,
    op_Sz,
    op_T,
    op_T_coupled,
    operator,
)
from ._parameters import parameters
from ._propagation import (
    propagator,
    propagator_to_rotframe,
    pulse,
)
from ._relaxation import relaxation
from ._rotframe import rotating_frame
from ._specutils import (
    fourier_transform,
    frequency_to_chemical_shift,
    offset_to_chemical_shift,
    spectral_axis,
    spectral_width_to_dwell_time,
    spectrum,
    time_axis,
)
from ._spectrum_lines import nutation_lines, resolvent_spectrum, transition_lines
from ._spin_system import SpinSystem
from ._projection import project_superoperator
from ._simulate import simulate
from ._states import (
    alpha_state,
    beta_state,
    equilibrium_state,
    measure,
    singlet_state,
    state,
    state_to_zeeman,
    triplet_minus_state,
    triplet_plus_state,
    triplet_zero_state,
    unit_state,
)
from ._superoperators import (
    sop_T_coupled,
    superoperator
)
from ._utils import (
    coherence_order,
    idx_to_lq,
    lq_to_idx,
    spin_order,
)

__all__ = [
    # cache
    "clear_cache",

    # chem
    "associate",
    "dissociate",
    "elementary_reaction",
    "equilibrium_concentrations",
    "equilibrium_two_site_populations",
    "exchange_liouvillian",
    "exchange_state",
    "permute_spins",
    "split_exchange_state",
    "two_site_exchange_matrix",

    # experiment
    "Acquire",
    "Delay",
    "Drive",
    "Initial",
    "Experiment",
    "Field",
    "Ramp",
    "Pulse",
    "Repeat",
    "Result",
    "Rotate",
    "SetField",
    "Step",
    "simulate",

    # hamiltonian
    "rotating_frame_irradiation_hamiltonian",
    "hamiltonian",
    "hamiltonian_hilbert",
    "state_labels",
    "track_eigenstates",

    # interactions
    "dd_coupling_tensors",
    "dd_constants",
    "Q_intr_tensors",
    "resonance_frequencies",
    "resonance_frequency",
    "shielding_intr_tensors",

    # liouvillian
    "liouvillian",

    # molecule
    "Molecule",

    # nmr_isotopes
    "add_isotope",
    "atomic_mass",
    "gamma",
    "natural_abundance",
    "quadrupole_moment",
    "spin",

    # operators
    "op_E",
    "op_Sm",
    "op_Sp",
    "op_Sx",
    "op_Sy",
    "op_Sz",
    "op_T",
    "op_T_coupled",
    "operator",

    # parameters
    "parameters",

    # propagation
    "propagator",
    "propagator_to_rotframe",
    "pulse",

    # relaxation
    "relaxation",

    # rotframe
    "rotating_frame",

    # specutils
    "fourier_transform",
    "frequency_to_chemical_shift",
    "offset_to_chemical_shift",
    "spectral_axis",
    "spectral_width_to_dwell_time",
    "spectrum",
    "time_axis",

    # spectrum_lines
    "nutation_lines",
    "resolvent_spectrum",
    "transition_lines",

    # spin_system
    "SpinSystem",

    # states
    "alpha_state",
    "beta_state",
    "equilibrium_state",
    "measure",
    "singlet_state",
    "state",
    "state_to_zeeman",
    "triplet_minus_state",
    "triplet_plus_state",
    "triplet_zero_state",
    "unit_state",

    # projection
    "project_superoperator",

    # superoperators
    "sop_T_coupled",
    "superoperator",

    # utils
    "coherence_order",
    "idx_to_lq",
    "lq_to_idx",
    "spin_order",
]