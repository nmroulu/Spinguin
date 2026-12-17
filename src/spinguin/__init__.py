"""
Public package namespace for Spinguin.

Spinguin is intended to be imported as ``import spinguin as sg`` so that the
main simulation functionality is available directly under the package
namespace. For example, a one-spin system may be created as follows::

    import spinguin as sg
    spin_system = sg.SpinSystem(["1H"])

The package also re-exports the ready-to-use pulse-sequence namespace as
``sg.sequences``.
"""

# Re-export the public core functionality under the package namespace.
from spinguin._core import (
    # cache
    clear_cache,

    # chem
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

    # experiment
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
    simulate,

    # hamiltonian
    rotating_frame_irradiation_hamiltonian,
    hamiltonian,
    hamiltonian_hilbert,
    state_labels,
    track_eigenstates,

    # interactions
    dd_coupling_tensors,
    dd_constants,
    Q_intr_tensors,
    resonance_frequencies,
    resonance_frequency,
    shielding_intr_tensors,

    # liouvillian
    liouvillian,

    # nmr_isotopes
    add_isotope,
    atomic_mass,
    gamma,
    natural_abundance,
    quadrupole_moment,
    spin,

    # operators
    op_E,
    op_Sm,
    op_Sp,
    op_Sx,
    op_Sy,
    op_Sz,
    op_T,
    op_T_coupled,
    operator,

    # molecule
    Molecule,

    # parameters
    parameters,

    # projection
    project_superoperator,

    # propagation
    propagator,
    propagator_to_rotframe,
    pulse,

    # relaxation
    relaxation,

    # rotframe
    rotating_frame,

    # specutils
    fourier_transform,
    frequency_to_chemical_shift,
    offset_to_chemical_shift,
    spectral_axis,
    spectral_width_to_dwell_time,
    spectrum,
    time_axis,

    # spectrum_lines
    nutation_lines,
    resolvent_spectrum,
    transition_lines,

    # spin_system
    SpinSystem,

    # states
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

    # superoperators
    sop_T_coupled,
    superoperator,

    # utils
    coherence_order,
    idx_to_lq,
    lq_to_idx,
    spin_order,
)

# Re-export the ready-to-use pulse-sequence namespace.
from . import sequences

# Re-export the optional visualisation namespace, which needs Plotly only when a figure is made.
from . import visualisation

# Define the public package interface for star imports and documentation.
__all__ = [
    # core: cache
    "clear_cache",

    # core: chem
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

    # core: experiment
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

    # core: hamiltonian
    "rotating_frame_irradiation_hamiltonian",
    "hamiltonian",
    "hamiltonian_hilbert",
    "state_labels",
    "track_eigenstates",

    # core: interactions
    "dd_coupling_tensors",
    "dd_constants",
    "Q_intr_tensors",
    "resonance_frequencies",
    "resonance_frequency",
    "shielding_intr_tensors",

    # core: liouvillian
    "liouvillian",

    # core: molecule
    "Molecule",

    # core: nmr_isotopes
    "add_isotope",
    "atomic_mass",
    "gamma",
    "natural_abundance",
    "quadrupole_moment",
    "spin",

    # core: operators
    "op_E",
    "op_Sm",
    "op_Sp",
    "op_Sx",
    "op_Sy",
    "op_Sz",
    "op_T",
    "op_T_coupled",
    "operator",

    # core: parameters 
    "parameters",

    # core: projection
    "project_superoperator",

    # core: propagation
    "propagator",
    "propagator_to_rotframe",
    "pulse",

    # core: relaxation
    "relaxation",

    # core: rotframe
    "rotating_frame",

    # core: specutils
    "fourier_transform",
    "frequency_to_chemical_shift",
    "offset_to_chemical_shift",
    "spectral_axis",
    "spectral_width_to_dwell_time",
    "spectrum",
    "time_axis",

    # core: spectrum_lines
    "nutation_lines",
    "resolvent_spectrum",
    "transition_lines",

    # core: spin_system
    "SpinSystem",

    # core: states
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

    # core: superoperators
    "sop_T_coupled",
    "superoperator",

    # core: utils
    "coherence_order",
    "idx_to_lq",
    "lq_to_idx",
    "spin_order",

    # sequences
    "sequences",

    # visualisation
    "visualisation",
]