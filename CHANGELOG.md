# Changelog

## Unreleased
- Added vector plots to `spinguin.visualisation`. `vector_components` gives the
coefficients of three operators in a series of states, such as the magnetisation
of a spin during a pulse. `plot_vector` draws one or several such vectors inside
a sphere, with the fading trails of their tips, next to their components, as an
interactive figure with a slider and a button that plays repeatedly or pauses,
at a speed set by `duration` (Plotly).
`save_vector_movie` saves the same as a video file (Matplotlib, and FFmpeg for
other formats than GIF). Matplotlib is added to the `visualisation` extra.
- At zero magnetic field, `rotating_frame`, `spectral_axis`,
`offset_to_chemical_shift`, the Hz option of `propagator_to_rotframe` and
`pulse_and_acquire`, and the ppm option of `spectral_width_to_dwell_time` raise
a `ValueError`. Before, they returned invalid values, raised a division error or
never returned.
- Documented that `pulse_and_acquire` assumes a high magnetic field.
- Added the `zero_fill` argument to `spectrum` and `fourier_transform`, the
total number of points after zero filling.
- Removed the unreachable two-value symmetric-top branch of the rotational
diffusion generator. A symmetric top is given with three correlation times, two
of them equal.
- Documented the sign convention and units of the electric field gradient input.
- Removed `relaxation.sr2k = True` from the pyridine spectrum, inversion-recovery
and advanced SABRE examples, which counted scalar relaxation of the second
kind twice. Their stored outputs predate this change.
- Corrected the documented default of `relaxation.antisymmetric` and
`relaxation.thermalization`, which is `True` for both.
- Documented that `relaxation.sr2k` is for evaluating the Abragam estimate of
scalar relaxation of the second kind and should stay off in simulations: with
the quadrupolar nucleus and its J couplings in the spin system, the relaxation
already follows from the spin dynamics and the option counts it twice. The
behaviour of the option is unchanged.
- Added the optional `spinguin.visualisation` subpackage. `plot_spin_system`
draws an interactive three-dimensional figure of the molecule, with shielding
and electric-field-gradient surfaces, coupling lines that report the distance,
J coupling and dipolar coupling of each pair on hovering, and a coordinate grid
as layers that are switched on in the legend. It needs Plotly
(`pip install spinguin[visualisation]`), which is not a dependency of the
package.
- Fixed the sign of the shielding interaction tensors, which are now
`gamma B sigma`, as required by `H = -gamma I.(1 - sigma).B`. This changes the
sign of the DD-CSA and Q-CSA cross-correlated terms in the Redfield relaxation
superoperator, including their dynamic frequency shifts, and of the tensors
returned by `shielding_intr_tensors`. Auto-correlated terms, CSA-CSA and
DD-DD cross-correlations are unchanged. Regenerated the Redfield reference data
and added tests against the analytical DD-CSA rate.
- The automatic rotational correlation times use the van der Waals solid of
the molecule with Bondi radii. The isotropic model uses the sphere of equal
volume and the anisotropic model uses an ellipsoid with the inertia axis ratios
of the solid, scaled to the same volume. This replaces the uniform 1.2 Å atomic
radius and the 1 Å correction of the semi-axes.
- The principal axes of anisotropic rotational diffusion are the principal axes
of inertia of the van der Waals solid instead of those of the nuclear masses.
- Added `Molecule.elements`, `Molecule.vdw_radii` (custom radii can be
assigned), `Molecule.principal_axes` and `Molecule.semi_axes`.
- The Perrin integrals are evaluated exactly with Carlson elliptic integrals.
- Fixed the frame transformation of anisotropic rotational diffusion: the
interaction tensors were rotated with the inverse rotation, and a left-handed
set of principal axes could not be reached by a proper rotation. Anisotropic
results were correct only for molecules given in their principal-axis frame.
Added a test of the invariance of the relaxation rates to the molecular
orientation.
- Documented `scaling_factor` of `auto_tau_c` as an empirical, solvent-dependent
parameter.
- Added `rotating_frame_irradiation_hamiltonian` for continuous-wave
irradiation of one isotope in the rotating frame. The phase convention matches
`pulse`: irradiation with phase 0 or 90 degrees rotates about +x or +y for both
signs of the gyromagnetic ratio. Added tests against hard pulses, analytic
rotations, off-resonance nutation and the steady state of the Bloch equations
under irradiation with thermalised relaxation.
- `time_axis` accepts a start time.
- Added linear (Bloch-McConnell level) chemical exchange between any number of
sites with identical bases at chemical equilibrium:
`exchange_liouvillian` (block-diagonal site Liouvillians plus kron(K, 1)),
`exchange_state` and `split_exchange_state` (population-weighted state of the
ensemble), and `two_site_exchange_matrix`. Exported
`equilibrium_concentrations` and `equilibrium_two_site_populations` for the
binding equilibrium A + B <-> AB. Added tests against the Bloch-McConnell
equations for the transverse signal and for the steady state under
irradiation of one site.
- The frequency axis can be defined in Hz as well as in ppm, which is
convenient when the magnetic field is varied. `spectral_width_to_dwell_time`,
`rotating_frame`, `propagator_to_rotframe` and `pulse_and_acquire` take
`unit="ppm"` (default) or `unit="Hz"`. A centre frequency in Hz is the offset
from the reference frequency at zero chemical shift, positive in the direction
of increasing chemical shift for both signs of the gyromagnetic ratio.
- Added `spectral_axis`, which converts the frequency axis of `spectrum` into
a chemical-shift axis in ppm or an offset axis in Hz. The frequencies of
`spectrum` follow the sign of the Larmor frequency, so for 1H a higher shift
appears at a more negative frequency. The new axis increases with the shift
for both signs of the gyromagnetic ratio.
- Added `offset_to_chemical_shift` for converting offsets in Hz to ppm.

## 0.2.2
- Add builds for MacOS.

## 0.2.1
- Accept input of the form "I(component, isotope)" for constructing operators,
superoperators and states.
- Added a function for performing elementary chemical reactions.
- CSA and EFG tensors are assigned to zero arrays by default.
- Added a function for returning the spin order of a product operator.
- Hydrodynamic radius can now be estimated from the molecule geometry when
calculating the isotropic rotational correlation time.

## 0.2.0
- Re-write the documentation using AI.
- Dynamic frequency shifts are included by default.
- Antisymmetric part of CSA is included by default.
- Thermalisation of the relaxation superoperator is applied by default.
- Added a possibility of adding own isotopes.
- Dipole-dipole coupling constants and tensors can now be requested for a spin
system.
- Quadrupole coupling tensors can now be requested for a spin system.
- Shielding interaction tensors (in rad/s) can now be requested for a spin
system.
- Added a function for returning resonance frequencies of a spin system.

## 0.1.1
- Added quadrupolar moments to several isotopes.

## 0.1.0
- Improved basis set handling.
- Refined the implementation of zero-track elimination.
- Added anisotropic rotational diffusion for Redfield relaxation theory.
- Added a verbosity option to parameters (to disable printing).
- General documentation and comment updates.
- Added more general rotating frame implementation.
- Improved basis set truncation options.

## 0.0.4
- It is possible to create a subsystem from a SpinSystem object.

## 0.0.3
- Add possibility to enquire the index of a state from the basis set.
- Add functions for converting between operator indices & rank and projection.
- Add function for calculating the coherence order of a state
- Fix bug when creating a state
- Functions obey the dense/sparse rule faithfully irrespective of the input
type.
- Removed sparsity options for Hamiltonian, relaxation superoperator and pulse.
These use the sparsity option of the superoperator.
- Better tests.
- Add cache clear functionality.
- Add possibility to create single-spin and coupled spherical tensor operators.

## 0.0.2
- Re-structure the program internally.
- Improved documentation.
- Pulse sequences moved to their own subpackage.
- Add possibility to reset the parameters to defaults.

## 0.0.1
- Initial release of the Spinguin package.