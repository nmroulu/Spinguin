# Changelog

## Unreleased
- Added `nutation_lines`, the amplitudes of the spectral lines after a pulse of a static field for increasing pulse
lengths: the state evolves in the field of the pulse (optionally with other interactions and a relaxation superoperator)
and its lines are read in the field of the acquisition. Lines are followed by their pair of levels, and lines closer
than `tolerance` are added.
- Changed: the `trail` of `plot_vector`, `plot_experiment_vectors` and `save_vector_movie` is a fraction of the plotted
range of the horizontal axis, with the default 0.25 (before, the length in the units of the values, by default the whole
history). One is the whole history.
- Changed the colours of the vectors (black, red, brown, cyan) and the colour of the rotation axis (dark grey).
- The vertical axes of the component plots of `plot_experiment_vectors` are titled with the quantity, its unit and
the vector, such as `<a_k> / M0 (1H)` for expectation values and `c(a_k)` for amplitudes. New arguments `ylabel`
(`plot_vector`, `save_vector_movie`) and `unit_label` (`plot_experiment_vectors`).
- `plot_experiment_vectors` accepts state vectors of `state` as the operators of a vector, so that an axis can be an
operator with a coefficient, such as `state(spin_system, "I(z,0) - I(z,1)") / 2`.
- Added `transition_lines`, the frequencies and amplitudes of the lines that a state gives in free precession without
relaxation, from the eigenstates of the Hilbert-space Hamiltonian, for any field vector and any Hermitian detection
operator. Pairs of states with the same frequency are summed into one line.
- Added `resolvent_spectrum`, the spectrum of a free precession signal from the resolvent of the Liouvillian,
`-d^dagger (L - 2 pi i nu)^-1 rho`, at any frequencies and without a time-domain simulation, in the convention of
`fourier_transform`.
- `plot_energy_levels` fits the horizontal axis to the width of the state labels, so that long labels fit into the
axes and short ones leave no empty space beside the diagram.
- `plot_experiment` no longer draws an initial field that a change of the field replaces at the start, such as the
field of prepolarisation before a ramp with its own start, which was drawn as a vertical jump at the start of the line.
- Added `project_superoperator`, which expresses a superoperator in a chosen set of operators, either for their
expectation values or for their amplitudes, and returns the rate at which each operator leaks out of the set.
- Added static fields that change during a step of an `Experiment`: `Field` accepts a function of time, and `Ramp` is
the shorthand for a linear, cosine, exponential or user-defined change from one value to another. The step is simulated
in slices of constant field, whose number is chosen to a `tolerance` of `simulate` or given with `slices`. The
relaxation superoperator is that of the field at the time, with a warning if the field changes strongly within the
correlation time. `Result` has the new attributes `trajectory_fields` and `slices`. `plot_experiment` draws the course of
the field, now with schematic field heights, and `plot_experiment_vectors` shows a ramp as one element. A changing field
cannot yet be combined with a rotating frame, a drive or an acquisition.
- Changed the appearance of `spinguin.visualisation.save_vector_movie` to that of `plot_vector`: component plots on the
left and sphere on the right, axes named a1, a2 and a3 with their operators in the legend, vector names as the titles
of the component plots, and the same colours, font and proportions. The subscripts and superscripts of Plotly in the
names are drawn instead of shown as tags. The movie is now 11 inches wide, with a height that depends on the number of
vectors (before 12 by 6.4 inches). The signature is unchanged.
- Added `hamiltonian_hilbert`, the Hamiltonian of a spin system as a matrix in the product basis (Hilbert space, in
rad/s, `B` and `interactions` as in `hamiltonian`, zero field allowed). It is meant for small systems, which
`numpy.linalg.eigh` diagonalises directly for energy levels and eigenstates.
- Added `track_eigenstates`, which diagonalises the Hilbert-space Hamiltonian along a series of magnetic fields and
follows each state from field to field by the overlap of the eigenstates (an exact assignment problem), so that the
states keep their identity through the avoided crossings of levels of the same symmetry and the crossings of levels of
different symmetry. It is the correlation diagram of an infinitely slow sweep and not a simulation of one. The states of
a zero field are taken from the limit of an infinitesimal field. It returns the energies and states in the order of the
chains and the smallest overlap between neighbouring fields, with a warning if the fields are too far apart. Added
`state_labels`, which names eigenstates in Matplotlib math text as superpositions of their largest product-basis
components (the Zeeman states) or as `|F, m_F>` where the state has a definite total angular momentum.
- Added `spinguin.visualisation.plot_energy_levels`, an energy-level diagram drawn with Matplotlib (no new
dependency). The levels are bars, with one column for each value of a parameter such as the field, degenerate levels side by side, the
labels of the first and the last column written at the sides (for example `|F, m_F>` at zero field and the product kets
at a high field), dashed lines that follow the same state from column to column, and arrows for transitions. It draws
the energies and labels that it is given, for example those of `track_eigenstates` and `state_labels`.
- Added three layers of the molecule to `spinguin.visualisation.plot_spin_system`: the van der Waals solid (cut
exactly at the intersections of the atomic spheres), the hydrodynamic ellipsoid of the rotational diffusion, and the
ellipsoid of the rotational correlation times. The ellipsoids and spheres are outlined with their three principal
sections. The layers need a molecule (the argument `molecule` or
`relaxation.molecule`) and no correlation times, which default to the Perrin ratios of the molecule. Added
`Molecule.centroid`, the centroid of the van der Waals solid.
- Fixed: the quadrupolar interaction tensors (`Q_intr_tensors`) were zero for every nucleus with a negative
quadrupole moment (for example 7Li, 17O, 35Cl and 131Xe), so their quadrupolar relaxation and its cross terms were
silently missing. A negative moment now reverses the sign of the coupling.
- Fixed: `state` (and so `measure`) overwrote, instead of adding, the terms of an operator string that expand onto the
same basis state, so `"I(x,0) + I(y,0)"` gave only the `I(y,0)` part and `"I(z,0) + I(z,0)"` equalled `"I(z,0)"`.
- Operator strings raise a `ValueError` for two factors on the same spin (`"I(z,0)*I(x,0)"`, which used to give
`I(x,0)`), for a spin index that is negative or out of range, and for an isotope that is unknown or absent from the
spin system (`"I(z,-1)"` and `"I(z,1h)"` used to give a zero operator).
- `Basis.truncate_by_coupling` takes the objects to convert first and the thresholds as keywords only,
`truncate_by_coupling(*objs, threshold_J=0.01, threshold_DD=500)`. Before, objects passed first were taken as the
thresholds.
- The threshold of the zero-track elimination, `parameters.zero_zte`, is relative to the largest coefficient of the
state besides the unit operator (it was divided by it). `expm_vec` takes `zero_value` as an absolute threshold and
accepts a zero matrix.
- `J_couplings` accepts each coupling in either triangle, or in both if the values agree, and stores the lower
triangle. Conflicting values raise a `ValueError`. Before, couplings in the upper triangle were silently ignored.
- The basis set is stored as a 64-bit copy, so that a basis or an operator definition of another integer type no longer
gives wrong superoperators, and the array of the caller is no longer made read-only. The bytes of the basis are stored
once (`Basis.basis_bytes`), so that the superoperator caches no longer hold a copy of the basis for every entry.
- A spin system of a single spin can be read from files.
- Faster: `simulate` caches the propagator of each acquisition and the superoperators of the rotations, and builds the
observables of an acquisition once. The frame frequencies of `simulate` and `propagator_to_rotframe` are computed from
the projections of the basis states instead of a copy of the spin system and a matrix exponential. Phenomenological
relaxation and truncation by coherence order are vectorised. The isotope constants of a spin system are computed once,
and uncoupled pairs are skipped in the J-coupling Hamiltonian.
- The Redfield relaxation and `principal_axis_system` diagonalise their symmetric matrices with `eigh`.
`angle_between_vectors` no longer returns NaN for nearly parallel vectors. `cibuildwheel` is no longer a build
requirement.
- The vector figure of `plot_vector` and `plot_experiment_vectors` has one row for each sphere, with the component plots
of its vectors on the left and the sphere on the right. The axes of the spheres have the general names
a<sub>s,k</sub> (a<sub>k</sub> for one sphere), and the legends of the spheres give the operator of each axis. The legends stand side by side at
the top of the figure with equal space between them. The vectors are named by the titles of their component plots, in
the colours of the vectors. The spheres have no titles, so the argument `sphere_names` of `plot_vector` and the key
`name` of the spheres of `plot_experiment_vectors` are removed. The figure is `WIDTH` wide with little empty space between the plots and the spheres and
at the edges, and has a slightly larger font. The texts above the component plots of an experiment are
horizontal and centred on their bands, and a text that would touch another one is raised above it, without lines. The play button plays the series once and a separate pause button stops it
(the series is no longer repeated). The label of the current point above the slider was invisible and is now shown.
- The texts of `plot_experiment_vectors` follow the experiment description and the pulse sequence diagram: pulses and
rotations are written with their phases, an acquisition with its operators and its points, and when the static field
changes during the experiment, the field that is on during each delay, pulse and acquisition (`B<sub>x</sub> = 58.7 µT`),
so that a dc pulse in a delay is no longer labelled as a plain delay. The slider no longer gives the progress in
percent, the time axis has no title, and the component plots are less tall (`HEIGHT_UNIT` 120 px).
- `plot_experiment` writes the operators of an acquisition in the notation of the description: in full if they are
short, `I(y,k), k = 0-3` for one component on several spins, and otherwise their number with the first one or a
pointer to `Experiment.describe()`, instead of `I(y,0) … I(y,3)`.
- `plot_experiment_vectors` plays along the time axis of the diagram at a constant speed, so that each element takes as
long to play as it is wide in the diagram and a short pulse next to a long delay is no longer passed in a single frame.
The argument `real_time` is removed. The axis of `plot_experiment` no longer carries a note that it is not to scale,
which is documented instead. Instantaneous changes of the field take no space, so that the plateau of a field matches
the delay that it belongs to.
- Operators are written without dots and without abbreviation (`I<sub>z</sub>(0) I<sub>x</sub>(1)`).
- The operator strings of `operator`, `superoperator`, `state` and the like accept a minus sign between terms, as in
`"I(y,0) - I(z,1)"`, and at the start of the string. Before, `state` gave a wrong state silently. An empty term raises a
`ValueError`.
- The time axis of `plot_experiment` and `plot_experiment_vectors` is no longer the same width for every element. Each
element has a minimum width and its width grows by the same amount for each decade of its duration, counted from the
shortest element of the experiment. The arrows of the durations span exactly their elements. `plot_spin_system` is
narrower and shows the coordinate grid at first, and the vector figures are wider with a play and pause symbol button.
- Added the description of experiments as ordered lists of elements: `Experiment`, `Step`, `Delay`, `Pulse`, `SetField`,
`Field`, `Drive`, `Rotate`, `Initial`, `Acquire` and `Repeat`, simulated with `simulate`, which returns
the signals, the time axes, the final state and the list of approximations used. An experiment starts from the thermal
equilibrium unless `Initial` gives another state or field. `simulate(..., record_points=n)` also records the states
during the rotations and steps for `spinguin.visualisation.vector_components`. The static field can change during
the experiment. Drives are treated in the rotating-wave approximation in a rotating frame. Not yet included are shaped
waveforms, drives in the laboratory frame, chemical exchange and the receiver phase.
- `pulse_and_acquire` is now built from `Experiment` (an ideal pulse about y, acquisition in the
rotating frame). The signal equals the previous one to 1e-12 of its amplitude for a heteronuclear system. At zero
field it now raises a `ValueError` for both units, where the ppm option used to return the laboratory-frame signal.
- `vector_components` takes the axes of a vector as any three operators and gives their expectation values by default
(`quantity='expectation'`) or their amplitudes (`quantity='amplitude'`, the previous behaviour). `plot_vector` draws
several spheres (a list of lists of vectors, one sphere for each set of three operators) and takes `labels` for the
slider and `segments` for an axis that follows a pulse sequence diagram. `simulate(..., record_points=n)` records
simultaneous rotations together. New `plot_experiment_vectors` draws the recorded states of an experiment in several
spheres along the schematic time axis of `plot_experiment`, with the axes named by their operators (subscripts and
superscripts of Plotly), an option to show the acquisition, and playing in real time for delays, pulses of finite
length and acquisitions and at a fixed speed for ideal rotations (`playback` of `plot_vector`). `simulate` also records
states during acquisitions. The initial state takes no space in the time axis of either diagram.
- Added `spinguin.visualisation.plot_experiment`, the pulse sequence diagram of an `Experiment` (Matplotlib), with the initial state in a column at the left, the acquired operator and an optional spin system.
- The functions that used the global `parameters.magnetic_field` take an optional argument `B` in T (`hamiltonian`,
`relaxation`, `equilibrium_state`, `rotating_frame`, `resonance_frequencies`, `shielding_intr_tensors`), a scalar along
z or a vector with three components. The Zeeman and chemical-shift terms of `hamiltonian` are `-gamma (1 + delta) B . I`
for a field in any direction. The relaxation superoperator in a field that is not along z is built along z and rotated
onto the field, which assumes isotropic tumbling and a basis that is invariant under rotation, such as truncation by spin
order. In another basis (for example truncated by coherence order) it raises a `ValueError`. Without `B`, the behaviour is unchanged.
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