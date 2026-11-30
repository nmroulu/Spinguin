"""
Relaxation-property definitions associated with a spin system.

The module provides the `RelaxationProperties` class, which stores the
relaxation-theory settings associated with a `SpinSystem` instance. The
properties may be accessed as follows::

    import spinguin as sg
    spin_system = sg.SpinSystem(["1H"])
    spin_system.relaxation.theory = "redfield"
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np

from spinguin._core._data_io import read_array
from spinguin._core._la import arraylike_to_array
from spinguin._core._molecule import Molecule
from spinguin._core._parameters import parameters
from spinguin._core._relaxation import (
    rotational_correlation_time_SED,
    rotational_correlation_times_Perrin,
)
from spinguin._core._status import status
from spinguin._core._validation import require

if TYPE_CHECKING:
    from spinguin._core._spin_system import SpinSystem


class RelaxationProperties:
    """
    Store the relaxation settings associated with a spin system.

    The class stores the theory selection and auxiliary parameters required
    for Redfield and phenomenological relaxation superoperator construction. 
    """

    # Store the default relaxation settings at class level.
    _antisymmetric: bool = True
    _dynamic_frequency_shift: bool = True
    _relative_error: float = 1e-6
    _sr2k: bool = False
    _tau_c: float | np.ndarray | None = None
    _theory: Literal["redfield", "phenomenological"] | None = None
    _thermalization: bool = True
    _T1: np.ndarray | None = None
    _T2: np.ndarray | None = None
    _molecule: Molecule | None = None

    def __init__(self, spin_system: SpinSystem) -> None:
        """
        Initialise the relaxation settings for a spin system.

        Parameters
        ----------
        spin_system : SpinSystem
            Spin system to which the relaxation settings belong.
        """

        # Store a reference to the parent spin system.
        self._spin_system = spin_system

    def _convert_relaxation_array(
        self,
        values: list | tuple | np.ndarray | str,
        name: str,
    ) -> np.ndarray:
        """
        Convert file or array-like relaxation data to a NumPy array.

        Parameters
        ----------
        values : list or tuple or ndarray or str
            Input relaxation data or a path to a text file.
        name : str
            Name of the relaxation quantity for error reporting.

        Returns
        -------
        values : ndarray
            One-dimensional NumPy array of floating-point values.
        """

        # Read relaxation data from a text file when a path is provided.
        if isinstance(values, str):
            values = read_array(values, data_type=float)

        # Convert array-like relaxation data to a NumPy array.
        elif isinstance(values, (list, tuple, np.ndarray)):
            values = arraylike_to_array(values)

        # Reject unsupported input types explicitly.
        else:
            raise TypeError(
                f"{name} should be a one-dimensional array or a string."
            )

        return values

    def _validate_relaxation_array(
        self,
        values: np.ndarray,
        name: str,
    ) -> None:
        """
        Validate the shape and positivity of the input data.

        Parameters
        ----------
        values : ndarray
            Array to validate.
        name : str
            Name of the relaxation quantity for error reporting.

        Returns
        -------
        None
            The input is validated in place.
        """

        # Check that the array length matches the number of spins.
        if values.shape != self._spin_system.isotopes.shape:
            raise ValueError(
                f"Mismatch between the given {name} values and the "
                "number of spins in the system."
            )

        # Check that all relaxation values are strictly positive.
        if np.min(values) <= 0:
            raise ValueError(f"{name} cannot be zero or negative.")

    @property
    def antisymmetric(self) -> bool:
        """
        Return whether antisymmetric interaction tensors are included.

        This option applies to Redfield relaxation theory. The default value is
        ``True``.
        """

        return self._antisymmetric

    @antisymmetric.setter
    def antisymmetric(self, antisymmetric: bool) -> None:
        # Store the antisymmetric-interaction setting.
        self._antisymmetric = antisymmetric

        # Report the updated antisymmetric-interaction setting.
        status(
            "Antisymmetric part of the interaction tensors set to: "
            f"{self.antisymmetric}\n"
        )

    @property
    def dynamic_frequency_shift(self) -> bool:
        """
        Return whether the dynamic frequency shift is included.

        This option applies to Redfield relaxation theory and corresponds to the
        imaginary part of the relaxation superoperator. The default value is
        ``True``.
        """

        return self._dynamic_frequency_shift

    @dynamic_frequency_shift.setter
    def dynamic_frequency_shift(self, dynamic_frequency_shift: bool) -> None:
        # Store the dynamic-frequency-shift setting.
        self._dynamic_frequency_shift = dynamic_frequency_shift

        # Report the updated dynamic-frequency-shift setting.
        status(
            "Dynamic frequency shift set to: "
            f"{self.dynamic_frequency_shift}\n"
        )

    @property
    def relative_error(self) -> float:
        """
        Return the relative error used in Redfield calculations.

        This value acts as the convergence criterion for the Redfield integral.
        The default value is ``1e-6``.
        """

        return self._relative_error

    @relative_error.setter
    def relative_error(self, relative_error: float) -> None:
        # Store the Redfield relative-error threshold.
        self._relative_error = relative_error

        # Report the updated Redfield relative-error threshold.
        status(f"Relative error set to: {self.relative_error}\n")

    @property
    def sr2k(self) -> bool:
        """
        Return whether scalar relaxation of the second kind is added from Abragam's formula.

        The default value is ``False``, and it should stay so in simulations. The formula is evaluated from the
        relaxation times and J couplings of the quadrupolar nuclei of the spin system. With these J couplings in the
        Hamiltonian, which is the default, the spin dynamics already produces scalar relaxation of the second kind,
        with either relaxation theory, so the option adds the same rates a second time. Use it only to evaluate the
        Abragam estimate itself, for example to compare it with the spin dynamics.
        """

        return self._sr2k

    @sr2k.setter
    def sr2k(self, sr2k: bool) -> None:
        # Store the SR2K setting.
        self._sr2k = sr2k

        # Report the updated SR2K setting.
        status(f"SR2K set to: {self.sr2k}\n")

    @property
    def tau_c(self) -> float | np.ndarray | None:
        """
        Return the rotational correlation time or times.

        The value is ``None`` until it is assigned explicitly or through
        :meth:`auto_tau_c`.

        For isotropic rotational diffusion, a single value is used. Example::

            spin_system.relaxation.tau_c = 50e-12

        For anisotropic rotational diffusion, an array of three values is used,
        corresponding to the principal components of the diffusion tensor
        along `Molecule.principal_axes` of the assigned molecule, in ascending
        order of the principal moments of the geometric inertia tensor of its
        van der Waals solid (descending order of the eigenvalues of its
        gyration tensor), that is, from the longest to the shortest semi-axis
        in `Molecule.semi_axes`. Example::

            spin_system.relaxation.tau_c = [50e-12, 100e-12, 150e-12]
        """

        return self._tau_c

    @tau_c.setter
    def tau_c(
        self,
        tau_c: float | list[float] | tuple[float, ...] | np.ndarray,
    ) -> None:
        # Store a single isotropic correlation time.
        if isinstance(tau_c, (float, int)):
            self._tau_c = float(tau_c)

        # Store three anisotropic principal-axis correlation times.
        elif isinstance(tau_c, (list, tuple)) and len(tau_c) == 3:
            self._tau_c = np.array([float(value) for value in tau_c])

        # Store an anisotropic correlation-time array directly.
        elif isinstance(tau_c, np.ndarray) and tau_c.shape == (3,):
            self._tau_c = tau_c.astype(float)

        # Reject unsupported correlation-time input formats.
        else:
            raise ValueError(
                "tau_c must be either a single float for isotropic rotational "
                "diffusion or three values for anisotropic rotational "
                "diffusion."
            )

        # Report the updated rotational correlation time or times.
        status(f"Rotational correlation time(s) set to: {self.tau_c}\n")

    def auto_tau_c(
        self,
        eta: float,
        model: Literal["iso", "aniso"] = "iso",
        r: float | None = None,
        scaling_factor: float = 1.0,
    ) -> None:
        """
        Automatically assign rotational correlation time or times.

        The correlation time is evaluated either from the
        Stokes-Einstein-Debye relation for isotropic rotational diffusion or
        from Perrin theory for anisotropic rotational diffusion. Both models
        use stick boundary conditions and the van der Waals solid of the
        assigned molecule: the isotropic model uses the sphere of equal volume
        (`Molecule.hydrodynamic_radius`), and the anisotropic model uses the
        ellipsoid of `Molecule.semi_axes` along `Molecule.principal_axes`.

        Parameters
        ----------
        eta : float
            Viscosity of the solvent in pascal-seconds.
        model : {"iso", "aniso"}, default="iso"
            Rotational-diffusion model used in the calculation.
        r : float, default=None
            Effective hydrodynamic radius in Å. If None, the radius is estimated
            using the molecule geometry.
        scaling_factor : float, default=1.0
            Empirical scaling factor applied to the calculated correlation
            times. It corrects the stick boundary conditions and depends on the
            solute and the solvent, so it should be fitted to experimental
            relaxation data where possible. Slippery solvents, in which the
            solute interacts weakly with solvent molecules of similar or larger
            size, give values much smaller than 1 (e.g. about 0.1 for neat
            benzene). Sticky solvents, in which the solute is hydrogen bonded
            or strongly solvated, give values of about 1 (e.g. about 1 for
            hexamethylenetetramine in D2O).

        Returns
        -------
        None
            The calculated value is stored in ``tau_c``.

        Raises
        ------
        ValueError
            Raised if the required model-specific inputs are missing or if
            ``model`` is invalid.
        """
        # Ensure that the temperature has been defined.
        require(
            parameters, 
            "temperature", 
            "calculating the rotational correlation time"
        )

        # Use the isotropic Stokes-Einstein-Debye relation when requested.
        if model == "iso":
            if r is None and self.molecule is None:
                raise ValueError(
                    "Provide hydrodynamic radius 'r', or assign the 'molecule' "
                    "attribute to estimate 'r' based on molecule geometry."
                )
            if r is None:
                r = self.molecule.hydrodynamic_radius
            self.tau_c = (
                rotational_correlation_time_SED(
                    parameters.temperature, eta, r, 2
                ) * scaling_factor
            )

        # Use Perrin theory for anisotropic rotational diffusion.
        elif model == "aniso":
            if self.molecule is None:
                raise ValueError(
                    "Molecule must be assigned to the 'molecule' attribute "
                    "before calling auto_tau_c with the anisotropic model."
                )
            self.tau_c = rotational_correlation_times_Perrin(
                self.molecule.semi_axes,
                parameters.temperature,
                eta,
                2,
            ) * scaling_factor

        # Reject unsupported rotational-diffusion models.
        else:
            raise ValueError("Model must be either 'iso' or 'aniso'.")

    @property
    def theory(self) -> Literal["redfield", "phenomenological"] | None:
        """
        Return the selected relaxation theory.

        Supported values are ``"redfield"`` and ``"phenomenological"``.
        The value is ``None`` until a theory is selected explicitly.
        """

        return self._theory

    @theory.setter
    def theory(self, theory: Literal["redfield", "phenomenological"]) -> None:
        # Validate the requested relaxation-theory label.
        if theory not in ["redfield", "phenomenological"]:
            raise ValueError(
                "Relaxation theory must be 'redfield' or 'phenomenological'."
            )

        # Store the selected relaxation theory.
        self._theory = theory

        # Report the updated relaxation-theory selection.
        status(f"Relaxation theory set to: {self.theory}\n")

    @property
    def thermalization(self) -> bool:
        """
        Return whether Levitt-di Bari thermalization is applied.

        The default value is ``True``.
        """

        return self._thermalization

    @thermalization.setter
    def thermalization(self, thermalization: bool) -> None:
        # Store the thermalization setting.
        self._thermalization = thermalization

        # Report the updated thermalization setting.
        status(f"Thermalization set to: {self.thermalization}\n")

    @property
    def T1(self) -> np.ndarray | None:
        """
        Return the longitudinal relaxation time constants for each spin.

        These values are used to construct the phenomenological relaxation
        superoperator. Two input types are supported:

        - If `ArrayLike`: a one-dimensional array containing
          ``T1`` values for each spin.
        - If `str`: path to the file containing the ``T1`` values.

        The input is converted and stored as a NumPy array. The value is
        ``None`` until it is assigned.

        Examples::

            # Using array input
            spin_system.relaxation.T1 = np.array([5.5, 6.0, 2.7])

            # Using string input
            spin_system.relaxation.T1 = "/path/to/the/file/T1.txt"
        """

        return self._T1

    @T1.setter
    def T1(self, T1: list | tuple | np.ndarray | str) -> None:
        # Convert the T1 input to a validated NumPy array.
        T1 = self._convert_relaxation_array(T1, "T1")
        self._validate_relaxation_array(T1, "T1")

        # Store the longitudinal relaxation times.
        self._T1 = T1

        # Report the updated longitudinal relaxation times.
        status(f"T1 set to: {self.T1}\n")

    @property
    def T2(self) -> np.ndarray | None:
        """
        Return the transverse relaxation time constants for each spin.

        These values are used to construct the phenomenological relaxation
        superoperator. Two input types are supported:

        - If `ArrayLike`: a one-dimensional array containing
          ``T2`` values for each spin.
        - If `str`: path to the file containing the ``T2`` values.

        The input is converted and stored as a NumPy array. The value is
        ``None`` until it is assigned.

        Examples::

            # Using array input
            spin_system.relaxation.T2 = np.array([5.5, 6.0, 2.7])

            # Using string input
            spin_system.relaxation.T2 = "/path/to/the/file/T2.txt"
        """

        return self._T2

    @T2.setter
    def T2(self, T2: list | tuple | np.ndarray | str) -> None:
        # Convert the T2 input to a validated NumPy array.
        T2 = self._convert_relaxation_array(T2, "T2")
        self._validate_relaxation_array(T2, "T2")

        # Store the transverse relaxation times.
        self._T2 = T2

        # Report the updated transverse relaxation times.
        status(f"T2 set to: {self.T2}\n")

    @property
    def R1(self) -> np.ndarray:
        """
        Return the longitudinal relaxation rates for each spin.

        These values are used to construct the phenomenological relaxation
        superoperator. Two input types are supported:

        - If `ArrayLike`: a one-dimensional array containing
          ``R1`` values for each spin.
        - If `str`: path to the file containing the ``R1`` values.

        The input is stored indirectly through the relation ``R1 = 1 / T1``.

        Examples::

            # Using array input
            spin_system.relaxation.R1 = np.array([5.5, 6.0, 2.7])

            # Using string input
            spin_system.relaxation.R1 = "/path/to/the/file/R1.txt"
        """

        return 1 / self.T1

    @R1.setter
    def R1(self, R1: list | tuple | np.ndarray | str) -> None:
        # Convert the R1 input to a validated NumPy array.
        R1 = self._convert_relaxation_array(R1, "R1")
        self._validate_relaxation_array(R1, "R1")

        # Store the corresponding longitudinal relaxation times.
        self._T1 = 1 / R1

        # Report the updated longitudinal relaxation rates.
        status(f"R1 set to: {self.R1}\n")

    @property
    def R2(self) -> np.ndarray:
        """
        Return the transverse relaxation rates for each spin.

        These values are used to construct the phenomenological relaxation
        superoperator. Two input types are supported:

        - If `ArrayLike`: a one-dimensional array containing
          ``R2`` values for each spin.
        - If `str`: path to the file containing the ``R2`` values.

        The input is stored indirectly through the relation ``R2 = 1 / T2``.

        Examples::

            # Using array input
            spin_system.relaxation.R2 = np.array([5.5, 6.0, 2.7])

            # Using string input
            spin_system.relaxation.R2 = "/path/to/the/file/R2.txt"
        """

        return 1 / self.T2

    @R2.setter
    def R2(self, R2: list | tuple | np.ndarray | str) -> None:
        # Convert the R2 input to a validated NumPy array.
        R2 = self._convert_relaxation_array(R2, "R2")
        self._validate_relaxation_array(R2, "R2")

        # Store the corresponding transverse relaxation times.
        self._T2 = 1 / R2

        # Report the updated transverse relaxation rates.
        status(f"R2 set to: {self.R2}\n")

    @property
    def molecule(self) -> Molecule | None:
        """
        Return the molecule associated with the spin system.

        The molecule is used to define the rotational principal axes, which
        are the principal axes of the geometric inertia tensor of its van der
        Waals solid (see `Molecule.principal_axes`). The
        value is ``None`` until a molecule is assigned explicitly.
        """

        return self._molecule

    @molecule.setter
    def molecule(self, molecule: Molecule) -> None:
        # Validate the assigned molecule object.
        if not isinstance(molecule, Molecule):
            raise ValueError("Invalid input type for molecule. "
                             "Must be a Molecule instance.")

        # Store the molecular structure used in relaxation calculations.
        self._molecule = molecule

        # Report that a molecule has been assigned.
        status("Molecule has been assigned.\n")