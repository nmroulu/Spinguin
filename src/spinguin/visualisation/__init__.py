"""
Optional visualisation in Spinguin.

This package draws a spin system and its interactions in three dimensions, the
energy levels of a spin system, the pulse sequence diagram of an experiment, and the time evolution of states as
vectors in the space of three operators, as an interactive figure with one or several spheres, following the
experiment diagram, or as a movie.
The spin system and vector figures require Plotly, and the movies and the
diagram Matplotlib. Neither is a dependency of Spinguin, and each is imported
only when it is used. Both can be installed with
``pip install spinguin[visualisation]``.
"""

from ._plot_energy_levels import plot_energy_levels
from ._plot_experiment import plot_experiment
from ._plot_experiment_vectors import plot_experiment_vectors
from ._plot_spin_system import plot_spin_system
from ._plot_vector import plot_vector
from ._save_vector_movie import save_vector_movie
from ._vector import vector_components

__all__ = [
    "plot_energy_levels",
    "plot_experiment",
    "plot_experiment_vectors",
    "plot_spin_system",
    "plot_vector",
    "save_vector_movie",
    "vector_components",
]
