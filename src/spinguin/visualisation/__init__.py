"""
Optional molecular visualisation in Spinguin.

This package draws a spin system and its interactions as an interactive
three-dimensional figure. It requires Plotly, which is not a dependency of
Spinguin and is imported only when a figure is made. It can be installed with
``pip install spinguin[visualisation]``.
"""

from ._plot_spin_system import plot_spin_system

__all__ = [
    "plot_spin_system",
]
