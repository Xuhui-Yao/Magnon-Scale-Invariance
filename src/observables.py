"""Probabilities and site occupations for ideal magnon states.

The final axis labels basis amplitudes; all leading batch axes are preserved.
No normalization is applied, so deviations from unit norm remain visible.
"""

from __future__ import annotations

import numpy as np

from .model import TwoMagnonBasis


def probabilities(states: np.ndarray) -> np.ndarray:
    """Return abs(states)**2 as a float64 array with the input shape.

    Input amplitudes have shape (..., D), including a single (D,) state.
    For normalized states the final-axis sum is one; unnormalized and zero
    states are retained without rescaling.
    """

    states = np.asarray(states, dtype=np.complex128)
    return np.abs(states) ** 2


def one_body_density(states: np.ndarray, basis: TwoMagnonBasis) -> np.ndarray:
    """Return site occupations rho[n] = <P_down[n]> in the full basis.

    Input amplitudes follow basis.states, with shape (..., basis.dim).
    The output is a float64 array of shape (..., basis.L), where

        rho[n] = sum_{i<j} |c[i,j]|**2 * (delta[n,i] + delta[n,j]).

    Each pair contributes to both occupied sites. Consequently rho sums
    to two for a normalized state, or twice the squared norm otherwise.
    Divide rho by two explicitly when a unit-mass spatial distribution
    is needed. This function does not accept relative-coordinate states.
    """

    weights = probabilities(states)

    flat_weights = weights.reshape(-1, basis.dim)
    density = np.empty((flat_weights.shape[0], basis.L), dtype=np.float64)
    left_sites, right_sites = basis.states.T
    for row, pair_weights in enumerate(flat_weights):
        density[row] = np.bincount(
            left_sites, weights=pair_weights, minlength=basis.L
        ) + np.bincount(
            right_sites, weights=pair_weights, minlength=basis.L
        )
    return density.reshape(weights.shape[:-1] + (basis.L,))
