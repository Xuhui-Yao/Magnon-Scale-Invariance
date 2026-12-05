"""Probability-profile distances, scaling distance, and pure-state fidelity.

Distance inputs are probability masses in the same spatial bins, not
pointwise densities. The final axis labels bins. 
State fidelity instead compares complex state vectors in the same basis.
"""

from __future__ import annotations

import numpy as np


def l1_distance(p: np.ndarray, q: np.ndarray) -> np.ndarray | np.float64:
    """Return half-L1 distance, 0.5*sum(abs(p-q)), over the final bin axis.

    p and q are unit-normalized bin probabilities on the same spatial grid.
    For matching input shapes (..., N), return shape (...), or a scalar
    for two individual profiles.
    """

    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    return np.abs(p - q).sum(axis=-1) / 2


def scaling_distance(
    profiles: np.ndarray,
    *,
    reference_index: int = 0,
) -> np.ndarray | np.float64:
    """Sum full L1 distances to one reference profile.

    D = sum_{lambda != reference} sum_n abs(p_reference[n] - p_lambda[n]).
    Input shape (M, ..., N), output shape (...). Each input profile must
    already be a unit-mass probability distribution on the common grid.
    Default index 0 should correspond to lambda=1.
    """
    profiles = np.asarray(profiles, dtype=np.float64)
    return np.abs(profiles - profiles[reference_index]).sum(axis=-1).sum(axis=0)


def scaling_distance_s(profiles: np.ndarray) -> np.ndarray:
    """Apply the SD definition to every reference scale.

    Input shape (M, ..., N), output shape (M, ...). Entry a equals
    scaling_distance(profiles, reference_index=a). There are no metric
    or averaging options; all entries are full L1 sums.
    """
    profiles = np.asarray(profiles, dtype=np.float64)
    return np.stack([scaling_distance(profiles, reference_index=a)
                     for a in range(profiles.shape[0])])


def state_fidelity(state_a: np.ndarray, state_b: np.ndarray) -> float:
    """
    Return normalized squared-overlap fidelity between two pure states.
    """

    a = np.asarray(state_a, dtype=np.complex128)
    b = np.asarray(state_b, dtype=np.complex128)
    norm_a = float(np.vdot(a, a).real)
    norm_b = float(np.vdot(b, b).real)
    if not np.isfinite(norm_a) or not np.isfinite(norm_b) or norm_a <= 0 or norm_b <= 0:
        raise ValueError("states must have finite positive squared norms")
    overlap = np.vdot(a / np.sqrt(norm_a), b / np.sqrt(norm_b))
    return float(np.clip(abs(overlap)**2, 0.0, 1.0))


