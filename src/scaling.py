"""Spatial rescaling; scale denotes the paper's lambda.

Inputs are evaluated at t_lambda=lambda**z*t; initial-state and time
scaling are handled by the caller. The final axis is spatial."""

from __future__ import annotations

import numpy as np


def rescale_relative_coordinate(probability: np.ndarray, scale: int) -> np.ndarray:
    """Contract positive-distance bins (r-1,r] by positive integer lambda.

    Block-sum onto N unit-width bins, keeping partial blocks and zero padding.
    Shape (..., N) and total mass are preserved; plotting handles mirroring."""
    p = np.asarray(probability, dtype=np.float64)
    mapped = np.zeros_like(p)
    blocks = np.add.reduceat(p, np.arange(0, p.shape[-1], scale), axis=-1)
    mapped[..., :blocks.shape[-1]] = blocks
    return mapped


def rescale_open_chain(
    density: np.ndarray,
    scale: float,
) -> np.ndarray:
    """Contract site bins about the chain center by lambda >= 1.

    Redistribute density/2 by bin overlap onto L unit bins in [-L/2,L/2].
    Return probabilities (..., L), without renormalization."""

    density = np.asarray(density, dtype=np.float64)
    L = density.shape[-1]

    site_edges = np.arange(L + 1, dtype=np.float64) - L / 2
    source_edges = site_edges / float(scale)
    bin_edges = site_edges

    flat_mass = (density / 2).reshape(-1, L)
    cumulative = np.zeros((flat_mass.shape[0], L + 1), dtype=np.float64)
    cumulative[:, 1:] = np.cumsum(flat_mass, axis=-1)
    mapped = np.empty_like(flat_mass)
    for row, profile_cdf in enumerate(cumulative):
        # Extend the CDF by its endpoint values.
        common_cdf = np.interp(bin_edges, source_edges, profile_cdf)
        mapped[row] = np.diff(common_cdf)
    return mapped.reshape(density.shape)
