"""Unit-normalized complex initial states.

Relative states use r=1,...,N; full states use ordered pairs i<j.
Normalization is the discrete sum of squared amplitudes."""

from __future__ import annotations

import numpy as np

from .model import TwoMagnonBasis


def _normalize_state(state: np.ndarray) -> np.ndarray:
    """Normalize amplitudes without changing shape; reject zero/nonfinite norm."""

    state = np.asarray(state, dtype=np.complex128)
    norm = float(np.linalg.norm(state))
    if not np.isfinite(norm) or norm == 0.0:
        raise ValueError("state norm must be finite and nonzero on the chosen grid")
    return state / norm


def relative_gaussian_state(
    N: int, center: float, sigma: float, k: float,
) -> np.ndarray:
    """Return normalized exp(-(r-center)^2/(2*sigma^2)-1j*k*r), r=1,...,N."""

    r = np.arange(1, N + 1, dtype=np.float64)
    envelope = np.exp(-0.5 * ((r - center) / sigma) ** 2)
    return _normalize_state(envelope * np.exp(-1j * k * r))


def relative_sinc_state(
    N: int, center: float, delta_k: float, k: float,
) -> np.ndarray:
    """Return normalized sin(u)/u*exp(-1j*k*r), u=delta_k*(r-center)."""

    r = np.arange(1, N + 1, dtype=np.float64)
    envelope = np.sinc(delta_k * (r - center) / np.pi)
    return _normalize_state(envelope * np.exp(-1j * k * r))


def relative_super_gaussian_state(
    N: int, center: float, sigma: float, k: float, order: int = 4,
) -> np.ndarray:
    """Return normalized exp(-((r-center)/width)**(2*order)-1j*k*r).

    width=sigma, except order=1 uses sqrt(2)*sigma to match the Gaussian."""

    r = np.arange(1, N + 1, dtype=np.float64)
    width = np.sqrt(2.0) * sigma if order == 1 else sigma
    envelope = np.exp(-((r - center) / width) ** (2 * order))
    return _normalize_state(envelope * np.exp(-1j * k * r))


def two_magnon_gaussian_state(
    basis: TwoMagnonBasis,
    centers: tuple[float, float],
    sigma: float,
    momenta: tuple[float, float],
) -> np.ndarray:
    """Return an ordered-product Gaussian on i<j, with no exchange term.

    Amplitude: exp(-((i-x_left)^2+(j-x_right)^2)/(2*sigma^2))
               * exp(1j*(k_left*i+k_right*j)), then normalize."""

    x_left, x_right = centers
    k_left, k_right = momenta
    n1 = basis.states[:, 0].astype(np.float64)
    n2 = basis.states[:, 1].astype(np.float64)
    envelope = np.exp(
        -((n1 - x_left) ** 2 + (n2 - x_right) ** 2) / (2.0 * sigma**2)
    )
    phase = np.exp(1j * (k_left * n1 + k_right * n2))
    return _normalize_state(envelope * phase)


def two_magnon_fock_state(
    basis: TwoMagnonBasis, left_site: int, right_site: int,
) -> np.ndarray:
    """Return unit amplitude at zero-based (left_site, right_site), left<right."""

    state = np.zeros(basis.dim, dtype=np.complex128)
    state[basis.index[(left_site, right_site)]] = 1.0
    return state
