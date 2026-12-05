"""Exact and Strang-split evolution for time-independent Hamiltonians, with hbar=1.

Exact solvers return trajectories; Strang returns the final state and diagnostics.
No energy shift or renormalization is applied.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import eigh
from scipy.sparse import spmatrix
from scipy.sparse.linalg import LinearOperator, expm_multiply

from .model import HardCoreTwoMagnonOperator


def _prepare_inputs(
    initial_states: np.ndarray,
    times: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Convert a state or row-wise batch to the common array layout."""
    states = np.asarray(initial_states, dtype=np.complex128)
    single_state = states.ndim == 1
    if single_state:
        states = states[None, :]
    return states, np.asarray(times, dtype=np.float64), single_state


def evolve_k0_exact(
    hamiltonian: np.ndarray,
    initial_states: np.ndarray,
    times: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Diagonalize a dense Hermitian Q=0 Hamiltonian and return (states, eigenvalues).

    Reuse the eigensystem for all initial states and arbitrary requested times.
    The input Hamiltonian is not overwritten.
    """
    hamiltonian = np.asarray(hamiltonian)
    states, times, single_state = _prepare_inputs(
        initial_states, times
    )
    eigenvalues, eigenvectors = eigh(
        hamiltonian, overwrite_a=False, check_finite=False
    )
    coefficients = eigenvectors.conj().T @ states.T
    phases = np.exp(-1j * times[:, None] * eigenvalues[None, :])
    evolved = np.einsum(
        "nk,tk,kp->tpn", eigenvectors, phases, coefficients, optimize=True
    )
    evolved = np.asarray(evolved, dtype=np.complex128)
    return (evolved[:, 0, :] if single_state else evolved), eigenvalues


def evolve_two_magnon_expm(
    hamiltonian: np.ndarray | spmatrix | LinearOperator,
    initial_states: np.ndarray,
    times: np.ndarray,
    *,
    trace_h: complex | None = None,
) -> np.ndarray:
    """Apply expm_multiply to dense, sparse, or matrix-free Hamiltonians.

    Multiple times must be increasing and uniformly spaced; a single time is allowed.
    trace_h is trace(H), inferred from the matrix or its trace_value attribute.
    """

    states, times, single_state = _prepare_inputs(initial_states, times)
    if trace_h is None:
        trace_h = (hamiltonian.trace_value if isinstance(hamiltonian, LinearOperator)
                   else hamiltonian.diagonal().sum())
    trace_h = complex(trace_h)
    columns = states.T
    if times.size == 1:
        t = float(times[0])
        if t == 0.0:
            propagated = columns.copy()
        else:
            propagated = expm_multiply(
                (-1j * t) * hamiltonian, columns, traceA=(-1j * t) * trace_h
            )
        evolved = np.asarray(propagated, dtype=np.complex128).T[None, :, :]
    else:
        propagated = expm_multiply(
            -1j * hamiltonian,
            columns,
            start=float(times[0]),
            stop=float(times[-1]),
            num=times.size,
            endpoint=True,
            traceA=-1j * trace_h,
        )
        evolved = np.asarray(propagated, dtype=np.complex128).transpose(0, 2, 1)
    return evolved[:, 0, :] if single_state else evolved


def evolve_from_eigensystem(
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    initial_states: np.ndarray,
    times: np.ndarray,
) -> np.ndarray:
    """Evolve from a complete orthonormal eigensystem with eigenvectors in columns.

    Reuse initial-state projections at all times; column blocks support memory-mapped
    real eigenvectors without a full complex copy.
    """
    energies = np.asarray(eigenvalues, dtype=float)
    vectors = np.asarray(eigenvectors)
    D = energies.size
    states, times, single = _prepare_inputs(initial_states, times)
    coefficients = np.empty((D, states.shape[0]), dtype=np.complex128)
    block_size = 256
    for start in range(0, D, block_size):
        stop = min(start+block_size, D)
        block = vectors[:, start:stop]
        if np.iscomplexobj(block):
            coefficients[start:stop] = block.conj().T @ states.T
        else:
            coefficients[start:stop] = (block.T @ states.real.T
                                        + 1j*(block.T @ states.imag.T))
    evolved = np.zeros((times.size, states.shape[0], D), dtype=np.complex128)
    for index, time in enumerate(times):
        weighted = np.exp(-1j*time*energies)[:, None]*coefficients
        for start in range(0, D, block_size):
            stop = min(start+block_size, D)
            block = vectors[:, start:stop]
            weights = weighted[start:stop]
            if np.iscomplexobj(block):
                contribution = block @ weights
            else:
                contribution = block @ weights.real + 1j*(block @ weights.imag)
            evolved[index] += contribution.T
    return evolved[:, 0] if single else evolved


def evolve_strang(hamiltonian: HardCoreTwoMagnonOperator, state: np.ndarray,
                  total_time: float, dt_target: float) -> dict:
    """Apply XY(dt/2), interaction(dt), XY(dt/2), without renormalization.

    Use ceil(total_time/dt_target) steps to reach the endpoint exactly.
    Return the final state, step information, and maximum squared-norm drift.
    """
    state = np.asarray(state, dtype=complex)
    norm0 = float(np.vdot(state, state).real)
    steps = int(np.ceil(total_time/dt_target))
    dt = total_time/steps if steps else 0.
    if steps == 0:
        return dict(state=state.copy(), steps=0, actual_dt=dt,
                    total_time=0., maximum_norm_drift=0.)
    xy = HardCoreTwoMagnonOperator(hamiltonian.hopping,
                                  hopping_backend=hamiltonian.hopping_backend)
    half_step = (-0.5j*dt)*xy
    phase = np.exp(-1j*dt*hamiltonian.pair_diagonal)
    evolved = state.copy()
    maximum_norm_drift = 0.
    for _ in range(steps):
        evolved = expm_multiply(half_step, evolved, traceA=0.)
        evolved *= phase
        evolved = expm_multiply(half_step, evolved, traceA=0.)
        norm = float(np.vdot(evolved, evolved).real)
        if not np.isfinite(norm) or norm == 0:
            raise FloatingPointError('nonfinite or zero norm during Strang evolution')
        maximum_norm_drift = max(maximum_norm_drift, abs(norm-norm0))
    return dict(state=evolved, steps=steps, actual_dt=dt, total_time=total_time,
                maximum_norm_drift=maximum_norm_drift)
