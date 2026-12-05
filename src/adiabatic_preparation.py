"""Double-well preparation without Ising interactions, using a separate clock t_prep."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.sparse.linalg import eigsh, expm_multiply

from .model import TwoMagnonBasis, HardCoreTwoMagnonOperator
from .state import two_magnon_gaussian_state, two_magnon_fock_state
from .metric import state_fidelity


def double_well_potential(L: int, curvature: float, centers: tuple[float, float],
                          *, cap: float | None = None) -> np.ndarray:
    """Return W(n)=min(kappa*min((n-cL)^2,(n-cR)^2,R^2), cap).

    R=(cR-cL-1)/2; cap=None omits the outer cap. Pair |i,j> has energy W_i+W_j.
    """
    left, right = centers
    radius = (right-left-1)/2
    sites = np.arange(L, dtype=float)
    potential = curvature*np.minimum(np.minimum((sites-left)**2, (sites-right)**2), radius**2)
    if cap is not None:
        potential = np.minimum(potential, cap)
    return potential


def build_preparation_operator(basis: TwoMagnonBasis, hopping: np.ndarray,
                               curvature: float, centers: tuple[float, float], *,
                               hopping_scale: float = 1.0, cap: float | None = None,
                               hopping_backend: str = 'fft') -> HardCoreTwoMagnonOperator:
    """Return hopping_scale*H_XY plus the two-well potential, without Ising terms."""
    potential = double_well_potential(basis.L, curvature, centers, cap=cap)
    diagonal = potential[basis.states[:, 0]] + potential[basis.states[:, 1]]
    return HardCoreTwoMagnonOperator(hopping_scale*np.asarray(hopping), diagonal,
                                    hopping_backend=hopping_backend)


def _static_state(operator, target, tolerance):
    """Return the ground state phase-aligned with the target and its diagnostics."""
    values, vectors = eigsh(operator, k=1, which='SA', v0=target,
                            tol=tolerance, maxiter=5000)
    energy = float(values[0])
    state = np.asarray(vectors[:, 0], dtype=complex).copy()
    state *= np.exp(-1j*np.angle(np.vdot(target, state)))
    return dict(state=state, energy=energy,
                target_fidelity=state_fidelity(target, state),
                residual_norm=float(np.linalg.norm(operator @ state-energy*state)))


def optimize_curvature(basis: TwoMagnonBasis, hopping: np.ndarray,
                       centers: tuple[float, float], sigma: float, *, J: float = 1.0,
                       curvature_bounds: tuple[float, float] | None = None,
                       cap: float | None = None, hopping_backend: str = 'fft') -> dict:
    """Optimize log curvature for ground-state overlap with a zero-momentum Gaussian.

    Return curvature, ground state, target fidelity, energy, and residual.
    """
    left, right = centers
    target = two_magnon_gaussian_state(basis, (left, right), sigma, (0., 0.))
    if curvature_bounds is None:
        estimate = 6*J/sigma**4
        curvature_bounds = (max(1e-8*J, estimate/30), min(2*J, 30*estimate))
    lower, upper = curvature_bounds

    def solve(curvature, tolerance):
        """Evaluate the ground state at one curvature."""
        operator = build_preparation_operator(basis, hopping, curvature, centers,
                                              cap=cap, hopping_backend=hopping_backend)
        return _static_state(operator, target, tolerance)

    optimization = minimize_scalar(
        lambda log_kappa: -solve(float(np.exp(log_kappa)), 3e-8)['target_fidelity'],
        bounds=(np.log(lower), np.log(upper)), method='bounded',
        options={'xatol': 1e-2, 'maxiter': 35})
    if not optimization.success:
        raise RuntimeError(f'Curvature optimization failed: {optimization.message}')
    curvature = float(np.exp(optimization.x))
    return dict(curvature=curvature, curvature_bounds=np.array([lower, upper]),
                optimization_evaluations=int(optimization.nfev), target_state=target,
                **solve(curvature, 2e-10))


def smoothstep(u: float | np.ndarray) -> float | np.ndarray:
    """Return 10u^3-15u^4+6u^5; on [0,1], endpoint first and second derivatives vanish."""
    values = np.asarray(u, dtype=float)
    result = 10*values**3-15*values**4+6*values**5
    return float(result) if result.ndim == 0 else result


def evolve_preparation(basis: TwoMagnonBasis, hopping: np.ndarray,
                       centers: tuple[float, float], final_curvature: float,
                       total_time: float, dt_target: float, *,
                       initial_curvature: float = 2.0, cap: float = 12.0,
                       renormalize_each_step: bool = True, hopping_backend: str = 'fft',
                       initial_centers: tuple[int, int] | None = None,
                       center_motion_start: float = 0.2) -> dict:
    """Ramp hopping and confinement using midpoint propagation, with hbar=1.

    Initial well centers default to centers; the Fock sites use their integer parts.
    Wells move after t_prep/total_time=center_motion_start. Return the state and
    diagnostics; maximum_step_norm_error is measured before renormalization.
    """
    final_centers = np.asarray(centers, dtype=float)
    start_centers = np.asarray(centers if initial_centers is None else initial_centers, dtype=float)
    left, right = start_centers
    state = two_magnon_fock_state(basis, int(left), int(right))
    steps = int(np.ceil(total_time/dt_target))
    dt = total_time/steps
    max_error = 0.
    for step in range(steps):
        u = (step+0.5)/steps
        schedule = smoothstep(u)
        motion = 0.0 if u <= center_motion_start else smoothstep(
            (u-center_motion_start)/(1-center_motion_start))
        current_centers = tuple(start_centers+motion*(final_centers-start_centers))
        curvature = initial_curvature+(final_curvature-initial_curvature)*schedule
        operator = build_preparation_operator(basis, hopping, curvature, current_centers,
                                              hopping_scale=schedule, cap=cap,
                                              hopping_backend=hopping_backend)
        state = expm_multiply((-1j*dt)*operator, state, traceA=(-1j*dt)*operator.trace_value)
        norm = float(np.linalg.norm(state))
        if not np.isfinite(norm) or norm == 0:
            raise FloatingPointError('ramp produced a nonfinite or zero state norm')
        max_error = max(max_error, abs(norm-1))
        if renormalize_each_step:
            state /= norm
    return dict(state=state, steps=steps, actual_dt=dt, total_time=total_time,
                maximum_step_norm_error=max_error, final_norm_error=abs(float(np.linalg.norm(state))-1))


def apply_phase_imprint(state: np.ndarray, basis: TwoMagnonBasis, k: float,
                        centers: tuple[float, float]) -> np.ndarray:
    """Apply phi(n)=k*(n-cL) on the left half and -k*(n-cR) on the right.

    Each pair gains exp(i[phi(i)+phi(j)]), giving separated packets momenta (+k,-k).
    """
    left, right = centers
    state = np.asarray(state, dtype=complex)
    sites = np.arange(basis.L)
    phase = np.where(sites <= (basis.L-1)/2, k*(sites-left), -k*(sites-right))
    return state*np.exp(1j*(phase[basis.states[:, 0]]+phase[basis.states[:, 1]]))
