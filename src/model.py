"""Hamiltonians for long-range two-magnon calculations.

Full-space models use an open L-site chain, Pauli X/Y/Z operators, an
all-up vacuum, and the ordered hard-core basis |i,j>, 0 <= i < j < L.
One down spin is one magnon and hbar=1. Define

    H_XY = -sum_{i<j} Jxy/|i-j|**alpha * (X_i X_j + Y_i Y_j).

The homogeneous model adds -Jz sum_i Z_i Z_{i+1}. By default its vacuum
energy -(L-1)*Jz is subtracted; the open-boundary energy terms are retained.
The impurity model instead adds -4*Jz*P_down[a]*P_down[b], with
a=L//2-1 and b=L//2. It is not an isolated ZZ bond.

The Q=0 homogeneous model is an infinite-chain relative-coordinate
reduction truncated to r=1,...,N, not a momentum block of the finite open
chain. Its bulk two-magnon Ising constant 8*Jz (relative to the vacuum)
is omitted, as in the original implementation. No additional kinetic
energy shift is added.

Callers provide integer L >= 2 and n_relative >= 1, finite positive
Jxy (or J) and alpha, and finite Jz of either sign.

Full-space Hamiltonians can also be returned as a LinearOperator using
build_matrix_free_two_magnon. The "dense" backend uses ordinary L-by-L
matrix products; "fft" uses zero-padded Toeplitz convolution. Both apply
the same open-chain Hamiltonian without storing its D-by-D matrix.

"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.fft import fft, ifft, next_fast_len
from scipy.sparse import coo_matrix, csr_matrix, diags
from scipy.sparse.linalg import LinearOperator


@dataclass(frozen=True)
class TwoMagnonBasis:
    """Lexicographic ordered-pair basis and pair-to-row lookup.

    ``states`` has shape (L*(L-1)//2, 2), with zero-based site indices.
    """

    L: int
    states: np.ndarray
    index: dict[tuple[int, int], int]

    @property
    def dim(self) -> int:
        return int(self.states.shape[0])


def build_two_magnon_basis(L: int) -> TwoMagnonBasis:
    """Return all pairs 0 <= i < j < L in lexicographic order."""

    states = np.asarray(
        [(i, j) for i in range(L) for j in range(i + 1, L)],
        dtype=np.int64,
    )
    index = {tuple(pair): row for row, pair in enumerate(states)}
    return TwoMagnonBasis(L=int(L), states=states, index=index)


def one_magnon_hopping(L: int, Jxy: float, alpha: float) -> np.ndarray:
    """Return open-chain hopping h[i,j]=-2*Jxy/|i-j|**alpha, h[i,i]=0."""

    sites = np.arange(L, dtype=np.float64)
    distances = np.abs(sites[:, None] - sites[None, :])
    hopping = np.zeros((L, L), dtype=np.float64)
    off_diagonal = distances > 0
    hopping[off_diagonal] = -2.0 * Jxy / distances[off_diagonal] ** alpha
    return hopping


def _homogeneous_diagonal(
    basis: TwoMagnonBasis,
    Jz: float,
    *,
    include_vacuum_offset: bool = False,
) -> np.ndarray:
    """Shared open-chain ZZ energies for CSR and matrix-free operators."""

    n1 = basis.states[:, 0]
    n2 = basis.states[:, 1]
    walls = 4 - (n1 == 0) - (n2 == basis.L - 1) - 2 * (n2 == n1 + 1)
    diagonal = 2.0 * float(Jz) * walls.astype(np.float64)
    if include_vacuum_offset:
        diagonal -= (basis.L - 1) * float(Jz)
    return diagonal


def _impurity_diagonal(basis: TwoMagnonBasis, Jz: float) -> np.ndarray:
    """Shared -4*Jz*P_down[a]*P_down[b] energies; a=L//2-1, b=L//2."""

    diagonal = np.zeros(basis.dim, dtype=np.float64)
    center = (basis.L // 2 - 1, basis.L // 2)
    diagonal[basis.index[center]] = -4.0 * float(Jz)
    return diagonal


def _build_xy(basis: TwoMagnonBasis, Jxy: float, alpha: float) -> csr_matrix:
    """Project long-range hopping onto the hard-core ordered-pair basis."""

    rows: list[int] = []
    columns: list[int] = []
    values: list[float] = []
    factors = {distance: distance ** (-alpha) for distance in range(1, basis.L)}
    for row, pair in enumerate(basis.states):
        occupied = (int(pair[0]), int(pair[1]))
        for particle, origin in enumerate(occupied):
            spectator = occupied[1 - particle] # particle 0 and 1 
            for target in range(basis.L):
                if target == origin or target == spectator:
                    continue
                new_pair = tuple(sorted((target, spectator)))
                rows.append(row)
                columns.append(basis.index[new_pair])
                values.append(-2.0 * Jxy * factors[abs(target - origin)])
    hamiltonian = coo_matrix(
        (values, (rows, columns)),
        shape=(basis.dim, basis.dim),
        dtype=np.float64,
    ).tocsr()
    return hamiltonian


def build_two_magnon_homogeneous(
    L: int,
    Jxy: float,
    alpha: float,
    Jz: float,
    *,
    include_vacuum_offset: bool = False,
) -> tuple[csr_matrix, TwoMagnonBasis]:
    """Return the homogeneous open-chain CSR Hamiltonian and its basis.

    With ``include_vacuum_offset=True``, the matrix is exactly
    H_XY - Jz*sum_i Z_i Z_{i+1} restricted to two magnons. Otherwise,
    +(L-1)*Jz times the identity is added to set the vacuum energy to zero.
    Each unlike-spin nearest-neighbour bond then costs 2*Jz. This includes
    boundary effects, rather than using only a nearest-neighbour attraction.
    The dimension is L*(L-1)//2. Jz may have either sign.
    """

    basis = build_two_magnon_basis(L)
    diagonal = _homogeneous_diagonal(
        basis, Jz, include_vacuum_offset=include_vacuum_offset
    )
    hamiltonian = _build_xy(basis, Jxy, alpha) + diags(diagonal, format="csr")
    return hamiltonian, basis


def build_two_magnon_impurity(
    L: int,
    Jxy: float,
    alpha: float,
    Jz: float,
) -> tuple[csr_matrix, TwoMagnonBasis]:
    """Return H_XY - 4*Jz*P_down[a]*P_down[b] as CSR, plus its basis.

    Here a=L//2-1 and b=L//2 (zero-based). For even L these are the
    reflection-symmetric central sites; for odd L the same index rule is
    used. Only |a,b> has interaction energy -4*Jz. No homogeneous ZZ term
    or identity offset is included. The factor 4 is fixed, not configurable.
    """

    basis = build_two_magnon_basis(L)
    diagonal = _impurity_diagonal(basis, Jz)
    hamiltonian = _build_xy(basis, Jxy, alpha) + diags(diagonal, format="csr")
    return hamiltonian, basis

# LinearOperator version of the two-magnon Hamiltonian, for matrix-free applications.

class HardCoreTwoMagnonOperator(LinearOperator):
    """Exact matrix-free Hamiltonian on the lexicographic ordered-pair basis.

    Embed c[i,j] as Psi[i,j]=Psi[j,i]=c[i,j]/sqrt(2), with Psi[i,i]=0.
    Project h@Psi + Psi@h back onto i<j and add pair_diagonal*c. Projection
    enforces the hard-core constraint. No D-by-D matrix is constructed.

    ``hopping`` is a finite, real symmetric L-by-L matrix with zero diagonal.
    All diagonal energies belong in ``pair_diagonal``. The "dense" backend
    uses ordinary matrix products. The "fft" backend additionally requires Toeplitz
    hopping and uses zero padding of length >= 2*L-1, so the chain remains
    open, without wraparound bonds. FFT changes only floating-point rounding.

    Both backends accept complex states and batches of column vectors.
    Parameter arrays are copied and made read-only to keep the stored FFT
    kernel and diagonal energies consistent with the operator.
    """

    def __init__(
        self,
        hopping: np.ndarray,
        pair_diagonal: np.ndarray | None = None,
        *,
        hopping_backend: str = "dense",
    ) -> None:
        hopping = np.array(hopping, dtype=np.float64, copy=True)
        if hopping_backend not in ("dense", "fft"):
            raise ValueError("hopping_backend must be 'dense' or 'fft'")

        self.L = hopping.shape[0]
        self.left, self.right = np.triu_indices(self.L, k=1)
        self.left.setflags(write=False)
        self.right.setflags(write=False)
        hopping.setflags(write=False)
        self.hopping = hopping
        self.hopping_backend = hopping_backend
        if hopping_backend == "fft":
            self._fft_length = next_fast_len(2 * self.L - 1)
            kernel = np.zeros(self._fft_length, dtype=np.float64)
            kernel[:self.L] = hopping[:, 0]
            kernel[-self.L + 1:] = hopping[:0:-1, 0]
            self._kernel_fft = fft(kernel, workers=1)[:, None]
            self._kernel_fft.setflags(write=False)

        dim = int(self.left.size)
        if pair_diagonal is None:
            pair_diagonal = np.zeros(dim, dtype=np.float64)
        diagonal = np.array(pair_diagonal, dtype=np.float64, copy=True)
        diagonal.setflags(write=False)
        self.pair_diagonal = diagonal
        super().__init__(dtype=np.dtype(np.complex128), shape=(dim, dim))

    @property
    def trace_value(self) -> float:
        """Return trace(H), since the hopping contribution has zero diagonal."""

        return float(np.sum(self.pair_diagonal))

    def _matvec(self, vector: np.ndarray) -> np.ndarray:
        """Apply H to one two-magnon state and return a vector of shape (D,)."""
        vector = np.asarray(vector, dtype=np.complex128).reshape(-1)
        if self.hopping_backend == "fft":
            return self._matmat(vector[:, None])[:, 0]
        psi = np.zeros((self.L, self.L), dtype=np.complex128)
        psi[self.left, self.right] = vector / np.sqrt(2.0)
        psi[self.right, self.left] = vector / np.sqrt(2.0)
        evolved = self.hopping @ psi + psi @ self.hopping
        return np.sqrt(2.0) * evolved[self.left, self.right] + self.pair_diagonal * vector

    def _rmatvec(self, vector: np.ndarray) -> np.ndarray:
        """Apply H^dagger, which equals H because H is real symmetric."""
        return self._matvec(vector)

    def _matmat(self, matrix: np.ndarray) -> np.ndarray:
        matrix = np.asarray(matrix, dtype=np.complex128)
        columns = matrix.shape[1]
        if columns == 0:
            return np.empty((self.shape[0], 0), dtype=np.complex128)
        if self.hopping_backend == "fft":
            psi = np.zeros((self.L, self.L, columns), dtype=np.complex128)
            psi[self.left, self.right] = matrix / np.sqrt(2.0)
            psi[self.right, self.left] = matrix / np.sqrt(2.0)
            transformed = fft(
                psi.reshape(self.L, -1), n=self._fft_length, axis=0, workers=1
            )
            first = ifft(transformed * self._kernel_fft, axis=0, workers=1)
            first = first[:self.L].reshape(self.L, self.L, columns)
            # Psi and h are symmetric, not necessarily Hermitian as a pair:
            # Psi@h = (h@Psi).T. Do not conjugate complex wave amplitudes.
            result = np.sqrt(2.0) * (
                first[self.left, self.right] + first[self.right, self.left]
            )
            return result + self.pair_diagonal[:, None] * matrix

        psi = np.zeros((columns, self.L, self.L), dtype=np.complex128)
        psi[:, self.left, self.right] = matrix.T / np.sqrt(2.0)
        psi[:, self.right, self.left] = matrix.T / np.sqrt(2.0)
        evolved = self.hopping @ psi + psi @ self.hopping
        result = np.sqrt(2.0) * evolved[:, self.left, self.right]
        return result.T + self.pair_diagonal[:, None] * matrix

    def _rmatmat(self, matrix: np.ndarray) -> np.ndarray:
        return self._matmat(matrix)


def build_matrix_free_two_magnon(
    L: int,
    Jxy: float,
    alpha: float,
    Jz: float,
    model: str,
    *,
    hopping_backend: str = "dense",
    include_vacuum_offset: bool = False,
) -> tuple[HardCoreTwoMagnonOperator, TwoMagnonBasis]:
    """Return a full-space LinearOperator and its ordered two-magnon basis.

    ``model`` is "homogeneous" or "impurity". ``hopping_backend`` is
    "dense" (ordinary matrix products) or "fft" (open-chain convolution).
    These refer to single-particle hopping, not a dense D-by-D Hamiltonian.
    The interaction diagonals are shared with the corresponding CSR builders.
    The impurity factor is fixed at 4. ``include_vacuum_offset=True`` is
    supported only for the homogeneous model, with the same meaning as in
    build_two_magnon_homogeneous; it is rejected for the impurity model.

    Apply H@psi or H@states; H.trace_value provides trace(H). For an
    exponential of a*H, the corresponding trace is a*H.trace_value.
    """

    if model not in ("homogeneous", "impurity"):
        raise ValueError("model must be 'homogeneous' or 'impurity'")
    if model == "impurity" and include_vacuum_offset:
        raise ValueError("include_vacuum_offset is only supported for homogeneous")
    basis = build_two_magnon_basis(L)
    if model == "homogeneous":
        diagonal = _homogeneous_diagonal(
            basis, Jz, include_vacuum_offset=include_vacuum_offset
        )
    else:
        diagonal = _impurity_diagonal(basis, Jz)
    operator = HardCoreTwoMagnonOperator(
        one_magnon_hopping(L, Jxy, alpha),
        diagonal,
        hopping_backend=hopping_backend,
    )
    return operator, basis


def build_relative_hamiltonian(
    n_relative: int,
    J: float,
    alpha: float,
    Jz: float,
) -> np.ndarray:
    """Return the dense homogeneous Q=0 Hamiltonian on r=1,...,N.

    N=n_relative is a relative-distance cutoff, not a physical spin-chain
    length. For positive r,r', the entries are

        H[r,r'] = -4*J/(r+r')**alpha
                  -4*J/abs(r-r')**alpha       (only when r != r')
                  -4*Jz*delta[r,1]*delta[r',1].

    Thus the image term remains on the diagonal as -4*J/(2*r)**alpha.
    There is no periodic wrapping. The bulk Ising constant 8*Jz is omitted
    and no kinetic constant is added.
    """

    positions = np.arange(1, n_relative + 1, dtype=np.float64)
    difference = positions[:, None] - positions[None, :]
    image_distance = positions[:, None] + positions[None, :]
    hamiltonian = -4.0 * J / image_distance**alpha
    off_diagonal = difference != 0.0
    hamiltonian[off_diagonal] += (
        -4.0 * J / np.abs(difference[off_diagonal]) ** alpha
    )
    hamiltonian[0, 0] -= 4.0 * float(Jz)
    return hamiltonian
