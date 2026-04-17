"""Sparse eigenvalue solver for the site-basis Hamiltonian."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ..model.grid_model import GridModel


@dataclass
class SolveResult:
    eigenvalues_t: np.ndarray          # shape (k,), in units of t (real, sorted asc)
    eigenvectors: np.ndarray           # shape (N, k), complex
    grid_states: np.ndarray            # shape (k, Nx, Ny), complex, NaN on walls
    t_meV: float                       # conversion factor: E_meV = eig_t * t_meV

    @property
    def eigenvalues_meV(self) -> np.ndarray:
        return self.eigenvalues_t * self.t_meV


def solve(
    H: sp.csr_matrix,
    grid: GridModel,
    k: int = 10,
    t_meV: float = 1.0,
    which: str = "SA",
) -> SolveResult:
    """Compute the lowest ``k`` eigenpairs of ``H`` and reshape onto the grid.

    Parameters
    ----------
    H : sparse CSR
        Hamiltonian in units of t.
    grid : GridModel
        Used to reshape eigenvectors onto the (Nx, Ny) canvas.
    k : int
        Number of eigenpairs (clamped to N-1 for ARPACK or resolved densely for
        small problems).
    t_meV : float
        Physical hopping amplitude in meV, used only for the energy conversion
        stored in the result.
    which : str
        ARPACK selector (``"SA"`` = smallest algebraic, ``"SM"`` = smallest
        magnitude, ``"LA"`` = largest, etc.).
    """
    N = H.shape[0]
    if N == 0:
        raise ValueError("Hamiltonian has size 0 — draw some allowed pixels first.")

    k = int(k)
    if k < 1:
        raise ValueError("k must be >= 1")

    # ARPACK needs k < N; for tiny problems, fall back to a dense solve.
    if N <= 50 or k >= N:
        dense = H.toarray()
        # Ensure Hermitian to machine precision before eigh
        dense = 0.5 * (dense + dense.conj().T)
        eigvals, eigvecs = np.linalg.eigh(dense)
        eigvals = eigvals[:k]
        eigvecs = eigvecs[:, :k]
    else:
        # sigma=0 + shift-invert gives the lowest eigenvalues fast on large
        # sparse H. Fall back to plain eigsh if shift-invert fails.
        try:
            eigvals, eigvecs = spla.eigsh(H, k=k, sigma=0.0, which="LM")
        except Exception:
            eigvals, eigvecs = spla.eigsh(H, k=k, which=which)
        order = np.argsort(eigvals)
        eigvals = eigvals[order]
        eigvecs = eigvecs[:, order]

    # Reshape each eigenvector onto the (Nx, Ny) canvas, NaN on walls.
    grid_states = np.full((k, grid.Nx, grid.Ny), np.nan + 0j, dtype=np.complex128)
    site_xy = grid.index_to_site()     # (N, 2) -> (ix, iy)
    for n in range(k):
        grid_states[n, site_xy[:, 0], site_xy[:, 1]] = eigvecs[:, n]

    return SolveResult(
        eigenvalues_t=np.asarray(eigvals, dtype=np.float64),
        eigenvectors=np.asarray(eigvecs, dtype=np.complex128),
        grid_states=grid_states,
        t_meV=float(t_meV),
    )
