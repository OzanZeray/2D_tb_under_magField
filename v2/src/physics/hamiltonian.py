"""Build the tight-binding Hamiltonian on a pixel grid with a wall mask.

    H = sum_i (4 t) |i><i|  +  sum_<ij> (-t) exp(i theta_ij) |i><j| + h.c.

where only allowed pixels (mask == False) are in the basis and ``theta_ij`` is
the Peierls phase from the chosen gauge. The returned matrix is expressed in
UNITS OF t; the caller multiplies by a physical ``t`` (in meV or J) for
display.

The assembly is vectorised with numpy: for realistic grids it is ~10x faster
than a Python double loop. Correctness is guarded by unit tests that compare
the resulting spectrum against gauge-invariant reference points (box limit,
other gauges, Hermiticity).
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
import scipy.sparse as sp

from ..model.grid_model import GridModel


# Supported gauges. Kept in one place so builder and tests agree.
_SUPPORTED_GAUGES = ("landau_x", "landau_y", "symmetric")


def _peierls_phases(
    gauge: str,
    ix_x: np.ndarray, iy_x: np.ndarray,
    ix_y: np.ndarray, iy_y: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised Peierls phases for +x hops (at start sites ix_x, iy_x) and
    +y hops (at start sites ix_y, iy_y).

    See ``src.physics.gauges`` for the per-hop formulas — this is the
    broadcast version of those.
    """
    if gauge == "landau_x":
        theta_x = np.zeros(ix_x.shape, dtype=np.float64)
        theta_y = (2.0 * math.pi * alpha) * ix_y.astype(np.float64)
    elif gauge == "landau_y":
        theta_x = (-2.0 * math.pi * alpha) * iy_x.astype(np.float64)
        theta_y = np.zeros(ix_y.shape, dtype=np.float64)
    elif gauge == "symmetric":
        theta_x = (-math.pi * alpha) * iy_x.astype(np.float64)
        theta_y = (math.pi * alpha) * ix_y.astype(np.float64)
    else:
        raise ValueError(
            f"unknown gauge {gauge!r}; expected one of {_SUPPORTED_GAUGES}"
        )
    return theta_x, theta_y


def build_hamiltonian(
    grid: GridModel,
    gauge: str = "landau_x",
    alpha: float = 0.0,
    dtype: Literal["complex128", "float64"] = "complex128",
    on_site_t: np.ndarray | None = None,
) -> sp.csr_matrix:
    """Return the site-basis Hamiltonian as a sparse CSR matrix in units of t.

    Parameters
    ----------
    grid : GridModel
        Provides shape and wall mask.
    gauge : str
        One of ``"landau_x"``, ``"landau_y"``, ``"symmetric"``.
    alpha : float
        Flux per plaquette in units of the flux quantum. ``alpha = 0`` reduces
        to the field-free 2D finite-difference Laplacian.
    dtype : str
        ``"complex128"`` (default) or ``"float64"``. Float is only correct when
        ``alpha == 0``; the builder raises otherwise.
    on_site_t : np.ndarray, optional
        Extra per-site on-site energy, already in UNITS OF t, as a 1-D array
        of length ``grid.allowed_count()`` ordered to match
        ``grid.site_index_map``. Added to the default ``4 t`` diagonal. Use
        this to add a gate-potential landscape. ``None`` (default) is
        equivalent to all zeros.

    Returns
    -------
    scipy.sparse.csr_matrix, shape (N, N), Hermitian.
    """
    if dtype == "float64" and alpha != 0.0:
        raise ValueError("float64 Hamiltonian requires alpha == 0")
    if gauge not in _SUPPORTED_GAUGES:
        raise ValueError(
            f"unknown gauge {gauge!r}; expected one of {_SUPPORTED_GAUGES}"
        )

    Nx, Ny = grid.Nx, grid.Ny
    allowed = ~grid.mask  # (Nx, Ny)
    N = int(allowed.sum())
    np_dtype = np.dtype(dtype)
    if N == 0:
        return sp.csr_matrix((0, 0), dtype=np_dtype)

    # Dense index map: allowed sites -> 0..N-1, walls -> -1.
    idx = np.full((Nx, Ny), -1, dtype=np.int64)
    idx[allowed] = np.arange(N, dtype=np.int64)

    # On-site 4t on the diagonal, plus optional per-site gate potential.
    diag_rows = np.arange(N, dtype=np.int64)
    diag_vals = np.full(N, 4.0, dtype=np_dtype)
    if on_site_t is not None:
        extra = np.asarray(on_site_t, dtype=np.float64).ravel()
        if extra.shape != (N,):
            raise ValueError(
                f"on_site_t shape {extra.shape} does not match allowed_count {N}"
            )
        diag_vals = diag_vals + extra.astype(np_dtype)

    # +x bonds: (ix, iy) -> (ix+1, iy) where both endpoints are allowed.
    mask_x = allowed[:-1, :] & allowed[1:, :]
    ix_x, iy_x = np.where(mask_x)
    i_x = idx[ix_x, iy_x]
    j_x = idx[ix_x + 1, iy_x]

    # +y bonds: (ix, iy) -> (ix, iy+1) where both endpoints are allowed.
    mask_y = allowed[:, :-1] & allowed[:, 1:]
    ix_y, iy_y = np.where(mask_y)
    i_y = idx[ix_y, iy_y]
    j_y = idx[ix_y, iy_y + 1]

    theta_x, theta_y = _peierls_phases(gauge, ix_x, iy_x, ix_y, iy_y, alpha)

    if np_dtype == np.complex128:
        h_x = -np.exp(1j * theta_x)
        h_y = -np.exp(1j * theta_y)
    else:
        # alpha must be 0 here -> theta is all zeros -> real amplitudes -t.
        h_x = np.full(ix_x.shape, -1.0, dtype=np_dtype)
        h_y = np.full(ix_y.shape, -1.0, dtype=np_dtype)

    # Assemble i->j and j->i (hermitian conjugate).
    rows = np.concatenate([diag_rows, i_x, j_x, i_y, j_y])
    cols = np.concatenate([diag_rows, j_x, i_x, j_y, i_y])
    data = np.concatenate(
        [
            diag_vals,
            h_x,
            np.conjugate(h_x) if np_dtype == np.complex128 else h_x,
            h_y,
            np.conjugate(h_y) if np_dtype == np.complex128 else h_y,
        ]
    )

    H = sp.coo_matrix((data, (rows, cols)), shape=(N, N)).tocsr()
    # Guard against tiny round-off asymmetry (matters downstream for ARPACK).
    H = 0.5 * (H + H.conj().T)
    return H
