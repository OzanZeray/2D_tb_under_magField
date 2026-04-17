"""Density-of-states helper.

Given a 1-D array of eigenvalues, returns a Gaussian-broadened DoS on a fine
energy grid:

    DoS(E) = sum_n (1 / (sigma * sqrt(2*pi))) * exp(-(E - E_n)^2 / (2 sigma^2))

Units of ``sigma`` and ``E`` match the units of the input eigenvalues.
"""

from __future__ import annotations

import math

import numpy as np


def compute_dos(
    eigenvalues: np.ndarray,
    sigma: float | None = None,
    n_points: int = 400,
    pad_sigmas: float = 4.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return ``(E_grid, dos_values, sigma_used)``.

    Parameters
    ----------
    eigenvalues : array, shape (N,)
        Sorted or unsorted real eigenvalues.
    sigma : float, optional
        Gaussian broadening. If ``None``, picks a sensible default based on the
        spacing of the eigenvalues.
    n_points : int
        Number of energy-grid points.
    pad_sigmas : float
        Energy axis extends ``pad_sigmas * sigma`` beyond the min/max eigenvalue.
    """
    e = np.asarray(eigenvalues, dtype=np.float64).ravel()
    if e.size == 0:
        return np.zeros(0), np.zeros(0), 0.0

    if sigma is None:
        span = float(e.max() - e.min()) if e.size > 1 else 1.0
        if span <= 0:
            span = 1.0
        # Heuristic: broadening ~ 2% of spectral range, but not smaller than
        # half the mean spacing so peaks don't alias between grid points.
        mean_gap = span / max(1, e.size - 1)
        sigma = max(0.5 * mean_gap, 0.02 * span)

    sigma = float(sigma)
    if sigma <= 0:
        sigma = 1e-12

    emin = float(e.min()) - pad_sigmas * sigma
    emax = float(e.max()) + pad_sigmas * sigma
    if emax <= emin:
        emax = emin + 1.0

    grid = np.linspace(emin, emax, int(max(2, n_points)))
    # Vectorised sum of Gaussians.
    diff = grid[:, None] - e[None, :]     # (n_points, N)
    norm = 1.0 / (sigma * math.sqrt(2.0 * math.pi))
    dos = norm * np.exp(-0.5 * (diff / sigma) ** 2).sum(axis=1)
    return grid, dos, sigma
