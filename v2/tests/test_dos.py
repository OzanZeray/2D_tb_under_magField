"""Density-of-states helper tests."""

import math

import numpy as np
import pytest

from src.physics.dos import compute_dos


def test_dos_empty_returns_empty():
    grid, dos, sigma = compute_dos(np.array([]))
    assert grid.size == 0
    assert dos.size == 0
    assert sigma == 0.0


def test_dos_integrates_to_number_of_eigenvalues():
    """∫ DoS(E) dE should equal N (up to broadening tails outside the grid)."""
    rng = np.random.default_rng(0)
    e = np.sort(rng.uniform(0.0, 10.0, size=25))
    grid, dos, sigma = compute_dos(e, n_points=4000, pad_sigmas=8.0)
    integral = np.trapezoid(dos, grid)
    assert integral == pytest.approx(len(e), rel=1e-3)


def test_dos_peaks_near_eigenvalues():
    """Each eigenvalue should sit near a local maximum of the DoS."""
    e = np.array([1.0, 3.0, 7.0])
    grid, dos, sigma = compute_dos(e, sigma=0.1, n_points=2000)
    # For each eigenvalue, the nearest grid point should be within sigma of a
    # local maximum.
    for val in e:
        k = int(np.argmin(np.abs(grid - val)))
        # Value at the eigenvalue should be >= values two steps away.
        assert dos[k] >= dos[max(0, k - 3)] - 1e-9
        assert dos[k] >= dos[min(len(dos) - 1, k + 3)] - 1e-9


def test_dos_sigma_auto_positive():
    e = np.linspace(0.0, 5.0, 10)
    _, _, sigma = compute_dos(e)
    assert sigma > 0.0


def test_dos_respects_user_sigma():
    e = np.array([1.0, 2.0])
    _, _, sigma = compute_dos(e, sigma=0.25)
    assert sigma == pytest.approx(0.25)


def test_dos_monotonic_in_sigma_for_single_peak():
    """Larger sigma -> lower peak height for a single delta."""
    e = np.array([0.0])
    _, dos_narrow, _ = compute_dos(e, sigma=0.05, n_points=2000)
    _, dos_wide, _ = compute_dos(e, sigma=0.5, n_points=2000)
    assert dos_narrow.max() > dos_wide.max()
