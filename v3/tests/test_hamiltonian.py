"""Hamiltonian-level checks: Hermiticity, gauge invariance of spectrum."""

import numpy as np
import pytest

from src.model.grid_model import GridModel
from src.physics.hamiltonian import build_hamiltonian


GAUGES = ["landau_x", "landau_y", "symmetric"]


def test_hamiltonian_hermitian():
    grid = GridModel(8, 10)
    H = build_hamiltonian(grid, gauge="landau_x", alpha=0.15)
    diff = (H - H.conj().T).toarray()
    assert np.max(np.abs(diff)) < 1e-12


@pytest.mark.parametrize("alpha", [0.0, 0.1, 0.3])
def test_spectrum_gauge_invariant(alpha):
    """Different gauges must give the same spectrum for the same mask."""
    grid = GridModel(6, 8)
    # Carve out a non-trivial region
    grid.set_wall(0, 0)
    grid.set_wall(5, 7)
    grid.set_wall(3, 4)

    eigs = []
    for gauge in GAUGES:
        H = build_hamiltonian(grid, gauge=gauge, alpha=alpha).toarray()
        w = np.linalg.eigvalsh(H)
        eigs.append(np.sort(w.real))

    for w in eigs[1:]:
        np.testing.assert_allclose(w, eigs[0], atol=1e-8)


def test_wall_sites_excluded_from_basis():
    grid = GridModel(4, 4)
    grid.set_wall(1, 1)
    grid.set_wall(2, 2)
    H = build_hamiltonian(grid, gauge="landau_x", alpha=0.2)
    assert H.shape == (grid.allowed_count(), grid.allowed_count())
    assert H.shape == (14, 14)


def test_zero_field_float_build_matches_complex():
    grid = GridModel(5, 6)
    Hc = build_hamiltonian(grid, gauge="landau_x", alpha=0.0, dtype="complex128")
    Hf = build_hamiltonian(grid, gauge="landau_x", alpha=0.0, dtype="float64")
    diff = (Hc - Hf.astype(np.complex128)).toarray()
    assert np.max(np.abs(diff)) < 1e-12


def test_empty_grid_returns_zero_matrix():
    grid = GridModel(3, 3)
    grid.mask[:] = True  # everything walled
    H = build_hamiltonian(grid, gauge="landau_x", alpha=0.1)
    assert H.shape == (0, 0)
