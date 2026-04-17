"""Solver-level checks: box spectrum at B=0, Landau-level limit at large B."""

import math

import numpy as np
import pytest

from src.model.grid_model import GridModel
from src.physics.hamiltonian import build_hamiltonian
from src.physics.solver import solve


def test_box_spectrum_zero_field():
    """B=0 on an Nx*Ny rectangle: low-lying states must match the continuum
    particle-in-a-box formula to leading order in (1/N).

    Discrete eigenvalues of -Laplacian on an Nx*Ny rectangle with Dirichlet BC
    implemented by the mask-free grid are

        E(nx, ny) / t = 4 - 2 cos(pi nx / (Nx+1)) - 2 cos(pi ny / (Ny+1))

    for nx = 1..Nx, ny = 1..Ny.
    """
    Nx, Ny = 12, 15
    grid = GridModel(Nx, Ny)
    H = build_hamiltonian(grid, gauge="landau_x", alpha=0.0)
    result = solve(H, grid, k=10, t_meV=1.0)

    analytic = []
    for nx in range(1, Nx + 1):
        for ny in range(1, Ny + 1):
            analytic.append(
                4.0
                - 2 * math.cos(math.pi * nx / (Nx + 1))
                - 2 * math.cos(math.pi * ny / (Ny + 1))
            )
    analytic = np.sort(np.asarray(analytic))[:10]

    np.testing.assert_allclose(result.eigenvalues_t, analytic, atol=1e-8)


def test_eigenvectors_zero_on_walls():
    grid = GridModel(6, 6)
    grid.set_wall(2, 2)
    grid.set_wall(2, 3)
    grid.set_wall(3, 3)
    H = build_hamiltonian(grid, gauge="landau_x", alpha=0.1)
    result = solve(H, grid, k=3, t_meV=1.0)

    # On wall sites the grid_states entries must be NaN (marker for "no basis").
    assert np.isnan(result.grid_states[0, 2, 2].real)
    assert np.isnan(result.grid_states[0, 2, 3].real)
    # Elsewhere it should be finite.
    assert np.isfinite(result.grid_states[0, 0, 0].real)


def test_ground_state_lifted_by_field():
    """Turning the field on must raise the ground-state energy by an amount
    comparable to hbar*omega_c / 2 = 2*pi*alpha*t (to within size-quantization
    corrections).
    """
    Nx, Ny = 30, 30
    grid = GridModel(Nx, Ny)

    H0 = build_hamiltonian(grid, gauge="landau_x", alpha=0.0)
    e0 = solve(H0, grid, k=1, t_meV=1.0).eigenvalues_t[0]

    alpha = 0.1
    Hb = build_hamiltonian(grid, gauge="landau_x", alpha=alpha)
    eb = solve(Hb, grid, k=1, t_meV=1.0).eigenvalues_t[0]

    # Ground state must be lifted.
    assert eb > e0 + 1e-6
    # Lift should be at least on the order of a few tenths of hbar*omega_c / 2.
    # (Confinement makes it bigger, not smaller.)
    hw_c_over_2 = 2.0 * math.pi * alpha
    assert (eb - e0) > 0.3 * hw_c_over_2


def test_spectrum_changes_with_alpha():
    """The spectrum must depend non-trivially on alpha."""
    grid = GridModel(8, 10)
    H0 = build_hamiltonian(grid, gauge="landau_x", alpha=0.0)
    H1 = build_hamiltonian(grid, gauge="landau_x", alpha=0.25)

    e0 = solve(H0, grid, k=6, t_meV=1.0).eigenvalues_t
    e1 = solve(H1, grid, k=6, t_meV=1.0).eigenvalues_t

    assert not np.allclose(e0, e1, atol=1e-4)


def test_solve_requires_positive_k():
    grid = GridModel(4, 4)
    H = build_hamiltonian(grid, gauge="landau_x", alpha=0.0)
    with pytest.raises(ValueError):
        solve(H, grid, k=0)


def test_solve_rejects_empty_basis():
    grid = GridModel(3, 3)
    grid.mask[:] = True
    H = build_hamiltonian(grid, gauge="landau_x", alpha=0.0)
    with pytest.raises(ValueError):
        solve(H, grid, k=1)
