"""Tests for the gate-potential feature added in v2.

Covers GridModel CRUD, uniform-gate spectrum shift, wall-trumps-gate,
Hermiticity with gate, and bit-equivalence between ``on_site_t=None`` and an
all-zero ``on_site_t`` array.
"""

import numpy as np
import pytest

from src.model.grid_model import GridModel
from src.physics.hamiltonian import build_hamiltonian


# -------------------------------------------------------------- GridModel CRUD
def test_default_gate_is_zero():
    g = GridModel(5, 4)
    assert g.gate_V.shape == (5, 4)
    assert g.gate_V.dtype == np.float64
    assert not g.gate_V.any()


def test_set_gate_single_pixel():
    g = GridModel(4, 4)
    g.set_gate(1, 2, 7.5)
    assert g.gate_V[1, 2] == pytest.approx(7.5)
    assert g.gate_V.sum() == pytest.approx(7.5)


def test_clear_gate():
    g = GridModel(4, 4)
    g.gate_V[:] = 3.0
    g.clear_gate()
    assert not g.gate_V.any()


def test_paint_gate_brush_3x3():
    g = GridModel(7, 7)
    changed = g.paint_gate_brush(3, 3, voltage_meV=2.5, size=3)
    # 3x3 around (3,3) covers (2..4, 2..4) -> 9 pixels.
    assert changed == 9
    assert g.gate_V[2:5, 2:5] == pytest.approx(np.full((3, 3), 2.5))
    # Outside the brush footprint stays zero.
    outside = g.gate_V.copy()
    outside[2:5, 2:5] = 0
    assert not outside.any()


def test_paint_gate_brush_clamps_to_grid():
    g = GridModel(4, 4)
    changed = g.paint_gate_brush(0, 0, voltage_meV=1.0, size=3)
    # 3x3 centred at (0,0) only covers (0..1, 0..1) -> 4 pixels.
    assert changed == 4
    assert g.gate_V[0:2, 0:2] == pytest.approx(np.full((2, 2), 1.0))


def test_paint_gate_brush_even_size_rounded_up():
    g = GridModel(5, 5)
    # size=4 -> rounded to 5 -> radius 2 -> 5x5 fills everything.
    g.paint_gate_brush(2, 2, voltage_meV=0.5, size=4)
    assert g.gate_V == pytest.approx(np.full((5, 5), 0.5))


def test_effective_on_site_meV_matches_allowed_sites():
    g = GridModel(3, 3)
    g.set_wall(1, 1)
    g.gate_V[:] = np.arange(9, dtype=np.float64).reshape(3, 3)
    # allowed sites (row-major over ix then iy as used by site_index_map):
    # allowed mask = ~wall -> (1,1) is excluded
    allowed = ~g.mask
    expected = g.gate_V[allowed]
    eff = g.effective_on_site_meV()
    np.testing.assert_array_equal(eff, expected)
    assert eff.size == g.allowed_count()


# ---------------------------------------------- build_hamiltonian interactions
def test_on_site_none_equivalent_to_zero_array():
    g = GridModel(6, 5)
    g.set_wall(0, 0)
    H_none = build_hamiltonian(g, gauge="landau_x", alpha=0.1)
    N = H_none.shape[0]
    H_zero = build_hamiltonian(
        g, gauge="landau_x", alpha=0.1, on_site_t=np.zeros(N)
    )
    diff = (H_none - H_zero).toarray()
    assert np.max(np.abs(diff)) < 1e-14


def test_uniform_gate_shifts_spectrum_exactly():
    """H' = H + V0 * I  =>  every eigenvalue shifts by V0 (all in units of t)."""
    g = GridModel(5, 5)
    H = build_hamiltonian(g, gauge="landau_x", alpha=0.05)
    w = np.sort(np.linalg.eigvalsh(H.toarray()))

    V0_in_t = 0.7  # arbitrary shift in units of t
    N = H.shape[0]
    H_shifted = build_hamiltonian(
        g, gauge="landau_x", alpha=0.05, on_site_t=np.full(N, V0_in_t)
    )
    w_shifted = np.sort(np.linalg.eigvalsh(H_shifted.toarray()))
    np.testing.assert_allclose(w_shifted, w + V0_in_t, atol=1e-10)


def test_gate_preserves_hermiticity():
    g = GridModel(8, 6)
    rng = np.random.default_rng(0)
    extra = rng.uniform(-2.0, 2.0, size=g.allowed_count())
    H = build_hamiltonian(
        g, gauge="symmetric", alpha=0.2, on_site_t=extra
    )
    diff = (H - H.conj().T).toarray()
    assert np.max(np.abs(diff)) < 1e-12


def test_wall_trumps_gate_in_worker_pipeline():
    """effective_on_site_meV must not include walled pixels, even if they
    carry a non-zero gate_V value."""
    g = GridModel(3, 3)
    g.set_wall(1, 1)
    g.gate_V[1, 1] = 999.0      # stale gate on a walled pixel
    g.gate_V[0, 0] = 5.0
    eff = g.effective_on_site_meV()
    assert eff.size == 8        # 9 - 1 walled
    # The 999.0 value must not appear.
    assert 999.0 not in eff
    assert 5.0 in eff


def test_on_site_wrong_length_raises():
    g = GridModel(4, 4)
    with pytest.raises(ValueError):
        build_hamiltonian(
            g, gauge="landau_x", alpha=0.0,
            on_site_t=np.zeros(g.allowed_count() - 1),
        )


def test_build_with_gate_is_gauge_invariant():
    """Adding the same on-site potential in different gauges gives the same
    spectrum (the extra diagonal commutes with any gauge transformation)."""
    g = GridModel(6, 7)
    rng = np.random.default_rng(1)
    extra = rng.uniform(-1.0, 1.0, size=g.allowed_count())
    spectra = []
    for gauge in ("landau_x", "landau_y", "symmetric"):
        H = build_hamiltonian(g, gauge=gauge, alpha=0.1, on_site_t=extra)
        spectra.append(np.sort(np.linalg.eigvalsh(H.toarray())))
    for s in spectra[1:]:
        np.testing.assert_allclose(s, spectra[0], atol=1e-9)
