"""GridModel tests."""

import numpy as np
import pytest

from src.model.grid_model import GridModel


def test_construction_validates_shape():
    with pytest.raises(ValueError):
        GridModel(0, 5)
    with pytest.raises(ValueError):
        GridModel(5, -1)
    with pytest.raises(ValueError):
        GridModel(5, 5, a_nm=0.0)


def test_mask_round_trip():
    g = GridModel(4, 3)
    g.set_wall(0, 0)
    g.set_wall(3, 2)
    assert g.allowed_count() == 10
    g.clear()
    assert g.allowed_count() == 12
    g.invert()
    assert g.allowed_count() == 0


def test_load_mask_shape_check():
    g = GridModel(4, 3)
    with pytest.raises(ValueError):
        g.load_mask(np.zeros((3, 4), dtype=bool))


def test_site_index_map_consistency():
    g = GridModel(3, 3)
    g.set_wall(1, 1)
    idx = g.site_index_map()
    assert idx[1, 1] == -1
    allowed = idx[idx >= 0]
    # indices must be 0..N-1 exactly once
    assert sorted(allowed.tolist()) == list(range(g.allowed_count()))


def test_index_to_site_inverts_site_index_map():
    g = GridModel(5, 4)
    g.set_wall(0, 0)
    g.set_wall(4, 3)
    idx = g.site_index_map()
    pairs = g.index_to_site()
    for n, (ix, iy) in enumerate(pairs):
        assert idx[ix, iy] == n


# ------------------------------------------------------------ flood-fill tests
def test_flood_fill_single_pixel_on_empty_grid():
    g = GridModel(5, 5)
    changed = g.flood_fill(2, 2, target=True)
    # Whole grid is one connected empty region -> all 25 pixels flip.
    assert changed == 25
    assert g.mask.all()


def test_flood_fill_noop_when_seed_matches_target():
    g = GridModel(5, 5)
    g.set_wall(2, 2)
    changed = g.flood_fill(2, 2, target=True)
    assert changed == 0


def test_flood_fill_respects_wall_boundary():
    """A closed square of walls separates interior from exterior; filling the
    exterior must not leak into the interior.
    """
    g = GridModel(7, 7)
    # Perimeter of a 5x5 square (indices 1..5) forming a closed wall loop.
    for i in range(1, 6):
        g.set_wall(i, 1)
        g.set_wall(i, 5)
        g.set_wall(1, i)
        g.set_wall(5, i)
    # Fill the exterior starting from (0, 0).
    changed = g.flood_fill(0, 0, target=True)
    # Before: exterior empties = 49 - (9 interior empties + 16 wall perimeter) = 24.
    assert changed == 24
    # Interior (2..4, 2..4) must remain empty.
    assert not g.mask[2:5, 2:5].any()


def test_fill_exterior_blackens_outside_only():
    g = GridModel(7, 7)
    # Same closed square well as above
    for i in range(1, 6):
        g.set_wall(i, 1)
        g.set_wall(i, 5)
        g.set_wall(1, i)
        g.set_wall(5, i)
    changed = g.fill_exterior(target=True)
    assert changed == 24
    # Interior empty, perimeter wall, exterior wall.
    assert not g.mask[2:5, 2:5].any()
    assert g.mask[0, 0] and g.mask[6, 6]
    assert g.mask[1, 1] and g.mask[5, 5]


def test_fill_exterior_noop_when_already_walled():
    g = GridModel(4, 4)
    g.mask[:] = True
    changed = g.fill_exterior(target=True)
    assert changed == 0


def test_flood_fill_out_of_bounds_seed_returns_zero():
    g = GridModel(3, 3)
    assert g.flood_fill(-1, 0, target=True) == 0
    assert g.flood_fill(0, 99, target=True) == 0
    assert not g.mask.any()
