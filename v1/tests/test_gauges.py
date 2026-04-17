"""Gauge-level sanity checks."""

import math

import pytest

from src.physics.gauges import get_phase_functions, plaquette_phase


GAUGES = ["landau_x", "landau_y", "symmetric"]


def _wrap(x: float) -> float:
    """Map any angle to (-pi, pi]."""
    y = (x + math.pi) % (2 * math.pi) - math.pi
    if y <= -math.pi:
        y += 2 * math.pi
    return y


@pytest.mark.parametrize("gauge", GAUGES)
@pytest.mark.parametrize("alpha", [0.0, 0.1, 0.25, 0.5, 0.73])
@pytest.mark.parametrize("ix, iy", [(0, 0), (3, 5), (7, 2), (1, 9)])
def test_plaquette_flux_independent_of_gauge(gauge, alpha, ix, iy):
    """Every gauge must give the same plaquette flux 2*pi*alpha (mod 2*pi)."""
    phi = plaquette_phase(gauge, ix, iy, alpha)
    assert _wrap(phi) == pytest.approx(_wrap(2 * math.pi * alpha), abs=1e-12)


@pytest.mark.parametrize("gauge", GAUGES)
def test_phase_zero_at_zero_field(gauge):
    px, py = get_phase_functions(gauge)
    for ix in range(5):
        for iy in range(5):
            assert px(ix, iy, 0.0) == 0.0
            assert py(ix, iy, 0.0) == 0.0


def test_unknown_gauge_raises():
    with pytest.raises(ValueError):
        get_phase_functions("coulomb")
