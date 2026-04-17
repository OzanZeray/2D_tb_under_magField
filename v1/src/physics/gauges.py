"""Peierls phases for the three supported gauges.

For a uniform field ``B = B z_hat`` in a square lattice with spacing ``a`` and
flux per plaquette ``alpha = e B a^2 / h``, the Peierls phase on a bond
``i -> j`` is

    theta_ij = (e / hbar) * integral_{r_i}^{r_j} A . dl .

The helpers below return the phase for a nearest-neighbour hop that STARTS at
site ``(ix, iy)`` and goes in the +x or +y direction. The reverse hop is the
negative (Hermitian conjugate applied at matrix-assembly time).

All three gauges give the same plaquette flux ``2 * pi * alpha`` — verified in
``tests/test_gauges.py``.
"""

from __future__ import annotations

import math
from typing import Callable

# A phase function takes (ix, iy, alpha) -> theta in radians.
PhaseFn = Callable[[int, int, float], float]


# ---------------------------- landau_x : A = (0, B*x, 0) ----------------------
def landau_x_phase_x(ix: int, iy: int, alpha: float) -> float:
    # A_x = 0 everywhere
    return 0.0


def landau_x_phase_y(ix: int, iy: int, alpha: float) -> float:
    # integral of A_y dy from (ix, iy) to (ix, iy+1), with A_y = B*x = B*ix*a.
    # phase = (eB/hbar) * ix * a^2 = 2*pi*alpha*ix
    return 2.0 * math.pi * alpha * ix


# ---------------------------- landau_y : A = (-B*y, 0, 0) ---------------------
def landau_y_phase_x(ix: int, iy: int, alpha: float) -> float:
    # integral of A_x dx from (ix, iy) to (ix+1, iy), with A_x = -B*y = -B*iy*a.
    # phase = -2*pi*alpha*iy
    return -2.0 * math.pi * alpha * iy


def landau_y_phase_y(ix: int, iy: int, alpha: float) -> float:
    return 0.0


# --------------------- symmetric : A = (-B*y/2, B*x/2, 0) --------------------
def symmetric_phase_x(ix: int, iy: int, alpha: float) -> float:
    # A_x = -B*y/2 = -B*iy*a/2  -> phase = -pi*alpha*iy
    return -math.pi * alpha * iy


def symmetric_phase_y(ix: int, iy: int, alpha: float) -> float:
    # A_y = B*x/2 = B*ix*a/2  -> phase = +pi*alpha*ix
    return math.pi * alpha * ix


# ------------------------------------------------------------------------ lookup
_GAUGE_TABLE: dict[str, tuple[PhaseFn, PhaseFn]] = {
    "landau_x": (landau_x_phase_x, landau_x_phase_y),
    "landau_y": (landau_y_phase_x, landau_y_phase_y),
    "symmetric": (symmetric_phase_x, symmetric_phase_y),
}


def get_phase_functions(gauge: str) -> tuple[PhaseFn, PhaseFn]:
    """Return (phase_x_hop, phase_y_hop) for the named gauge."""
    try:
        return _GAUGE_TABLE[gauge]
    except KeyError as exc:
        raise ValueError(
            f"unknown gauge {gauge!r}; expected one of {sorted(_GAUGE_TABLE)}"
        ) from exc


def plaquette_phase(gauge: str, ix: int, iy: int, alpha: float) -> float:
    """Sum of Peierls phases going counter-clockwise around the plaquette whose
    lower-left corner is (ix, iy). Should equal 2*pi*alpha modulo 2*pi for any
    valid gauge.
    """
    px, py = get_phase_functions(gauge)
    # (ix,iy) -> (ix+1,iy) -> (ix+1,iy+1) -> (ix,iy+1) -> (ix,iy)
    return (
        px(ix, iy, alpha)
        + py(ix + 1, iy, alpha)
        - px(ix, iy + 1, alpha)
        - py(ix, iy, alpha)
    )
