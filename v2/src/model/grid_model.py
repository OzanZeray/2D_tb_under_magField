"""Grid + wall-mask + gate-potential model.

Coordinate convention:
    - ``ix`` is the column index, range [0, Nx)  -> physical x = ix * a
    - ``iy`` is the row    index, range [0, Ny)  -> physical y = iy * a
    - ``mask[ix, iy] == True`` marks a wall (forbidden site, V = infinity).
    - Allowed sites (``mask == False``) form the Hilbert-space basis.
    - ``gate_V[ix, iy]`` is a finite on-site energy in meV, applied only to
      allowed sites. Wall always wins over gate.

The class is deliberately UI-agnostic: it just holds the lattice data and
produces the site/index maps the Hamiltonian builder needs.
"""

from __future__ import annotations

import numpy as np


class GridModel:
    """Rectangular Nx-by-Ny pixel grid with a boolean wall mask."""

    def __init__(self, Nx: int, Ny: int, a_nm: float = 1.0):
        if Nx <= 0 or Ny <= 0:
            raise ValueError("Nx and Ny must be positive integers")
        if a_nm <= 0:
            raise ValueError("a_nm must be positive")
        self.Nx = int(Nx)
        self.Ny = int(Ny)
        self.a_nm = float(a_nm)
        self.mask = np.zeros((self.Nx, self.Ny), dtype=bool)
        # Per-pixel on-site potential in meV. Default 0 everywhere. Only has
        # an effect where mask == False (walls remove the site from the basis
        # entirely).
        self.gate_V = np.zeros((self.Nx, self.Ny), dtype=np.float64)

    # ------------------------------------------------------------------ mask I/O
    def set_wall(self, ix: int, iy: int, value: bool = True) -> None:
        if 0 <= ix < self.Nx and 0 <= iy < self.Ny:
            self.mask[ix, iy] = bool(value)

    def clear(self) -> None:
        self.mask[:] = False

    def invert(self) -> None:
        self.mask[:] = ~self.mask

    def flood_fill(self, ix: int, iy: int, target: bool) -> int:
        """4-connected flood fill starting at (ix, iy).

        All pixels connected to (ix, iy) that share its current value are set
        to ``target``. No-op if the seed already has ``target``. Returns the
        number of pixels changed.
        """
        if not (0 <= ix < self.Nx and 0 <= iy < self.Ny):
            return 0
        seed = bool(self.mask[ix, iy])
        target = bool(target)
        if seed == target:
            return 0

        stack = [(ix, iy)]
        changed = 0
        m = self.mask  # local alias for speed
        while stack:
            cx, cy = stack.pop()
            if cx < 0 or cx >= self.Nx or cy < 0 or cy >= self.Ny:
                continue
            if m[cx, cy] != seed:
                continue
            m[cx, cy] = target
            changed += 1
            stack.append((cx + 1, cy))
            stack.append((cx - 1, cy))
            stack.append((cx, cy + 1))
            stack.append((cx, cy - 1))
        return changed

    def fill_exterior(self, target: bool = True) -> int:
        """Fill every empty cell connected to the grid boundary with ``target``.

        Useful for "fill outside a closed well" — draw a closed wall loop, then
        call this to blacken the region outside the loop.

        Returns the number of pixels changed.
        """
        target = bool(target)
        # BFS from all boundary cells that are currently empty.
        visited = np.zeros_like(self.mask, dtype=bool)
        stack: list[tuple[int, int]] = []
        for ix in range(self.Nx):
            for iy in (0, self.Ny - 1):
                if not self.mask[ix, iy]:
                    stack.append((ix, iy))
        for iy in range(self.Ny):
            for ix in (0, self.Nx - 1):
                if not self.mask[ix, iy]:
                    stack.append((ix, iy))

        changed = 0
        while stack:
            cx, cy = stack.pop()
            if cx < 0 or cx >= self.Nx or cy < 0 or cy >= self.Ny:
                continue
            if visited[cx, cy] or self.mask[cx, cy]:
                continue
            visited[cx, cy] = True
            if self.mask[cx, cy] != target:
                self.mask[cx, cy] = target
                changed += 1
            stack.append((cx + 1, cy))
            stack.append((cx - 1, cy))
            stack.append((cx, cy + 1))
            stack.append((cx, cy - 1))
        return changed

    def load_mask(self, mask: np.ndarray) -> None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (self.Nx, self.Ny):
            raise ValueError(
                f"mask shape {mask.shape} does not match grid ({self.Nx}, {self.Ny})"
            )
        self.mask = mask.copy()

    # ------------------------------------------------------------------ gate I/O
    def set_gate(self, ix: int, iy: int, voltage_meV: float) -> None:
        """Set gate potential (meV) at a single pixel. No-op if out of bounds."""
        if 0 <= ix < self.Nx and 0 <= iy < self.Ny:
            self.gate_V[ix, iy] = float(voltage_meV)

    def clear_gate(self) -> None:
        self.gate_V[:] = 0.0

    def paint_gate_brush(
        self, ix: int, iy: int, voltage_meV: float, size: int = 1
    ) -> int:
        """Paint a brush of gate voltage centred on (ix, iy).

        ``size`` is the side length of the square brush in pixels (must be
        odd and >= 1). Pixels outside the grid are skipped. Walled pixels
        receive the value in their ``gate_V`` slot too (harmless — the
        Hamiltonian builder ignores gate on walls), which keeps the state
        round-trip clean if the user later erases walls.

        Returns the number of pixels whose ``gate_V`` changed.
        """
        size = max(1, int(size))
        if size % 2 == 0:
            size += 1
        r = (size - 1) // 2
        target = float(voltage_meV)
        changed = 0
        for dix in range(-r, r + 1):
            cx = ix + dix
            if cx < 0 or cx >= self.Nx:
                continue
            for diy in range(-r, r + 1):
                cy = iy + diy
                if cy < 0 or cy >= self.Ny:
                    continue
                if self.gate_V[cx, cy] != target:
                    self.gate_V[cx, cy] = target
                    changed += 1
        return changed

    def load_gate(self, gate: np.ndarray) -> None:
        gate = np.asarray(gate, dtype=np.float64)
        if gate.shape != (self.Nx, self.Ny):
            raise ValueError(
                f"gate shape {gate.shape} does not match grid ({self.Nx}, {self.Ny})"
            )
        self.gate_V = gate.copy()

    def effective_on_site_meV(self) -> np.ndarray:
        """Return the per-allowed-site gate potential as a 1D array (meV),
        ordered to match ``site_index_map``. Suitable for passing to the
        Hamiltonian builder after division by ``t`` (meV)."""
        allowed = ~self.mask
        return self.gate_V[allowed].astype(np.float64)

    # ----------------------------------------------------------------- indexing
    def allowed_count(self) -> int:
        return int(np.count_nonzero(~self.mask))

    def site_index_map(self) -> np.ndarray:
        """Return an (Nx, Ny) int array: allowed sites get 0..N-1, walls get -1.

        Row-major: ix varies slowest, iy varies fastest. The order is purely
        internal — callers should only rely on it being consistent within a
        single build.
        """
        idx = np.full((self.Nx, self.Ny), -1, dtype=np.int64)
        allowed = ~self.mask
        idx[allowed] = np.arange(int(allowed.sum()), dtype=np.int64)
        return idx

    def index_to_site(self) -> np.ndarray:
        """Return an (N, 2) int array mapping basis index -> (ix, iy)."""
        ix, iy = np.where(~self.mask)
        return np.column_stack([ix, iy]).astype(np.int64)

    # --------------------------------------------------------------- convenience
    @property
    def shape(self) -> tuple[int, int]:
        return (self.Nx, self.Ny)

    def __repr__(self) -> str:  # pragma: no cover - debug aid
        return (
            f"GridModel(Nx={self.Nx}, Ny={self.Ny}, a_nm={self.a_nm}, "
            f"walls={int(self.mask.sum())}/{self.Nx * self.Ny})"
        )
