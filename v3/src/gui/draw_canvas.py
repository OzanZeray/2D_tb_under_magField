"""Pixel drawing widget.

Left-click / left-drag paints a wall (black). Right-click / right-drag erases.
The widget owns a :class:`GridModel`; its ``mask`` is updated in place on every
paint action. Call :meth:`grid` to get the shared model.

Coordinate convention inside the widget:
    - Horizontal pixel index -> ``ix`` (column)  -> physical x axis
    - Vertical pixel index   -> ``iy`` (row)     -> physical y axis
    - To match the mental image of (x -> right, y -> up) we flip the y-axis
      when drawing, so ``iy = 0`` is at the BOTTOM of the widget.
"""

from __future__ import annotations

import numpy as np
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import (
    QColor,
    QImage,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QResizeEvent,
)
from PyQt5.QtWidgets import QSizePolicy, QWidget

from ..config import DEFAULT_PIXEL_PX, EMPTY_COLOUR, GRID_LINE_COLOUR, WALL_COLOUR
from ..model.grid_model import GridModel

# Below this on-screen cell size we stop drawing the per-cell grid lines —
# they become visual noise and dominate paint cost on big grids.
_GRID_LINE_MIN_PX = 4.0


class DrawCanvas(QWidget):
    """Interactive canvas for painting walls / gates onto a :class:`GridModel`.

    Three tool modes:
        - ``"pencil"`` (default): left-drag paints walls, right-drag erases.
        - ``"fill"``            : left-click flood-fills region with walls,
                                  right-click flood-fills with empty.
        - ``"gate"``            : left-drag paints current gate voltage,
                                  right-drag erases it (back to 0 meV).
    """

    mask_changed = pyqtSignal()

    TOOL_PENCIL = "pencil"
    TOOL_FILL = "fill"
    TOOL_GATE = "gate"

    def __init__(self, grid: GridModel, parent: QWidget | None = None):
        super().__init__(parent)
        self._grid = grid
        self._pixel_px = DEFAULT_PIXEL_PX
        self._painting: bool | None = None   # True = paint wall, False = erase, None = idle
        self._tool: str = self.TOOL_PENCIL
        self._brush_size: int = 1            # side length in cells (odd >= 1)
        self._gate_voltage_meV: float = 10.0 # current pen value for gate tool
        # For overlay colour normalisation: remembered highest |V| ever painted,
        # clamped to a sensible floor so faint gates are still visible.
        self._gate_scale_meV: float = 10.0

        # Cached low-res image of the board (one pixel per cell). Rebuilt only
        # when the underlying mask / gate state changes. Cheap O(Nx*Ny) numpy
        # work instead of a per-cell Python loop in paintEvent.
        self._image_cache: QImage | None = None
        self._image_dirty: bool = True
        # Last cell touched during a drag, to skip redundant repaints.
        self._last_cell: tuple[int, int] | None = None

        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMouseTracking(False)
        # Keep a modest floor so the widget is usable at small window sizes;
        # the actual drawing adapts to whatever space the layout gives it.
        self.setMinimumSize(200, 200)

    # -------------------------------------------------------------- properties
    def grid(self) -> GridModel:
        return self._grid

    def set_grid(self, grid: GridModel) -> None:
        self._grid = grid
        self._image_dirty = True
        self._last_cell = None
        self.update()
        self.mask_changed.emit()

    # --------------------------------------------------------------- rendering
    def _cell_size(self) -> float:
        """Square cell side in widget pixels (preserves aspect ratio)."""
        Nx = max(self._grid.Nx, 1)
        Ny = max(self._grid.Ny, 1)
        return max(1.0, min(self.width() / Nx, self.height() / Ny))

    def _board_origin(self) -> tuple[int, int]:
        """Top-left widget pixel of the board (centred)."""
        s = self._cell_size()
        bw = s * self._grid.Nx
        bh = s * self._grid.Ny
        ox = int((self.width() - bw) / 2)
        oy = int((self.height() - bh) / 2)
        return ox, oy

    def _cell_rect(self, ix: int, iy: int) -> tuple[int, int, int, int]:
        """Return (x, y, w, h) in widget pixels. iy=0 is at the BOTTOM."""
        s = self._cell_size()
        ox, oy = self._board_origin()
        x_px = int(round(ox + ix * s))
        y_px = int(round(oy + (self._grid.Ny - 1 - iy) * s))
        w_px = int(round(ox + (ix + 1) * s)) - x_px
        h_px = int(round(oy + (self._grid.Ny - iy) * s)) - y_px
        return x_px, y_px, w_px, h_px

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802 (Qt naming)
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(EMPTY_COLOUR))

        # Build / refresh the cached cell image (one source pixel per cell).
        self._ensure_image_cache()
        img = self._image_cache
        if img is None or img.isNull():
            painter.end()
            return

        Nx, Ny = self._grid.Nx, self._grid.Ny
        s = self._cell_size()
        ox, oy = self._board_origin()
        board_w = int(round(s * Nx))
        board_h = int(round(s * Ny))

        # Crisp scaling — we want hard pixel edges, not bilinear smoothing.
        painter.setRenderHint(QPainter.SmoothPixmapTransform, False)
        painter.drawImage(ox, oy, img.scaled(board_w, board_h))

        # Grid lines: skip when cells are too small to make them useful.
        if s >= _GRID_LINE_MIN_PX:
            pen = QPen(QColor(GRID_LINE_COLOUR))
            pen.setWidth(1)
            painter.setPen(pen)
            for ix in range(Nx + 1):
                x_px = int(round(ox + ix * s))
                painter.drawLine(x_px, oy, x_px, oy + board_h)
            for iy in range(Ny + 1):
                y_px = int(round(oy + iy * s))
                painter.drawLine(ox, y_px, ox + board_w, y_px)
        painter.end()

    # ------------------------------------------------------------ image cache
    def _ensure_image_cache(self) -> None:
        """Rebuild the cached cell-grid image if dirty or shape changed."""
        Nx, Ny = self._grid.Nx, self._grid.Ny
        if (
            not self._image_dirty
            and self._image_cache is not None
            and self._image_cache.width() == Nx
            and self._image_cache.height() == Ny
        ):
            return

        self._image_cache = self._build_cell_image()
        self._image_dirty = False

    def _build_cell_image(self) -> QImage:
        """Compose mask + gate overlay into an (Ny, Nx, 4) RGBA buffer and
        return a QImage that owns its own copy of the bytes."""
        Nx, Ny = self._grid.Nx, self._grid.Ny
        mask = self._grid.mask          # (Nx, Ny) bool
        gate = self._grid.gate_V        # (Nx, Ny) float64

        # We want image row 0 at the TOP of the widget but iy=0 at the BOTTOM
        # of physics-space, so flip rows after transposing.
        mask_img = np.flipud(mask.T)    # (Ny, Nx)
        gate_img = np.flipud(gate.T)    # (Ny, Nx)

        # Background = white, opaque.
        rgba = np.empty((Ny, Nx, 4), dtype=np.uint8)
        rgba[..., 0] = 255
        rgba[..., 1] = 255
        rgba[..., 2] = 255
        rgba[..., 3] = 255

        # Gate overlay (vectorised). Skip the whole compute if no gate is set.
        if gate_img.any():
            scale = max(self._gate_scale_meV, 1e-12)
            mag = np.minimum(np.abs(gate_img) / scale, 1.0)
            # alpha = 40..200 where gate != 0, else 0.
            alpha = np.where(gate_img != 0.0, 40.0 + 160.0 * mag, 0.0) / 255.0
            inv = 1.0 - alpha
            pos = gate_img > 0
            # Red-ish (220, 40, 40) for barrier (V>0), blue-ish (40, 80, 220) for well.
            fg_r = np.where(pos, 220.0, 40.0)
            fg_g = np.where(pos, 40.0, 80.0)
            fg_b = np.where(pos, 40.0, 220.0)
            # Composite onto white background: bg*(1-a) + fg*a.
            rgba[..., 0] = np.clip(255.0 * inv + fg_r * alpha, 0, 255).astype(np.uint8)
            rgba[..., 1] = np.clip(255.0 * inv + fg_g * alpha, 0, 255).astype(np.uint8)
            rgba[..., 2] = np.clip(255.0 * inv + fg_b * alpha, 0, 255).astype(np.uint8)

        # Walls: opaque black, win over gate.
        if mask_img.any():
            rgba[mask_img] = (0, 0, 0, 255)

        # Make contiguous and hand a *copy* to QImage so we don't have to keep
        # the numpy buffer alive ourselves.
        rgba = np.ascontiguousarray(rgba)
        img = QImage(rgba.data, Nx, Ny, 4 * Nx, QImage.Format_RGBA8888)
        return img.copy()

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802
        super().resizeEvent(event)

    # --------------------------------------------------------------- interaction
    def _widget_to_cell(self, x: int, y: int) -> tuple[int, int] | None:
        s = self._cell_size()
        if s <= 0:
            return None
        ox, oy = self._board_origin()
        xb = x - ox
        yb = y - oy
        if xb < 0 or yb < 0:
            return None
        ix = int(xb // s)
        iy_top = int(yb // s)
        iy = self._grid.Ny - 1 - iy_top
        if 0 <= ix < self._grid.Nx and 0 <= iy < self._grid.Ny:
            return ix, iy
        return None

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.LeftButton:
            target = True
        elif event.button() == Qt.RightButton:
            target = False
        else:
            return

        if self._tool == self.TOOL_FILL:
            cell = self._widget_to_cell(event.x(), event.y())
            if cell is not None:
                if self._grid.flood_fill(cell[0], cell[1], target) > 0:
                    self._image_dirty = True
                    self.mask_changed.emit()
                    self.update()
            return

        # Pencil or gate tool: start a drag
        self._painting = target
        self._last_cell = None
        self._apply_at(event.x(), event.y())

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._tool in (self.TOOL_PENCIL, self.TOOL_GATE) and self._painting is not None:
            self._apply_at(event.x(), event.y())

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self._painting = None
        self._last_cell = None

    def _apply_at(self, x: int, y: int) -> None:
        cell = self._widget_to_cell(x, y)
        if cell is None:
            return
        # Skip work when a fast mouse hasn't crossed a cell boundary — Qt
        # delivers many move events per pixel and a full repaint per event
        # is what makes large grids feel laggy.
        if cell == self._last_cell:
            return
        self._last_cell = cell
        ix, iy = cell
        if self._tool == self.TOOL_GATE:
            voltage = self._gate_voltage_meV if self._painting else 0.0
            if self._paint_gate_brush(ix, iy, voltage):
                self._bump_gate_scale(voltage)
                self._image_dirty = True
                self.mask_changed.emit()
                self.update()
            return
        # Pencil tool
        target = bool(self._painting)
        if self._paint_brush(ix, iy, target):
            self._image_dirty = True
            self.mask_changed.emit()
            self.update()

    def _paint_gate_brush(self, ix: int, iy: int, voltage_meV: float) -> bool:
        """Paint a brush-sized square of gate voltage at (ix, iy). Returns True
        if any cell's value changed."""
        changed = self._grid.paint_gate_brush(
            ix, iy, float(voltage_meV), size=self._brush_size
        )
        return changed > 0

    def _bump_gate_scale(self, voltage_meV: float) -> None:
        """Keep the overlay colour-scale at least as big as the biggest value
        the user has painted, so the faintest gates never saturate."""
        new_scale = max(self._gate_scale_meV, abs(float(voltage_meV)))
        if new_scale != self._gate_scale_meV:
            self._gate_scale_meV = new_scale
            self._image_dirty = True

    def _paint_brush(self, ix: int, iy: int, target: bool) -> bool:
        """Paint an (brush_size x brush_size) square centred on (ix, iy).

        Out-of-bounds cells are ignored. Returns True if any cell changed.
        """
        r = (self._brush_size - 1) // 2
        changed = False
        mask = self._grid.mask
        Nx, Ny = self._grid.Nx, self._grid.Ny
        for dix in range(-r, r + 1):
            cx = ix + dix
            if cx < 0 or cx >= Nx:
                continue
            for diy in range(-r, r + 1):
                cy = iy + diy
                if cy < 0 or cy >= Ny:
                    continue
                if mask[cx, cy] != target:
                    mask[cx, cy] = target
                    changed = True
        return changed

    # --------------------------------------------------------------- utilities
    def clear_mask(self) -> None:
        self._grid.clear()
        self._image_dirty = True
        self.mask_changed.emit()
        self.update()

    def invert_mask(self) -> None:
        self._grid.invert()
        self._image_dirty = True
        self.mask_changed.emit()
        self.update()

    def fill_exterior(self) -> None:
        """One-shot: blacken every empty region connected to the grid boundary."""
        if self._grid.fill_exterior(target=True) > 0:
            self._image_dirty = True
            self.mask_changed.emit()
            self.update()

    def clear_gate(self) -> None:
        """Zero out every pixel's gate voltage."""
        self._grid.clear_gate()
        self._image_dirty = True
        self.mask_changed.emit()
        self.update()

    def set_tool(self, tool: str) -> None:
        if tool not in (self.TOOL_PENCIL, self.TOOL_FILL, self.TOOL_GATE):
            raise ValueError(f"unknown tool {tool!r}")
        self._tool = tool
        self._painting = None
        if tool == self.TOOL_FILL:
            self.setCursor(Qt.PointingHandCursor)
        elif tool == self.TOOL_GATE:
            self.setCursor(Qt.CrossCursor)
        else:
            self.setCursor(Qt.ArrowCursor)

    def tool(self) -> str:
        return self._tool

    def set_brush_size(self, size: int) -> None:
        """Set brush side length in cells. Clamps to odd values >= 1."""
        size = max(1, int(size))
        if size % 2 == 0:
            size += 1
        self._brush_size = size

    def brush_size(self) -> int:
        return self._brush_size

    def set_gate_voltage(self, voltage_meV: float) -> None:
        """Set the voltage that the gate tool will paint (meV)."""
        self._gate_voltage_meV = float(voltage_meV)
        self._bump_gate_scale(voltage_meV)

    def gate_voltage(self) -> float:
        return self._gate_voltage_meV
