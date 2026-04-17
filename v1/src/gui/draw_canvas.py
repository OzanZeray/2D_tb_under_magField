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

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import (
    QColor,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QResizeEvent,
)
from PyQt5.QtWidgets import QSizePolicy, QWidget

from ..config import DEFAULT_PIXEL_PX, EMPTY_COLOUR, GRID_LINE_COLOUR, WALL_COLOUR
from ..model.grid_model import GridModel


class DrawCanvas(QWidget):
    """Interactive canvas for painting walls onto a :class:`GridModel`.

    Two tool modes:
        - ``"pencil"`` (default): left-drag paints walls, right-drag erases.
        - ``"fill"``            : left-click flood-fills region with walls,
                                  right-click flood-fills with empty.
    """

    mask_changed = pyqtSignal()

    TOOL_PENCIL = "pencil"
    TOOL_FILL = "fill"

    def __init__(self, grid: GridModel, parent: QWidget | None = None):
        super().__init__(parent)
        self._grid = grid
        self._pixel_px = DEFAULT_PIXEL_PX
        self._painting: bool | None = None   # True = paint wall, False = erase, None = idle
        self._tool: str = self.TOOL_PENCIL
        self._brush_size: int = 1            # side length in cells (odd >= 1)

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

        wall_colour = QColor(WALL_COLOUR)
        for ix in range(self._grid.Nx):
            for iy in range(self._grid.Ny):
                if self._grid.mask[ix, iy]:
                    x, y, w, h = self._cell_rect(ix, iy)
                    painter.fillRect(x, y, w, h, wall_colour)

        # Grid lines (bounded to the board rect so centred board looks clean)
        pen = QPen(QColor(GRID_LINE_COLOUR))
        pen.setWidth(1)
        painter.setPen(pen)
        s = self._cell_size()
        ox, oy = self._board_origin()
        board_w = int(round(s * self._grid.Nx))
        board_h = int(round(s * self._grid.Ny))
        for ix in range(self._grid.Nx + 1):
            x_px = int(round(ox + ix * s))
            painter.drawLine(x_px, oy, x_px, oy + board_h)
        for iy in range(self._grid.Ny + 1):
            y_px = int(round(oy + iy * s))
            painter.drawLine(ox, y_px, ox + board_w, y_px)
        painter.end()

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
                    self.mask_changed.emit()
                    self.update()
            return

        # Pencil tool: start a drag
        self._painting = target
        self._apply_at(event.x(), event.y())

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._tool == self.TOOL_PENCIL and self._painting is not None:
            self._apply_at(event.x(), event.y())

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self._painting = None

    def _apply_at(self, x: int, y: int) -> None:
        cell = self._widget_to_cell(x, y)
        if cell is None:
            return
        ix, iy = cell
        target = bool(self._painting)
        if self._paint_brush(ix, iy, target):
            self.mask_changed.emit()
            self.update()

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
        self.mask_changed.emit()
        self.update()

    def invert_mask(self) -> None:
        self._grid.invert()
        self.mask_changed.emit()
        self.update()

    def fill_exterior(self) -> None:
        """One-shot: blacken every empty region connected to the grid boundary."""
        if self._grid.fill_exterior(target=True) > 0:
            self.mask_changed.emit()
            self.update()

    def set_tool(self, tool: str) -> None:
        if tool not in (self.TOOL_PENCIL, self.TOOL_FILL):
            raise ValueError(f"unknown tool {tool!r}")
        self._tool = tool
        self._painting = None
        self.setCursor(Qt.PointingHandCursor if tool == self.TOOL_FILL else Qt.ArrowCursor)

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
