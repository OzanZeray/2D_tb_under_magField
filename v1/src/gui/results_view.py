"""Eigenvalue list + heatmap + always-on spectrum mini-plot (embedded matplotlib)."""

from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ..physics.dos import compute_dos
from ..physics.solver import SolveResult


# Heatmap modes (spectrum is always visible in its own panel)
MODE_PSI2 = "|ψ|²"
MODE_RE = "Re(ψ)"
MODE_IM = "Im(ψ)"
MODE_ARG = "arg(ψ)"


class ResultsView(QWidget):
    """Heatmap (top), spectrum plot (middle), eigenvalue list (bottom).

    The spectrum plot is always visible and always shows all eigenvalues, with
    the currently-selected one highlighted — so you can stare at |ψ|² and the
    spectrum side by side.
    """

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)

        self._result: SolveResult | None = None

        # ---- widgets
        self._list = QListWidget(self)
        self._list.currentRowChanged.connect(self._on_select)

        self._mode = QComboBox(self)
        self._mode.addItems([MODE_PSI2, MODE_RE, MODE_IM, MODE_ARG])
        self._mode.currentIndexChanged.connect(self._refresh_heatmap)

        # Main heatmap figure.
        self._heat_figure = Figure(figsize=(5, 4))
        self._heat_canvas = FigureCanvasQTAgg(self._heat_figure)
        self._heat_canvas.setMinimumSize(240, 200)
        self._heat_ax = self._heat_figure.add_subplot(111)

        # Always-on spectrum figure.
        self._spec_figure = Figure(figsize=(5, 2))
        self._spec_canvas = FigureCanvasQTAgg(self._spec_figure)
        self._spec_canvas.setMinimumSize(240, 120)
        self._spec_ax = self._spec_figure.add_subplot(111)
        self._spec_ax.set_xlabel("n")
        self._spec_ax.set_ylabel("E (meV)")
        self._spec_ax.grid(True, alpha=0.3)

        # Always-on density-of-states figure.
        self._dos_figure = Figure(figsize=(5, 2))
        self._dos_canvas = FigureCanvasQTAgg(self._dos_figure)
        self._dos_canvas.setMinimumSize(240, 120)
        self._dos_ax = self._dos_figure.add_subplot(111)
        self._dos_ax.set_xlabel("E (meV)")
        self._dos_ax.set_ylabel("DoS (1/meV)")
        self._dos_ax.grid(True, alpha=0.3)

        # ---- layout
        # Heatmap panel (display dropdown + big figure).
        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("Display:"))
        mode_row.addWidget(self._mode)
        mode_row.addStretch(1)

        heat_panel = QWidget(self)
        hl = QVBoxLayout(heat_panel)
        hl.setContentsMargins(0, 0, 0, 0)
        hl.addLayout(mode_row)
        hl.addWidget(self._heat_canvas)

        # Spectrum panel (label + figure).
        spec_panel = QWidget(self)
        sl = QVBoxLayout(spec_panel)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.addWidget(QLabel("Spectrum (E vs n)"))
        sl.addWidget(self._spec_canvas)

        # DoS panel (label + figure).
        dos_panel = QWidget(self)
        dl = QVBoxLayout(dos_panel)
        dl.setContentsMargins(0, 0, 0, 0)
        dl.addWidget(QLabel("Density of states"))
        dl.addWidget(self._dos_canvas)

        # Side-by-side spectrum + DoS row.
        mid_split = QSplitter(Qt.Horizontal, self)
        mid_split.addWidget(spec_panel)
        mid_split.addWidget(dos_panel)
        mid_split.setStretchFactor(0, 1)
        mid_split.setStretchFactor(1, 1)
        mid_split.setSizes([350, 350])

        # Eigenvalue list panel.
        list_panel = QWidget(self)
        ll = QVBoxLayout(list_panel)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.addWidget(QLabel("Eigenvalues (meV)"))
        ll.addWidget(self._list)

        splitter = QSplitter(Qt.Vertical, self)
        splitter.addWidget(heat_panel)
        splitter.addWidget(mid_split)
        splitter.addWidget(list_panel)
        splitter.setStretchFactor(0, 5)   # heatmap: big
        splitter.setStretchFactor(1, 2)   # spectrum + DoS row
        splitter.setStretchFactor(2, 2)   # list
        splitter.setSizes([500, 220, 180])

        box = QGroupBox("Results", self)
        bl = QVBoxLayout(box)
        bl.addWidget(splitter)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.addWidget(box)

    # ------------------------------------------------------------------ state
    def set_result(self, result: SolveResult) -> None:
        self._result = result
        self._list.clear()
        for n, e_meV in enumerate(result.eigenvalues_meV):
            item = QListWidgetItem(f"n={n}    E = {e_meV:.4f} meV")
            self._list.addItem(item)

        self._draw_spectrum(selected_row=0 if self._list.count() > 0 else -1)
        self._draw_dos(selected_row=0 if self._list.count() > 0 else -1)
        if self._list.count() > 0:
            self._list.setCurrentRow(0)
        else:
            self._clear_heat_figure()
            self._heat_canvas.draw()

    def clear(self) -> None:
        self._result = None
        self._list.clear()
        self._clear_heat_figure()
        self._clear_spec_figure()
        self._clear_dos_figure()
        self._heat_canvas.draw()
        self._spec_canvas.draw()
        self._dos_canvas.draw()

    # ------------------------------------------------------------------ plotting
    def _on_select(self, row: int) -> None:
        if row < 0:
            return
        self._refresh_heatmap()
        self._draw_spectrum(selected_row=row)
        self._draw_dos(selected_row=row)

    def _refresh_heatmap(self) -> None:
        if self._result is None:
            return
        row = self._list.currentRow()
        if row < 0 or row >= self._result.grid_states.shape[0]:
            return
        self._draw_heatmap(row, self._mode.currentText())

    def _clear_heat_figure(self) -> None:
        self._heat_figure.clear()
        self._heat_ax = self._heat_figure.add_subplot(111)

    def _clear_spec_figure(self) -> None:
        self._spec_figure.clear()
        self._spec_ax = self._spec_figure.add_subplot(111)

    def _clear_dos_figure(self) -> None:
        self._dos_figure.clear()
        self._dos_ax = self._dos_figure.add_subplot(111)

    # ----------------------------- renderers
    def _draw_heatmap(self, row: int, mode: str) -> None:
        psi = self._result.grid_states[row]
        if mode == MODE_PSI2:
            field = np.abs(psi) ** 2
            cmap = "viridis"
            title = f"|ψ_{row}|²"
        elif mode == MODE_RE:
            field = psi.real
            cmap = "RdBu_r"
            title = f"Re ψ_{row}"
        elif mode == MODE_IM:
            field = psi.imag
            cmap = "RdBu_r"
            title = f"Im ψ_{row}"
        else:  # MODE_ARG
            field = np.angle(psi)
            cmap = "twilight"
            title = f"arg ψ_{row}"

        self._clear_heat_figure()
        display = field.T[::-1, :]
        im = self._heat_ax.imshow(
            display,
            cmap=cmap,
            interpolation="nearest",
            aspect="equal",
        )
        self._heat_figure.colorbar(im, ax=self._heat_ax, shrink=0.85)
        E_meV = self._result.eigenvalues_meV[row]
        self._heat_ax.set_title(f"{title}     E = {E_meV:.4f} meV")
        self._heat_ax.set_xlabel("ix")
        self._heat_ax.set_ylabel("iy")
        self._heat_figure.tight_layout()
        self._heat_canvas.draw()

    def _draw_spectrum(self, selected_row: int) -> None:
        if self._result is None:
            return
        e = self._result.eigenvalues_meV
        n = np.arange(len(e))

        self._clear_spec_figure()
        self._spec_ax.plot(
            n, e, "o-", color="steelblue", markersize=5, linewidth=1.0,
            label="eigenvalues",
        )
        if 0 <= selected_row < len(e):
            self._spec_ax.plot(
                selected_row, e[selected_row],
                "o", color="crimson", markersize=9, zorder=5,
                label=f"n={selected_row}",
            )
        self._spec_ax.set_xlabel("n")
        self._spec_ax.set_ylabel("E (meV)")
        self._spec_ax.grid(True, alpha=0.3)
        self._spec_ax.legend(loc="lower right", fontsize=8)
        self._spec_figure.tight_layout()
        self._spec_canvas.draw()

    def _draw_dos(self, selected_row: int) -> None:
        if self._result is None:
            return
        e = self._result.eigenvalues_meV
        grid, dos, sigma = compute_dos(e)

        self._clear_dos_figure()
        if grid.size > 0:
            self._dos_ax.fill_between(grid, dos, alpha=0.25, color="steelblue")
            self._dos_ax.plot(grid, dos, color="steelblue", linewidth=1.2)
            # Mark every eigenvalue as a thin tick along the bottom.
            y_max = float(dos.max()) if dos.size else 1.0
            self._dos_ax.vlines(
                e, 0.0, 0.04 * y_max, color="steelblue", alpha=0.4, linewidth=0.8
            )
            if 0 <= selected_row < len(e):
                self._dos_ax.axvline(
                    e[selected_row], color="crimson", linewidth=1.2, zorder=5,
                    label=f"n={selected_row} → {e[selected_row]:.3f} meV",
                )
                self._dos_ax.legend(loc="upper right", fontsize=8)
            self._dos_ax.set_ylim(bottom=0.0)
            self._dos_ax.set_title(f"σ = {sigma:.3f} meV", fontsize=9)
        self._dos_ax.set_xlabel("E (meV)")
        self._dos_ax.set_ylabel("DoS (1/meV)")
        self._dos_ax.grid(True, alpha=0.3)
        self._dos_figure.tight_layout()
        self._dos_canvas.draw()
