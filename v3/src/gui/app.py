"""Main window wiring grid -> canvas -> controls -> solver -> results."""

from __future__ import annotations

import time
import traceback

import numpy as np
from PyQt5.QtCore import QObject, QThread, pyqtSignal
from PyQt5.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QMainWindow,
    QMessageBox,
    QSplitter,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)
from PyQt5.QtCore import Qt

from ..model.grid_model import GridModel
from ..physics.hamiltonian import build_hamiltonian
from ..physics.solver import SolveResult, solve
from ..utils.constants import flux_quantum_alpha, hopping_energy_meV
from .control_panel import ControlPanel, SolveParams
from .draw_canvas import DrawCanvas
from .results_view import ResultsView


# --------------------------------------------------------------------- worker
class _SolveWorker(QObject):
    """Runs the Hamiltonian build + eigsolve in a worker thread."""

    finished = pyqtSignal(object, float, int)   # (SolveResult, elapsed_sec, nnz)
    failed = pyqtSignal(str)

    def __init__(self, grid: GridModel, params: SolveParams):
        super().__init__()
        self._grid = grid
        self._params = params

    def run(self) -> None:
        try:
            p = self._params
            alpha = flux_quantum_alpha(p.B_tesla, p.a_nm)
            t_meV = hopping_energy_meV(p.m_star, p.a_nm)
            # Convert per-site gate potential (meV) -> units of t.
            gate_meV = self._grid.effective_on_site_meV()
            on_site_t = gate_meV / t_meV if t_meV != 0 else None
            if on_site_t is not None and not np.any(on_site_t):
                on_site_t = None  # stay on the zero-gate fast path
            t0 = time.perf_counter()
            H = build_hamiltonian(
                self._grid, gauge=p.gauge, alpha=alpha, on_site_t=on_site_t
            )
            if H.shape[0] == 0:
                raise ValueError("No allowed sites: erase some walls first.")
            k = min(p.n_eigen, H.shape[0])
            result = solve(H, self._grid, k=k, t_meV=t_meV)
            elapsed = time.perf_counter() - t0
            self.finished.emit(result, elapsed, int(H.nnz))
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(f"{exc}\n\n{traceback.format_exc()}")


# --------------------------------------------------------------------- window
class MainWindow(QMainWindow):
    """Top-level application window."""

    def __init__(self, Nx: int, Ny: int, a_nm: float):
        super().__init__()
        self.setWindowTitle("2D nanostructure under B-field — solver")

        self._grid = GridModel(Nx, Ny, a_nm=a_nm)

        self._canvas = DrawCanvas(self._grid, self)
        self._controls = ControlPanel(initial_a_nm=a_nm, parent=self)
        self._results = ResultsView(self)

        # Canvas container (centre column).
        canvas_wrap = QWidget(self)
        cwl = QVBoxLayout(canvas_wrap)
        cwl.setContentsMargins(0, 0, 0, 0)
        cwl.addWidget(self._canvas)

        # Three-column horizontal split: [results (plot+list) | canvas | controls]
        main_split = QSplitter(Qt.Horizontal, self)
        main_split.addWidget(self._results)
        main_split.addWidget(canvas_wrap)
        main_split.addWidget(self._controls)
        main_split.setStretchFactor(0, 2)    # plot panel expands
        main_split.setStretchFactor(1, 2)    # canvas expands
        main_split.setStretchFactor(2, 0)    # controls fixed-ish
        main_split.setSizes([500, 500, 320])

        central = QWidget(self)
        cl = QHBoxLayout(central)
        cl.setContentsMargins(4, 4, 4, 4)
        cl.addWidget(main_split)
        self.setCentralWidget(central)

        self.setStatusBar(QStatusBar(self))
        self._refresh_status()

        # wiring
        self._canvas.mask_changed.connect(self._refresh_status)
        self._controls.clear_requested.connect(self._canvas.clear_mask)
        self._controls.invert_requested.connect(self._canvas.invert_mask)
        self._controls.load_mask_requested.connect(self._load_mask)
        self._controls.save_mask_requested.connect(self._save_mask)
        self._controls.solve_requested.connect(self._start_solve)
        self._controls.tool_changed.connect(self._canvas.set_tool)
        self._controls.fill_exterior_requested.connect(self._canvas.fill_exterior)
        self._controls.brush_size_changed.connect(self._canvas.set_brush_size)
        self._controls.gate_voltage_changed.connect(self._canvas.set_gate_voltage)
        self._controls.clear_gate_requested.connect(self._canvas.clear_gate)
        # Seed the canvas with the spinbox's initial value.
        self._canvas.set_gate_voltage(self._controls.gate_voltage_meV())

        self._worker: _SolveWorker | None = None
        self._worker_thread: QThread | None = None

        self.resize(1500, 860)

    # --------------------------------------------------------------- status bar
    def _refresh_status(self) -> None:
        N = self._grid.allowed_count()
        total = self._grid.Nx * self._grid.Ny
        self.statusBar().showMessage(
            f"Grid {self._grid.Nx} x {self._grid.Ny}   |   "
            f"allowed sites: {N} / {total}   |   walls: {total - N}"
        )

    # --------------------------------------------------------------- mask I/O
    def _load_mask(self) -> None:
        fn, _ = QFileDialog.getOpenFileName(
            self, "Load mask", "", "NumPy array (*.npy)"
        )
        if not fn:
            return
        try:
            data = np.load(fn)
            self._grid.load_mask(data)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Load failed", str(exc))
            return
        self._canvas.update()
        self._canvas.mask_changed.emit()

    def _save_mask(self) -> None:
        fn, _ = QFileDialog.getSaveFileName(
            self, "Save mask", "mask.npy", "NumPy array (*.npy)"
        )
        if not fn:
            return
        try:
            np.save(fn, self._grid.mask)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Save failed", str(exc))

    # --------------------------------------------------------------- solving
    def _start_solve(self, params: SolveParams) -> None:
        if self._grid.allowed_count() == 0:
            QMessageBox.warning(
                self, "Nothing to solve", "The whole grid is walled off."
            )
            return

        self._controls.set_solve_enabled(False)
        self.statusBar().showMessage("Solving...")

        self._worker_thread = QThread(self)
        self._worker = _SolveWorker(self._grid, params)
        self._worker.moveToThread(self._worker_thread)
        self._worker_thread.started.connect(self._worker.run)
        self._worker.finished.connect(self._on_solve_finished)
        self._worker.failed.connect(self._on_solve_failed)
        self._worker.finished.connect(self._worker_thread.quit)
        self._worker.failed.connect(self._worker_thread.quit)
        self._worker_thread.finished.connect(self._cleanup_worker)
        self._worker_thread.start()

    def _on_solve_finished(self, result: SolveResult, elapsed: float, nnz: int) -> None:
        self._results.set_result(result)
        N = result.eigenvectors.shape[0]
        self.statusBar().showMessage(
            f"Solved {N} x {N} (nnz={nnz}) for {len(result.eigenvalues_t)} "
            f"eigenpairs in {elapsed:.3f} s"
        )
        self._controls.set_solve_enabled(True)

    def _on_solve_failed(self, message: str) -> None:
        self._controls.set_solve_enabled(True)
        QMessageBox.critical(self, "Solve failed", message)
        self._refresh_status()

    def _cleanup_worker(self) -> None:
        if self._worker is not None:
            self._worker.deleteLater()
            self._worker = None
        if self._worker_thread is not None:
            self._worker_thread.deleteLater()
            self._worker_thread = None
