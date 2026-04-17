"""Controls: gauge, B field, pixel spacing, effective mass, #eigenstates, Solve."""

from __future__ import annotations

from dataclasses import dataclass

from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..config import (
    DEFAULT_A_NM,
    DEFAULT_B_TESLA,
    DEFAULT_GAUGE,
    DEFAULT_M_STAR,
    DEFAULT_N_EIGEN,
    GAUGES,
)
from ..utils.constants import (
    cyclotron_energy_meV,
    flux_quantum_alpha,
    hopping_energy_meV,
    magnetic_length_nm,
)


@dataclass
class SolveParams:
    gauge: str
    B_tesla: float
    a_nm: float
    m_star: float
    n_eigen: int


class ControlPanel(QWidget):
    """Right-side panel with physics parameters and the Solve button."""

    solve_requested = pyqtSignal(object)   # emits SolveParams
    clear_requested = pyqtSignal()
    invert_requested = pyqtSignal()
    load_mask_requested = pyqtSignal()
    save_mask_requested = pyqtSignal()
    tool_changed = pyqtSignal(str)         # emits "pencil", "fill" or "gate"
    fill_exterior_requested = pyqtSignal()
    brush_size_changed = pyqtSignal(int)   # emits brush side length (odd, >= 1)
    gate_voltage_changed = pyqtSignal(float)  # emits current gate pen value (meV)
    clear_gate_requested = pyqtSignal()

    def __init__(self, initial_a_nm: float = DEFAULT_A_NM, parent: QWidget | None = None):
        super().__init__(parent)

        # Drawing-group
        draw_grp = QGroupBox("Drawing", self)
        self._btn_pencil = QPushButton("Pencil", self)
        self._btn_pencil.setCheckable(True)
        self._btn_pencil.setChecked(True)
        self._btn_pencil.setToolTip(
            "Left-drag paints walls, right-drag erases."
        )
        self._btn_fill = QPushButton("Fill", self)
        self._btn_fill.setCheckable(True)
        self._btn_fill.setToolTip(
            "Flood fill: left-click fills connected region with walls,\n"
            "right-click fills connected region with empty."
        )
        self._btn_gate = QPushButton("Gate", self)
        self._btn_gate.setCheckable(True)
        self._btn_gate.setToolTip(
            "Paint a finite on-site potential (not an infinite wall).\n"
            "Left-drag paints with the current gate voltage; right-drag erases to 0.\n"
            "Red overlay = barrier (V > 0), blue overlay = well (V < 0)."
        )

        self._btn_fill_outside = QPushButton("Fill outside", self)
        self._btn_fill_outside.setToolTip(
            "Fill every empty region connected to the grid boundary with walls.\n"
            "Useful after drawing a closed well: one click turns the exterior black."
        )

        self._btn_clear = QPushButton("Clear", self)
        self._btn_invert = QPushButton("Invert", self)
        self._btn_load = QPushButton("Load mask...", self)
        self._btn_save = QPushButton("Save mask...", self)

        tool_row = QHBoxLayout()
        tool_row.addWidget(self._btn_pencil)
        tool_row.addWidget(self._btn_fill)
        tool_row.addWidget(self._btn_gate)

        # Gate-voltage spinbox: value the gate tool paints, in meV.
        self._gate_V = QDoubleSpinBox(self)
        self._gate_V.setRange(-10000.0, 10000.0)
        self._gate_V.setDecimals(3)
        self._gate_V.setSingleStep(1.0)
        self._gate_V.setValue(10.0)
        self._gate_V.setSuffix(" meV")
        self._gate_V.setToolTip(
            "Gate potential painted by the Gate tool (meV).\n"
            "Positive = barrier (electrons repelled), negative = well."
        )
        self._btn_clear_gate = QPushButton("Clear gate", self)
        self._btn_clear_gate.setToolTip("Zero the gate voltage on every pixel.")

        gate_row = QHBoxLayout()
        gate_row.addWidget(QLabel("Gate V:"))
        gate_row.addWidget(self._gate_V)
        gate_row.addWidget(self._btn_clear_gate)

        self._brush = QSpinBox(self)
        self._brush.setRange(1, 41)
        self._brush.setSingleStep(2)
        self._brush.setValue(1)
        self._brush.setToolTip(
            "Brush side length (cells). Odd values only: 1, 3, 5, ..."
        )
        brush_row = QHBoxLayout()
        brush_row.addWidget(QLabel("Brush size:"))
        brush_row.addWidget(self._brush)
        brush_row.addStretch(1)

        row_ext = QHBoxLayout()
        row_ext.addWidget(self._btn_fill_outside)
        row1 = QHBoxLayout()
        row1.addWidget(self._btn_clear)
        row1.addWidget(self._btn_invert)
        row2 = QHBoxLayout()
        row2.addWidget(self._btn_load)
        row2.addWidget(self._btn_save)

        dl = QVBoxLayout(draw_grp)
        dl.addWidget(QLabel("Tool:"))
        dl.addLayout(tool_row)
        dl.addLayout(brush_row)
        dl.addLayout(gate_row)
        dl.addLayout(row_ext)
        dl.addLayout(row1)
        dl.addLayout(row2)

        # Physics-group
        phys_grp = QGroupBox("Physics", self)
        self._gauge = QComboBox(self)
        for g in GAUGES:
            self._gauge.addItem(g)
        self._gauge.setCurrentText(DEFAULT_GAUGE)

        self._B = QDoubleSpinBox(self)
        self._B.setRange(0.0, 1000.0)
        self._B.setDecimals(4)
        self._B.setSingleStep(0.1)
        self._B.setValue(DEFAULT_B_TESLA)
        self._B.setSuffix(" T")

        self._alpha_label = QLabel("α = 0.000", self)

        self._a = QDoubleSpinBox(self)
        self._a.setRange(0.01, 1000.0)
        self._a.setDecimals(3)
        self._a.setSingleStep(0.1)
        self._a.setValue(initial_a_nm)
        self._a.setSuffix(" nm")

        self._m = QDoubleSpinBox(self)
        self._m.setRange(0.0001, 10.0)
        self._m.setDecimals(4)
        self._m.setSingleStep(0.01)
        self._m.setValue(DEFAULT_M_STAR)

        self._k = QSpinBox(self)
        self._k.setRange(1, 400)
        self._k.setValue(DEFAULT_N_EIGEN)

        self._derived = QLabel("", self)
        self._derived.setWordWrap(True)
        self._derived.setStyleSheet("color: #555; font-size: 10pt;")

        form = QFormLayout()
        form.addRow("Gauge:", self._gauge)
        form.addRow("B field:", self._B)
        form.addRow("", self._alpha_label)
        form.addRow("Pixel spacing a:", self._a)
        form.addRow("m* / m_e:", self._m)
        form.addRow("# eigenstates:", self._k)

        pl = QVBoxLayout(phys_grp)
        pl.addLayout(form)
        pl.addWidget(self._derived)

        # Solve
        self._btn_solve = QPushButton("Solve", self)
        self._btn_solve.setStyleSheet("font-weight: bold; padding: 6px;")

        root = QVBoxLayout(self)
        root.addWidget(draw_grp)
        root.addWidget(phys_grp)
        root.addWidget(self._btn_solve)
        root.addStretch(1)

        # wiring
        self._btn_clear.clicked.connect(self.clear_requested.emit)
        self._btn_invert.clicked.connect(self.invert_requested.emit)
        self._btn_load.clicked.connect(self.load_mask_requested.emit)
        self._btn_save.clicked.connect(self.save_mask_requested.emit)
        self._btn_solve.clicked.connect(self._emit_solve)
        self._btn_pencil.clicked.connect(lambda: self._set_tool("pencil"))
        self._btn_fill.clicked.connect(lambda: self._set_tool("fill"))
        self._btn_gate.clicked.connect(lambda: self._set_tool("gate"))
        self._btn_fill_outside.clicked.connect(self.fill_exterior_requested.emit)
        self._brush.valueChanged.connect(self._on_brush_changed)
        self._gate_V.valueChanged.connect(
            lambda v: self.gate_voltage_changed.emit(float(v))
        )
        self._btn_clear_gate.clicked.connect(self.clear_gate_requested.emit)

        for w in (self._B, self._a, self._m):
            w.valueChanged.connect(self._refresh_derived)
        self._refresh_derived()

    # ------------------------------------------------------------------ state
    def _refresh_derived(self) -> None:
        B = self._B.value()
        a = self._a.value()
        m = self._m.value()
        alpha = flux_quantum_alpha(B, a)
        t_meV = hopping_energy_meV(m, a)
        hw_c = cyclotron_energy_meV(m, B)
        lB = magnetic_length_nm(B)
        self._alpha_label.setText(f"α = {alpha:.4f}")
        self._derived.setText(
            f"t = {t_meV:.3f} meV   |   ℏω_c = {hw_c:.3f} meV   |   "
            f"l_B = {lB:.2f} nm"
        )

    def set_a_nm(self, a_nm: float) -> None:
        self._a.setValue(float(a_nm))

    def _emit_solve(self) -> None:
        self.solve_requested.emit(self.current_params())

    def current_params(self) -> SolveParams:
        return SolveParams(
            gauge=self._gauge.currentText(),
            B_tesla=float(self._B.value()),
            a_nm=float(self._a.value()),
            m_star=float(self._m.value()),
            n_eigen=int(self._k.value()),
        )

    def set_solve_enabled(self, enabled: bool) -> None:
        self._btn_solve.setEnabled(enabled)
        self._btn_solve.setText("Solving..." if not enabled else "Solve")

    def _set_tool(self, tool: str) -> None:
        self._btn_pencil.setChecked(tool == "pencil")
        self._btn_fill.setChecked(tool == "fill")
        self._btn_gate.setChecked(tool == "gate")
        self.tool_changed.emit(tool)

    def gate_voltage_meV(self) -> float:
        return float(self._gate_V.value())

    def _on_brush_changed(self, value: int) -> None:
        # Enforce odd values: if user typed/arrowed to an even, bump up by one.
        if value % 2 == 0:
            value += 1
            self._brush.blockSignals(True)
            self._brush.setValue(value)
            self._brush.blockSignals(False)
        self.brush_size_changed.emit(int(value))
