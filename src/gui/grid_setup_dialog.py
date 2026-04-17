"""Startup modal to pick grid size and pixel spacing."""

from __future__ import annotations

from PyQt5.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..config import DEFAULT_A_NM, GRID_PRESETS


class GridSetupDialog(QDialog):
    """Modal asking the user for ``Nx``, ``Ny``, and pixel spacing ``a`` (nm)."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("Pick grid size")
        self.setModal(True)

        self._presets = QListWidget(self)
        for (nx, ny) in GRID_PRESETS:
            QListWidgetItem(f"{nx} x {ny}", self._presets)
        self._presets.itemClicked.connect(self._apply_preset)

        self._nx = QSpinBox(self)
        self._nx.setRange(2, 400)
        self._nx.setValue(20)

        self._ny = QSpinBox(self)
        self._ny.setRange(2, 400)
        self._ny.setValue(40)

        self._a_nm = QDoubleSpinBox(self)
        self._a_nm.setRange(0.01, 1000.0)
        self._a_nm.setDecimals(3)
        self._a_nm.setSingleStep(0.1)
        self._a_nm.setValue(DEFAULT_A_NM)
        self._a_nm.setSuffix(" nm")

        form = QFormLayout()
        form.addRow("Nx (columns):", self._nx)
        form.addRow("Ny (rows):", self._ny)
        form.addRow("Pixel spacing a:", self._a_nm)

        side = QVBoxLayout()
        side.addWidget(QLabel("Presets"))
        side.addWidget(self._presets)

        top = QHBoxLayout()
        top.addLayout(side)
        top.addLayout(form)

        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel, parent=self
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        root = QVBoxLayout(self)
        root.addLayout(top)
        root.addWidget(buttons)

        self.setMinimumWidth(380)

    # ---------------------------------------------------------------- slots
    def _apply_preset(self, item: QListWidgetItem) -> None:
        text = item.text()
        nx_str, ny_str = text.split("x")
        self._nx.setValue(int(nx_str.strip()))
        self._ny.setValue(int(ny_str.strip()))

    # ---------------------------------------------------------------- results
    def values(self) -> tuple[int, int, float]:
        return int(self._nx.value()), int(self._ny.value()), float(self._a_nm.value())
