"""Entry point for the 2D-nanostructure-under-B-field GUI."""

from __future__ import annotations

import sys

from PyQt5.QtWidgets import QApplication

from src.gui.app import MainWindow
from src.gui.grid_setup_dialog import GridSetupDialog


def main() -> int:
    app = QApplication(sys.argv)

    setup = GridSetupDialog()
    if setup.exec_() != setup.Accepted:
        return 0
    Nx, Ny, a_nm = setup.values()

    window = MainWindow(Nx=Nx, Ny=Ny, a_nm=a_nm)
    window.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
