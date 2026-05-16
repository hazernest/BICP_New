import sys
import os

# Ensure project root is on the path when run directly
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# On some Windows setups, importing PyQt before torch can trigger
# WinError 1114 when torch loads c10.dll. Preload torch first so
# EfficientAD can initialize reliably in the same process.
try:
    import torch  # noqa: F401
    import torchvision  # noqa: F401
except Exception:
    # AD tab will show its own availability/error status.
    pass

from PyQt5.QtWidgets import QApplication
from PyQt5.QtCore import Qt
from ui.main_window import MainWindow
from ui.styles import DARK_STYLE


def main():
    # Enable HiDPI scaling on macOS / Windows
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)

    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(DARK_STYLE)

    window = MainWindow()
    window.show()

    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
