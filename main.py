"""Desktop entry point for GHOST — Forensic Signature Verification Studio."""

from __future__ import annotations

import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("QT_API", "pyside6")

from PySide6.QtWidgets import QApplication

from ghost.ui.main_window import GhostMainWindow
from ghost.ui.theme import apply_theme


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("GHOST Signature Tomography")
    apply_theme(app)

    window = GhostMainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
