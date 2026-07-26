"""Pre-launch security login dialog.

Validates the operator against a rolling-code table before the main
application window is shown. The table is embedded (obfuscated) directly in
compiled bytecode via ui/_login_codes_data.py rather than shipped as a
plain-text file, so it is not casually readable by opening a file next to or
inside the packaged app. A random counter is selected each time the dialog
is displayed (and again after every failed attempt) so the same
counter/code pair is never predictable or reused in sequence.
"""

from __future__ import annotations

import base64
import csv
import io
import random
from typing import Dict, Optional

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QLineEdit,
    QPushButton, QMessageBox,
)

import importlib
import sys

MAX_ATTEMPTS = 3


def _load_codes() -> Dict[int, str]:
    """Decode {counter: rolling_code} from the embedded, obfuscated blob."""
    codes: Dict[int, str] = {}
    # First, try to read a CSV string embedded in the running main script
    try:
        main_mod = sys.modules.get("__main__")
        if main_mod is not None and hasattr(main_mod, "ROLLING_CODES_CSV"):
            text = getattr(main_mod, "ROLLING_CODES_CSV")
            reader = csv.DictReader(io.StringIO(text))
            for row in reader:
                try:
                    counter = int(row["Counter"])
                except (KeyError, ValueError):
                    continue
                code = (row.get("RollingCode") or "").strip()
                if code:
                    codes[counter] = code
            return codes
    except Exception:
        pass

    # Fallback: try the original embedded, obfuscated module if present
    try:
        _codes_data = importlib.import_module("ui._login_codes_data")
        enc = base64.b85decode(_codes_data._PAYLOAD)
        key = _codes_data._KEY
        raw = bytes(b ^ key[i % len(key)] for i, b in enumerate(enc))
        text = raw.decode("utf-8")
    except Exception:
        return codes
    reader = csv.DictReader(io.StringIO(text))
    for row in reader:
        try:
            counter = int(row["Counter"])
        except (KeyError, ValueError):
            continue
        code = (row.get("RollingCode") or "").strip()
        if code:
            codes[counter] = code
    return codes


class LoginDialog(QDialog):
    """Modal login gate shown before the main window opens.

    A counter is picked at random from the embedded rolling-code table and
    displayed to the operator, who must enter the matching code to proceed.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Security Login")
        self.setModal(True)
        self.setFixedSize(360, 220)
        self.setWindowFlags(
            (self.windowFlags() | Qt.WindowStaysOnTopHint)
            & ~Qt.WindowContextHelpButtonHint
        )

        self._codes = _load_codes()
        self._current_counter: Optional[int] = None
        self._attempts_left = MAX_ATTEMPTS
        self._authenticated = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(12)

        title = QLabel("Wire Terminal Vision System")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("font-size: 14px; font-weight: bold;")
        layout.addWidget(title)

        self._counter_label = QLabel()
        self._counter_label.setAlignment(Qt.AlignCenter)
        self._counter_label.setStyleSheet("font-size: 13px; color: #cccccc;")
        layout.addWidget(self._counter_label)

        code_row = QHBoxLayout()
        code_label = QLabel("Code:")
        self._code_edit = QLineEdit()
        self._code_edit.setEchoMode(QLineEdit.Password)
        self._code_edit.setMaxLength(16)
        self._code_edit.returnPressed.connect(self._on_submit)
        code_row.addWidget(code_label)
        code_row.addWidget(self._code_edit, 1)
        layout.addLayout(code_row)

        self._status_label = QLabel("")
        self._status_label.setAlignment(Qt.AlignCenter)
        self._status_label.setStyleSheet("color: #dd4444; font-size: 11px;")
        self._status_label.setWordWrap(True)
        layout.addWidget(self._status_label)

        btn_row = QHBoxLayout()
        self._login_btn = QPushButton("Login")
        self._login_btn.setDefault(True)
        self._login_btn.clicked.connect(self._on_submit)
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(cancel_btn)
        btn_row.addWidget(self._login_btn)
        layout.addLayout(btn_row)

        if not self._codes:
            self._status_label.setText(
                "Rolling-code table unavailable."
            )
            self._login_btn.setEnabled(False)
            self._code_edit.setEnabled(False)
        else:
            self._pick_new_counter()

    # ── internal ─────────────────────────────────────────────────────

    def _pick_new_counter(self) -> None:
        """Select a new random counter from the loaded code table."""
        self._current_counter = random.choice(list(self._codes.keys()))
        self._counter_label.setText(f"Enter code for counter:  {self._current_counter}")
        self._code_edit.clear()
        self._code_edit.setFocus()

    def _on_submit(self) -> None:
        if self._current_counter is None:
            return
        entered = self._code_edit.text().strip().upper()
        expected = self._codes.get(self._current_counter, "")
        if entered and entered == expected:
            self._authenticated = True
            self.accept()
            return

        self._attempts_left -= 1
        if self._attempts_left <= 0:
            QMessageBox.critical(
                self, "Access Denied",
                "Too many failed attempts. The application will now close."
            )
            self.reject()
            return

        self._status_label.setText(
            f"Incorrect code. {self._attempts_left} attempt(s) remaining."
        )
        # Randomize the counter again so the same pair can't be brute-forced.
        self._pick_new_counter()

    def is_authenticated(self) -> bool:
        return self._authenticated
