import sys
import os

# Ensure project root is on the path when run directly
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import json
import shutil
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np

from vision.pipeline import VisionPipeline, draw_anomaly_regions
_AD_ENGINE_ERR = None
try:
    from vision.ad_engine import (
        EfficientADEngine as _EfficientADEngine,
        torch_available as _ad_torch_available,
        torch_import_error as _ad_torch_import_error,
    )
    _AD_ENGINE_OK = bool(_ad_torch_available())
    _AD_ENGINE_ERR = _ad_torch_import_error()
except (ImportError, RuntimeError, OSError) as exc:
    _EfficientADEngine = None  # type: ignore[assignment,misc]
    _AD_ENGINE_OK = False
    _AD_ENGINE_ERR = str(exc)

_DINO_ENGINE_ERR: str | None = None
try:
    from vision.anomalydino_engine import (
        AnomalyDINOEngine as _AnomalyDINOEngine,
        dino_available as _dino_available,
        dino_import_error as _dino_import_error,
    )
    _DINO_ENGINE_OK = bool(_dino_available())
    _DINO_ENGINE_ERR = _dino_import_error()
except (ImportError, RuntimeError, OSError) as exc:
    _AnomalyDINOEngine = None  # type: ignore[assignment,misc]
    _DINO_ENGINE_OK = False
    _DINO_ENGINE_ERR = str(exc)

try:
    import serial
    from serial.tools import list_ports as list_serial_ports
except ImportError:
    serial = None  # type: ignore[assignment]
    list_serial_ports = None  # type: ignore[assignment]

from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QTabWidget,
    QPushButton, QLabel, QGroupBox, QScrollArea, QSlider, QCheckBox, QFrame,
    QListWidget, QListWidgetItem, QInputDialog, QMessageBox, QSizePolicy,
    QRadioButton, QButtonGroup, QProgressBar, QFileDialog, QComboBox,
    QMenu, QAction,
)
from PyQt5.QtCore import Qt, QRect, pyqtSignal, QPoint, QThread, QSize, QEvent, QTimer
from PyQt5.QtGui import QPixmap, QImage, QFont, QPainter, QPen, QColor, QIcon
import random


# ──────────────────────────────────────────────────────────────────────
# Overlay helpers
# ──────────────────────────────────────────────────────────────────────

def _draw_inspection_time(img: np.ndarray, elapsed_ms: float) -> None:
    """Draw inspection elapsed time in the bottom-right corner of the overlay."""
    text = f"Insp: {elapsed_ms:.1f} ms"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.42
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    h, w = img.shape[:2]
    margin = 6
    x = w - tw - margin
    y = h - margin
    # Dark background pill
    cv2.rectangle(img, (x - 3, y - th - 3), (x + tw + 3, y + baseline + 1),
                  (15, 15, 25), -1)
    cv2.putText(img, text, (x, y), font, scale, (180, 220, 255), thickness,
                cv2.LINE_AA)


# ──────────────────────────────────────────────────────────────────────
# Two-option direction toggle (Up/Down or Left/Right)
# ──────────────────────────────────────────────────────────────────────

class DirectionToggle(QWidget):
    """A compact two-button toggle that selects between two labelled options.

    Emits `changed(str)` with the currently selected option string.
    """
    changed = pyqtSignal(str)

    _ACTIVE   = "background:#888888; color:#ffffff; font-size:11px; font-weight:bold; border-radius:3px; padding:2px 6px;"
    _INACTIVE = "background:#2a2a2a; color:#888888; font-size:11px; border-radius:3px; padding:2px 6px;"

    def __init__(self, opt_a: str, opt_b: str, default: str = None, parent=None):
        super().__init__(parent)
        self._opts = (opt_a, opt_b)
        self._current = default or opt_a
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(3)
        self._btns = {}
        for opt in (opt_a, opt_b):
            btn = QPushButton(opt.capitalize())
            btn.setFixedHeight(22)
            btn.setCursor(Qt.PointingHandCursor)
            btn.clicked.connect(lambda _, o=opt: self._select(o))
            row.addWidget(btn)
            self._btns[opt] = btn
        self._refresh()

    def _select(self, opt: str):
        if self._current != opt:
            self._current = opt
            self._refresh()
            self.changed.emit(opt)

    def _refresh(self):
        for opt, btn in self._btns.items():
            btn.setStyleSheet(self._ACTIVE if opt == self._current else self._INACTIVE)

    def value(self) -> str:
        return self._current

    def set_value(self, opt: str):
        if opt in self._btns and opt != self._current:
            self._current = opt
            self._refresh()


# ──────────────────────────────────────────────────────────────────────
# Reusable labeled slider row
# ──────────────────────────────────────────────────────────────────────

class LabeledSlider(QWidget):
    """
    A horizontal slider with a name label on the left and the live
    numeric value on the right.

    If `odd_only` is True, values are snapped to the nearest odd integer
    (useful for OpenCV kernel / block-size parameters).
    """
    value_changed = pyqtSignal(int)

    def __init__(
        self,
        label: str,
        min_val: int,
        max_val: int,
        default: int,
        unit: str = "",
        odd_only: bool = False,
        parent=None,
    ):
        super().__init__(parent)
        self._unit = unit
        self._odd_only = odd_only

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(1)

        # ── top row: label + value ──
        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)

        self._name_lbl = QLabel(label)
        self._name_lbl.setStyleSheet("color: #888888; font-size: 11px;")

        self._val_lbl = QLabel()
        self._val_lbl.setStyleSheet(
            "color: #cccccc; font-size: 11px; font-weight: bold;"
        )
        self._val_lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)

        top.addWidget(self._name_lbl)
        top.addStretch()
        top.addWidget(self._val_lbl)

        # ── slider ──
        self._slider = QSlider(Qt.Horizontal)
        self._slider.setMinimum(min_val)
        self._slider.setMaximum(max_val)
        self._slider.setValue(default)
        self._slider.setMinimumHeight(18)
        self._slider.setStyleSheet("""
            QSlider::groove:horizontal {
                height: 4px; background: #333333; border-radius: 2px;
            }
            QSlider::handle:horizontal {
                background: #888888; width: 12px; height: 12px;
                margin: -4px 0; border-radius: 6px;
            }
            QSlider::sub-page:horizontal {
                background: #666666; border-radius: 2px;
            }
        """)
        self._slider.valueChanged.connect(self._on_change)

        outer.addLayout(top)
        outer.addWidget(self._slider)

        self._update_label(default)

    def _on_change(self, raw: int):
        value = self._snapped(raw)
        if self._slider.value() != value:
            self._slider.blockSignals(True)
            self._slider.setValue(value)
            self._slider.blockSignals(False)
        self._update_label(value)
        self.value_changed.emit(value)

    def _snapped(self, v: int) -> int:
        if self._odd_only and v % 2 == 0:
            return v + 1
        return v

    def _update_label(self, v: int):
        self._val_lbl.setText(f"{v}{self._unit}")

    def value(self) -> int:
        return self._snapped(self._slider.value())

    def set_value(self, v: int):
        self._slider.setValue(v)


# ──────────────────────────────────────────────────────────────────────
# Learn sub-tab
# ──────────────────────────────────────────────────────────────────────

class LearnTab(QWidget):
    """
    Fine-tuning sliders for the Learn (terminal detection + segmentation)
    pipeline, plus a Learn button and a Reset button.
    Supports 2 templates: "Crimped" and "Uncrimped" with sequence validation.
    """

    mode_changed = pyqtSignal(str)

    def __init__(self, camera_panel, camera_id: int, pipeline: VisionPipeline, parent=None):
        super().__init__(parent)
        self.camera_panel = camera_panel
        self.camera_id = camera_id
        self.pipeline = pipeline
        
        # Template storage: one for Crimped, one for Uncrimped
        self._template_crimped = None
        self._template_uncrimped = None
        self._last_learned_type = None  # "Crimped" or "Uncrimped"
        self._sequence_history = []  # Track sequence for validation

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(10)

        # ── Sequence Check ──
        seq_check_layout = QHBoxLayout()
        self.seq_check_box = QCheckBox("Sequence Check (Detect Miscrimped)")
        self.seq_check_box.setStyleSheet("color: #cccccc; font-weight: bold;")
        self.seq_status_label = QLabel("(disabled)")
        self.seq_status_label.setStyleSheet("color: #888888; font-size: 10px;")
        seq_check_layout.addWidget(self.seq_check_box)
        seq_check_layout.addWidget(self.seq_status_label)
        seq_check_layout.addStretch()
        layout.addLayout(seq_check_layout)

        # ── Action buttons ──
        btn_row = QHBoxLayout()
        self.learn_crimped_btn = QPushButton("Learn Crimped")
        self.learn_crimped_btn.setObjectName("learn_crimped_btn")
        self.learn_crimped_btn.setMinimumHeight(34)
        self.learn_crimped_btn.setStyleSheet("background-color: #2a2a2a;")

        self.learn_uncrimped_btn = QPushButton("Learn Uncrimped")
        self.learn_uncrimped_btn.setObjectName("learn_uncrimped_btn")
        self.learn_uncrimped_btn.setMinimumHeight(34)
        self.learn_uncrimped_btn.setStyleSheet("background-color: #2a2a2a;")

        self.reset_btn = QPushButton("Reset All Templates")
        self.reset_btn.setObjectName("reset_btn")
        self.reset_btn.setMinimumHeight(34)

        btn_row.addWidget(self.learn_crimped_btn)
        btn_row.addWidget(self.learn_uncrimped_btn)
        btn_row.addWidget(self.reset_btn)
        layout.addLayout(btn_row)

        # ── Terminal detection group ──
        det_group = QGroupBox("Terminal Detection")
        det_layout = QVBoxLayout(det_group)
        det_layout.setSpacing(8)
        det_layout.setContentsMargins(10, 10, 10, 10)

        self.sl_block = LabeledSlider(
            "Threshold block size", 3, 51, 11, odd_only=True
        )
        self.sl_c = LabeledSlider("Threshold C", 1, 20, 3)
        self.sl_min_area = LabeledSlider(
            "Min object area", 1, 50, 8, unit="%×0.1"
        )
        self.sl_morph = LabeledSlider(
            "Morph close kernel", 1, 21, 5, odd_only=True
        )

        for sl in (self.sl_block, self.sl_c, self.sl_min_area, self.sl_morph):
            det_layout.addWidget(sl)

        layout.addWidget(det_group)

        # ── Blur group ──
        blur_group = QGroupBox("Pre-processing")
        blur_layout = QVBoxLayout(blur_group)
        blur_layout.setSpacing(8)
        blur_layout.setContentsMargins(10, 10, 10, 10)

        self.sl_blur = LabeledSlider(
            "Gaussian blur kernel", 1, 15, 5, odd_only=True
        )
        blur_layout.addWidget(self.sl_blur)
        layout.addWidget(blur_group)

        # ── Status ──
        self.status_label = QLabel("Adjust sliders then click Learn Crimped or Learn Uncrimped.")
        self.status_label.setObjectName("status_label")
        self.status_label.setWordWrap(True)
        self.status_label.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.status_label.setMinimumHeight(40)
        layout.addWidget(self.status_label)

        # ── Transform info ──
        self.transform_label = QLabel("")
        self.transform_label.setStyleSheet(
            "color: #888888; font-size: 10px; padding: 2px;"
        )
        self.transform_label.setWordWrap(True)
        self.transform_label.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        layout.addWidget(self.transform_label)

        # ── Template Preview (2 templates: Crimped & Uncrimped) ──
        tmpl_group = QGroupBox("Learned Templates")
        tl = QVBoxLayout(tmpl_group)
        tl.setContentsMargins(8, 8, 8, 8)
        tl.setSpacing(8)

        # Crimped template
        crimped_layout = QVBoxLayout()
        crimped_label = QLabel("Crimped")
        crimped_label.setStyleSheet("color: #cccccc; font-weight: bold; font-size: 11px;")
        crimped_layout.addWidget(crimped_label, alignment=Qt.AlignCenter)
        self._tmpl_preview_crimped = QLabel("Not learned")
        self._tmpl_preview_crimped.setFixedSize(160, 90)
        self._tmpl_preview_crimped.setAlignment(Qt.AlignCenter)
        self._tmpl_preview_crimped.setWordWrap(True)
        self._tmpl_preview_crimped.setStyleSheet(
            "background-color: #111111; border: 1px dashed #444444;"
            "border-radius: 0px; color: #555555; font-size: 9px;"
        )
        crimped_layout.addWidget(self._tmpl_preview_crimped, alignment=Qt.AlignCenter)
        
        # Uncrimped template
        uncrimped_layout = QVBoxLayout()
        uncrimped_label = QLabel("Uncrimped")
        uncrimped_label.setStyleSheet("color: #cccccc; font-weight: bold; font-size: 11px;")
        uncrimped_layout.addWidget(uncrimped_label, alignment=Qt.AlignCenter)
        self._tmpl_preview_uncrimped = QLabel("Not learned")
        self._tmpl_preview_uncrimped.setFixedSize(160, 90)
        self._tmpl_preview_uncrimped.setAlignment(Qt.AlignCenter)
        self._tmpl_preview_uncrimped.setWordWrap(True)
        self._tmpl_preview_uncrimped.setStyleSheet(
            "background-color: #111111; border: 1px dashed #444444;"
            "border-radius: 0px; color: #555555; font-size: 9px;"
        )
        uncrimped_layout.addWidget(self._tmpl_preview_uncrimped, alignment=Qt.AlignCenter)
        
        # Horizontal layout for both templates
        templates_row = QHBoxLayout()
        templates_row.addLayout(crimped_layout)
        templates_row.addLayout(uncrimped_layout)
        tl.addLayout(templates_row)
        layout.addWidget(tmpl_group)

        layout.addStretch()

        # Connect buttons
        self.learn_crimped_btn.clicked.connect(lambda: self.on_learn_template("Crimped"))
        self.learn_uncrimped_btn.clicked.connect(lambda: self.on_learn_template("Uncrimped"))
        self.reset_btn.clicked.connect(self.on_reset)
        self.seq_check_box.stateChanged.connect(self._on_seq_check_toggled)

        # Live-preview on slider change
        for sl in (
            self.sl_block, self.sl_c, self.sl_min_area, self.sl_morph,
            self.sl_blur,
        ):
            sl.value_changed.connect(self._on_param_changed)

    # ------------------------------------------------------------------

    def get_params(self) -> dict:
        return {
            "threshold_block_size": self.sl_block.value(),
            "threshold_c":          self.sl_c.value(),
            "min_area_pct":         self.sl_min_area.value() * 0.1,
            "morph_kernel":         self.sl_morph.value(),
            "blur_kernel":          self.sl_blur.value(),
        }

    def recipe_state(self, folder: Path) -> dict:
        templates = {}
        for name, template in (("crimped", self._template_crimped), ("uncrimped", self._template_uncrimped)):
            if template is not None:
                filename = f"{name}_template.npy"
                np.save(folder / filename, template)
                templates[name] = filename
        return {"params": self.get_params(), "sequence_check": self.seq_check_box.isChecked(),
                "last_learned_type": self._last_learned_type,
                "sequence_history": list(self._sequence_history), "templates": templates}

    def load_recipe_state(self, state: dict, folder: Path) -> None:
        params = state.get("params", {})
        sliders = {"threshold_block_size": self.sl_block, "threshold_c": self.sl_c,
                   "min_area_pct": self.sl_min_area, "morph_kernel": self.sl_morph,
                   "blur_kernel": self.sl_blur}
        for key, slider in sliders.items():
            if key in params:
                value = int(round(params[key] / 0.1)) if key == "min_area_pct" else int(params[key])
                slider._slider.setValue(value)
        self.seq_check_box.setChecked(bool(state.get("sequence_check", False)))
        self._sequence_history = list(state.get("sequence_history", []))
        self._last_learned_type = state.get("last_learned_type")
        for name, attr, preview in (("crimped", "_template_crimped", self._tmpl_preview_crimped),
                                    ("uncrimped", "_template_uncrimped", self._tmpl_preview_uncrimped)):
            filename = state.get("templates", {}).get(name)
            template = np.load(folder / filename) if filename and (folder / filename).exists() else None
            setattr(self, attr, template)
            self._update_single_preview(template, preview, name.title())

    def _on_param_changed(self, _val: int):
        """Re-run learn live whenever a slider changes (if image is loaded)."""
        if self.camera_panel.original_image is not None and self._last_learned_type:
            self.on_learn_template(self._last_learned_type, silent=True)

    def _on_seq_check_toggled(self, state: int):
        """Handle sequence check toggle."""
        if state == Qt.Checked:
            self._sequence_history = []
            self.seq_status_label.setText("(enabled - tracking sequence)")
            self.seq_status_label.setStyleSheet("color: #88dd88; font-size: 10px;")
        else:
            self._sequence_history = []
            self.seq_status_label.setText("(disabled)")
            self.seq_status_label.setStyleSheet("color: #888888; font-size: 10px;")

    def on_learn_template(self, template_type: str, silent: bool = False):
        """Learn a template: 'Crimped' or 'Uncrimped'."""
        img = self.camera_panel.original_image
        if img is None:
            if not silent:
                self.status_label.setText(
                    "No image loaded. Drop a 640×480 image onto the camera view first."
                )
            return
        if not silent:
            self.status_label.setText(f"Running Learn ({template_type})...")
        
        result = self.pipeline.learn(img, self.get_params())
        if result is not None:
            self.camera_panel.set_overlay(result)
            self.mode_changed.emit("learn")
            
            # Store the template
            if template_type == "Crimped":
                self._template_crimped = self.pipeline._template_gray.copy() if self.pipeline._template_gray is not None else None
            elif template_type == "Uncrimped":
                self._template_uncrimped = self.pipeline._template_gray.copy() if self.pipeline._template_gray is not None else None
            
            self._last_learned_type = template_type
            
            # Check sequence if enabled
            if self.seq_check_box.isChecked():
                self._check_sequence(template_type)
            
            if not silent:
                self.status_label.setText(f"{template_type} template learned.")
            
            # Update transform label
            ref = self.pipeline.ref_centre
            dx, dy, angle = self.pipeline.last_transform
            if ref is not None:
                ref_txt = f"Ref centre: ({ref[0]:.0f}, {ref[1]:.0f}) px"
                delta_txt = f"Δ Translation: ({dx:+.1f}, {dy:+.1f}) px  |  Δ Rotation: {angle:+.1f}°"
                self.transform_label.setText(f"{ref_txt}\n{delta_txt}")
            
            # Update both template previews
            self._update_template_previews()
        else:
            if not silent:
                self.status_label.setText("Learn failed - could not detect terminal outline.")
            self.transform_label.setText("")

    def _check_sequence(self, template_type: str):
        """Validate sequence alternation. Should alternate: Crimped-Uncrimped or vice versa."""
        self._sequence_history.append(template_type)
        
        # Check if we have at least 2 items
        if len(self._sequence_history) >= 2:
            last_two = self._sequence_history[-2:]
            if last_two[0] == last_two[1]:
                # Two of the same type in sequence - MISCRIMPED DEFECT
                self.status_label.setText(
                    f"⚠️ SEQUENCE ERROR - Two {last_two[0]} in a row (Miscrimped Defect Detected!)"
                )
                self.status_label.setStyleSheet("color: #ff4444; font-weight: bold;")
            else:
                # Proper sequence
                seq_str = " → ".join(self._sequence_history[-4:])
                self.seq_status_label.setText(f"Sequence OK: {seq_str}")
                self.seq_status_label.setStyleSheet("color: #88dd88; font-size: 10px;")

    def _update_template_previews(self):
        """Render both Crimped and Uncrimped templates in the preview labels."""
        self._update_single_preview(self._template_crimped, self._tmpl_preview_crimped, "Crimped")
        self._update_single_preview(self._template_uncrimped, self._tmpl_preview_uncrimped, "Uncrimped")

    def _update_single_preview(self, gray, label_widget, name: str):
        """Render a single grayscale template crop in a preview label."""
        PREV_W, PREV_H = 160, 90
        if gray is None or gray.size == 0:
            label_widget.setPixmap(QPixmap())
            label_widget.setText(f"Not learned")
            label_widget.setStyleSheet(
                "background-color: #111111; border: 1px dashed #444444;"
                "border-radius: 0px; color: #555555; font-size: 9px;"
            )
            return
        h, w = gray.shape[:2]
        scale = min(PREV_W / w, PREV_H / h)
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        resized = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB)
        qimg = QImage(rgb.data, nw, nh, nw * 3, QImage.Format_RGB888)
        canvas = QPixmap(PREV_W, PREV_H)
        canvas.fill(Qt.black)
        from PyQt5.QtGui import QPainter
        painter = QPainter(canvas)
        painter.drawPixmap((PREV_W - nw) // 2, (PREV_H - nh) // 2,
                           QPixmap.fromImage(qimg.copy()))
        painter.end()
        label_widget.setPixmap(canvas)
        label_widget.setText("")
        label_widget.setStyleSheet(
            "background-color: #111111; border: 1px solid #88dd88; border-radius: 0px;"
        )

    def on_reset(self):
        """Reset all templates, sequence history, and pipeline."""
        self.pipeline.reset_reference()
        self.camera_panel.reset_overlay()
        self.mode_changed.emit("none")
        
        # Clear both templates
        self._template_crimped = None
        self._template_uncrimped = None
        self._last_learned_type = None
        self._sequence_history = []
        
        self.status_label.setText("All templates reset.")
        self.transform_label.setText("")
        
        # Update both preview labels
        self._update_single_preview(None, self._tmpl_preview_crimped, "Crimped")
        self._update_single_preview(None, self._tmpl_preview_uncrimped, "Uncrimped")
        
        # Reset sequence status if enabled
        if self.seq_check_box.isChecked():
            self.seq_status_label.setText("(enabled - tracking sequence)")
            self.seq_status_label.setStyleSheet("color: #88dd88; font-size: 10px;")

    def has_template_type(self, template_type: str) -> bool:
        """Check if a template type has been learned."""
        if template_type == "Crimped":
            return self._template_crimped is not None
        elif template_type == "Uncrimped":
            return self._template_uncrimped is not None
        return False

    def is_sequence_check_enabled(self) -> bool:
        """Check if sequence validation is enabled."""
        return self.seq_check_box.isChecked()

    def validate_sequence_and_report(self, received_template_type: str) -> tuple[bool, str]:
        """
        Validate received image against sequence. Called during inspection on received images.
        Returns (is_valid, message).
        """
        if not self.is_sequence_check_enabled():
            return True, ""
        
        self._sequence_history.append(received_template_type)
        
        # Check if we have at least 2 items
        if len(self._sequence_history) >= 2:
            last_two = self._sequence_history[-2:]
            if last_two[0] == last_two[1]:
                # Two of the same type in sequence - MISCRIMPED DEFECT
                seq_str = " → ".join(self._sequence_history[-4:])
                msg = f"MISCRIMPED: Two {last_two[0]} in sequence - {seq_str}"
                return False, msg
            else:
                # Proper sequence
                seq_str = " → ".join(self._sequence_history[-4:])
                return True, f"Sequence OK: {seq_str}"
        
        return True, ""


# ──────────────────────────────────────────────────────────────────────
# ROI tab - Draw ROI + defect detection sliders for one ROI
# ──────────────────────────────────────────────────────────────────────

class RoiTab(QWidget):
    """
    Per-ROI tab: Draw ROI, learn no-wire reference, set H/V baselines, wire threshold.
    Both ROI 1 and ROI 2 use the same wire-measurement approach.
    """

    def __init__(self, camera_panel, camera_id: int, roi_index: int,
                 pipeline: VisionPipeline, parent=None):
        super().__init__(parent)
        self.camera_panel = camera_panel
        self.camera_id = camera_id
        self.roi_index = roi_index
        self.pipeline = pipeline

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(10)

        # ── ROI draw / template preview group ──
        roi_group = QGroupBox(f"Template Preview - ROI {roi_index + 1}")
        roi_inner = QVBoxLayout(roi_group)
        roi_inner.setContentsMargins(8, 8, 8, 8)
        roi_inner.setSpacing(6)

        self._preview = RoiPreviewLabel(roi_index)
        roi_inner.addWidget(self._preview, alignment=Qt.AlignCenter)

        self.draw_btn = QPushButton(f"Draw ROI {roi_index + 1}")
        self.draw_btn.setObjectName("draw_roi_btn")
        self.draw_btn.setMinimumHeight(30)
        roi_inner.addWidget(self.draw_btn)

        self._roi_status = QLabel("Not set - draw a region on the camera view")
        self._roi_status.setStyleSheet("color: #555555; font-size: 10px; padding: 2px;")
        self._roi_status.setWordWrap(True)
        roi_inner.addWidget(self._roi_status)

        self._transform_label = QLabel("")
        self._transform_label.setStyleSheet("color: #777777; font-size: 10px; padding: 2px;")
        self._transform_label.setWordWrap(True)
        roi_inner.addWidget(self._transform_label)

        layout.addWidget(roi_group)

        # ── No-wire learn group ──
        learn_group = QGroupBox("No-Wire Reference")
        learn_inner = QVBoxLayout(learn_group)
        learn_inner.setContentsMargins(8, 8, 8, 8)
        learn_inner.setSpacing(6)


        self.learn_no_wire_btn = QPushButton("Learn (No Wire)")
        self.learn_no_wire_btn.setObjectName("learn_no_wire_btn")
        self.learn_no_wire_btn.setMinimumHeight(30)
        learn_inner.addWidget(self.learn_no_wire_btn)

        self._learn_status = QLabel("No-wire template: NOT SET")
        self._learn_status.setStyleSheet("color: #888888; font-size: 10px; padding: 2px;")
        self._learn_status.setWordWrap(True)
        learn_inner.addWidget(self._learn_status)

        # Histogram + range sliders
        self._hist_widget = HistogramWidget()
        learn_inner.addWidget(self._hist_widget)
        self.sl_hist_lower = LabeledSlider("Lower bound", 0, 254, 0)
        self.sl_hist_upper = LabeledSlider("Upper bound", 1, 255, 180)
        learn_inner.addWidget(self.sl_hist_lower)
        learn_inner.addWidget(self.sl_hist_upper)

        layout.addWidget(learn_group)

        # ── Baseline drawing group ──
        baseline_group = QGroupBox("Measurement Baselines")
        baseline_inner = QVBoxLayout(baseline_group)
        baseline_inner.setContentsMargins(8, 8, 8, 8)
        baseline_inner.setSpacing(6)


        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        self.set_h_btn = QPushButton("Set H Baseline")
        self.set_h_btn.setMinimumHeight(28)

        self.set_v_btn = QPushButton("Set V Baseline")
        self.set_v_btn.setMinimumHeight(28)

        btn_row.addWidget(self.set_h_btn)
        btn_row.addWidget(self.set_v_btn)
        baseline_inner.addLayout(btn_row)

        # Direction toggles
        dir_row = QHBoxLayout()
        dir_row.setSpacing(6)

        h_dir_col = QVBoxLayout()
        h_dir_col.setSpacing(2)
        h_dir_lbl = QLabel("H direction")
        h_dir_lbl.setStyleSheet("color: #888888; font-size: 10px;")
        self.h_dir_toggle = DirectionToggle('up', 'down', default='up')
        h_dir_col.addWidget(h_dir_lbl)
        h_dir_col.addWidget(self.h_dir_toggle)
        dir_row.addLayout(h_dir_col)

        v_dir_col = QVBoxLayout()
        v_dir_col.setSpacing(2)
        v_dir_lbl = QLabel("V direction")
        v_dir_lbl.setStyleSheet("color: #888888; font-size: 10px;")
        self.v_dir_toggle = DirectionToggle('left', 'right', default='left')
        v_dir_col.addWidget(v_dir_lbl)
        v_dir_col.addWidget(self.v_dir_toggle)
        dir_row.addLayout(v_dir_col)

        baseline_inner.addLayout(dir_row)

        self._baseline_status = QLabel("H: not set   V: not set")
        self._baseline_status.setStyleSheet("color: #777777; font-size: 10px; padding: 2px;")
        baseline_inner.addWidget(self._baseline_status)

        layout.addWidget(baseline_group)

        # ── Wire detection threshold ──
        wire_group = QGroupBox("Wire Detection")
        wl = QVBoxLayout(wire_group)
        wl.setContentsMargins(10, 10, 10, 10)
        wl.setSpacing(7)
        self._wire_hist_widget = HistogramWidget()
        wl.addWidget(self._wire_hist_widget)
        self.sl_wire_lower = LabeledSlider("Wire lower bound", 0, 254, 0)
        self.sl_wire_upper = LabeledSlider("Wire upper bound", 1, 255, 80)
        wl.addWidget(self.sl_wire_lower)
        wl.addWidget(self.sl_wire_upper)
        layout.addWidget(wire_group)

        # ── Current Preview ──
        cur_group = QGroupBox("Current Preview")
        cur_inner = QVBoxLayout(cur_group)
        cur_inner.setContentsMargins(8, 8, 8, 8)
        cur_inner.setSpacing(6)


        self._current_preview = RoiPreviewLabel(roi_index)
        cur_inner.addWidget(self._current_preview, alignment=Qt.AlignCenter)

        self.update_preview_btn = QPushButton("Update Current Preview")
        self.update_preview_btn.setMinimumHeight(28)

        cur_inner.addWidget(self.update_preview_btn)

        layout.addWidget(cur_group)

        layout.addStretch()

        # ── Connections ──
        self.draw_btn.clicked.connect(self._start_roi)
        self.learn_no_wire_btn.clicked.connect(self._on_learn_no_wire)
        self.set_h_btn.clicked.connect(lambda: self._preview.set_draw_mode('h'))
        self.set_v_btn.clicked.connect(lambda: self._preview.set_draw_mode('v'))
        self._preview.baseline_h_set.connect(self._on_baseline_h)
        self._preview.baseline_v_set.connect(self._on_baseline_v)
        self.h_dir_toggle.changed.connect(
            lambda d: self.pipeline.set_roi_baseline_dir(self.roi_index, 'h', d))
        self.v_dir_toggle.changed.connect(
            lambda d: self.pipeline.set_roi_baseline_dir(self.roi_index, 'v', d))
        self.camera_panel.roi_drawn.connect(self._on_roi_drawn)
        self.sl_wire_lower.value_changed.connect(self._on_wire_bounds_changed)
        self.sl_wire_upper.value_changed.connect(self._on_wire_bounds_changed)
        self.update_preview_btn.clicked.connect(self._on_update_current_preview)
        self.sl_hist_lower.value_changed.connect(self._on_hist_bounds_changed)
        self.sl_hist_upper.value_changed.connect(self._on_hist_bounds_changed)

        # Push initial defaults
        self.pipeline.set_roi_defect_params(self.roi_index, self.get_defect_params())

    # ------------------------------------------------------------------

    def get_defect_params(self) -> dict:
        return {
            "wire_lower": self.sl_wire_lower.value(),
            "wire_upper": self.sl_wire_upper.value(),
        }

    def _start_roi(self):
        self.camera_panel.start_roi_drawing(self.roi_index)
        self._roi_status.setText(f"Click and drag on Camera {self.camera_id} view...")
        self._roi_status.setStyleSheet("color: #aaaaaa; font-size: 10px; padding: 2px;")

    def _on_hist_bounds_changed(self, _=None):
        lower = self.sl_hist_lower.value()
        upper = self.sl_hist_upper.value()
        # Enforce lower < upper
        if lower >= upper:
            if upper < 255:
                self.sl_hist_upper._slider.setValue(lower + 1)
            else:
                self.sl_hist_lower._slider.setValue(upper - 1)
            lower = self.sl_hist_lower.value()
            upper = self.sl_hist_upper.value()
        self._hist_widget.set_bounds(lower, upper)
        self.pipeline.update_roi_edge_mask(self.roi_index, lower, upper)
        self._update_template_preview()

    def _update_template_preview(self):
        """Rebuild the template preview image with the histogram range highlighted."""
        tmpl_gray = self.pipeline._roi_no_wire_template[self.roi_index]
        if tmpl_gray is None:
            return
        lower = self.sl_hist_lower.value()
        upper = self.sl_hist_upper.value()
        preview = cv2.cvtColor(tmpl_gray, cv2.COLOR_GRAY2BGR)
        # Tint pixels inside [lower, upper] range in green
        in_range = (tmpl_gray >= lower) & (tmpl_gray <= upper)
        tint = np.zeros_like(preview)
        tint[in_range] = (60, 200, 80)
        cv2.addWeighted(tint, 0.45, preview, 0.55, 0, dst=preview)
        # Draw outer contour (green) and hole contours (red) from stored mask
        edge_mask = self.pipeline._roi_edge_mask[self.roi_index]
        if edge_mask is not None:
            em = cv2.resize(edge_mask, (tmpl_gray.shape[1], tmpl_gray.shape[0]),
                            interpolation=cv2.INTER_NEAREST)
            cnts, hier = cv2.findContours(em, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            if hier is not None:
                outer = [cnts[i] for i in range(len(cnts)) if hier[0][i][3] < 0]
                holes = [cnts[i] for i in range(len(cnts)) if hier[0][i][3] >= 0]
                cv2.drawContours(preview, outer, -1, (0, 255, 80), 1)   # bright green
                cv2.drawContours(preview, holes, -1, (0, 0, 255), 1)    # red
        self._preview.update_from_image(preview)

    def _on_learn_no_wire(self):
        img = self.camera_panel.original_image
        lower = self.sl_hist_lower.value()
        upper = self.sl_hist_upper.value()
        msg = self.pipeline.learn_roi_no_wire(img, self.roi_index, lower, upper)
        learned = self.pipeline.roi_no_wire_learned[self.roi_index]
        if learned:
            self._learn_status.setText("No-wire template: SET  \u2713")
            self._learn_status.setStyleSheet("color: #bbbbbb; font-size: 10px; padding: 2px;")
            # Populate histogram with the template's grayscale distribution
            tmpl_gray = self.pipeline._roi_no_wire_template[self.roi_index]
            if tmpl_gray is not None:
                self._hist_widget.set_image(tmpl_gray)
                self._hist_widget.set_bounds(self.sl_hist_lower.value(), self.sl_hist_upper.value())
            # Show range-highlighted template preview
            self._update_template_preview()
        else:
            self._learn_status.setText(f"No-wire template: NOT SET - {msg}")
            self._learn_status.setStyleSheet("color: #888888; font-size: 10px; padding: 2px;")

    def _on_wire_bounds_changed(self, _=None):
        lower = self.sl_wire_lower.value()
        upper = self.sl_wire_upper.value()
        # Enforce lower < upper
        if lower >= upper:
            if upper < 255:
                self.sl_wire_upper._slider.setValue(lower + 1)
            else:
                self.sl_wire_lower._slider.setValue(upper - 1)
            lower = self.sl_wire_lower.value()
            upper = self.sl_wire_upper.value()
        self._wire_hist_widget.set_bounds(lower, upper)
        self.pipeline.set_roi_defect_params(self.roi_index, self.get_defect_params())
        self._on_update_current_preview()

    def _on_update_current_preview(self):
        crop = self.camera_panel.get_roi_crop(self.roi_index)
        if crop is not None:
            # Populate wire histogram from live crop
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
            self._wire_hist_widget.set_image(gray)
            self._wire_hist_widget.set_bounds(
                self.sl_wire_lower.value(), self.sl_wire_upper.value())
            rendered = self.pipeline.render_wire_preview(crop, self.roi_index)
            self._current_preview.update_from_image(rendered)

    def _on_baseline_h(self, frac: float):
        self.pipeline.set_roi_baseline(self.roi_index, 'h', frac)
        self._update_baseline_status()

    def _on_baseline_v(self, frac: float):
        self.pipeline.set_roi_baseline(self.roi_index, 'v', frac)
        self._update_baseline_status()

    def _update_baseline_status(self):
        h = self.pipeline._roi_baseline_h[self.roi_index]
        v = self.pipeline._roi_baseline_v[self.roi_index]
        h_txt = f"{h:.2f}" if h is not None else "not set"
        v_txt = f"{v:.2f}" if v is not None else "not set"
        self._baseline_status.setText(f"H: {h_txt}   V: {v_txt}")

    def _on_roi_drawn(self, camera_id: int, roi_index: int, rect: QRect):
        if camera_id != self.camera_id or roi_index != self.roi_index:
            return

        bbox = self.pipeline.terminal_bbox
        if bbox is not None:
            bx, by, bw, bh = bbox
            from PyQt5.QtCore import QRect as _QR
            term_rect = _QR(bx, by, bw, bh)
            clipped = rect.intersected(term_rect)
            if clipped.width() > 8 and clipped.height() > 8:
                rect = clipped
                self.camera_panel.rois[self.roi_index] = rect
                self.camera_panel.update()
            term_cx = bx + bw / 2.0
            term_cy = by + bh / 2.0
            roi_cx  = rect.x() + rect.width()  / 2.0
            roi_cy  = rect.y() + rect.height() / 2.0
            self.pipeline.set_roi_relative(
                self.roi_index,
                (roi_cx - term_cx, roi_cy - term_cy,
                 float(rect.width()), float(rect.height())),
            )
        else:
            self.pipeline.set_roi_relative(self.roi_index, None)

        crop = self.camera_panel.get_roi_crop(self.roi_index)
        self._preview.update_from_image(crop)

        rel = self.pipeline._roi_relative[self.roi_index]
        if rel is not None:
            rel_cx, rel_cy, w_px, h_px = rel
            self._transform_label.setText(
                f"Offset from template centre: ({rel_cx:+.1f}, {rel_cy:+.1f}) px"
            )
        else:
            self._transform_label.setText("")

        bound_note = " (locked to template)" if bbox is not None else ""
        self._roi_status.setText(f"{rect.width()} \u00d7 {rect.height()} px{bound_note}")
        self._roi_status.setStyleSheet("color: #aaaaaa; font-size: 10px; padding: 2px;")

        self.pipeline.set_roi_defect_params(self.roi_index, self.get_defect_params())

    def _on_param_changed(self, _: int):
        self.pipeline.set_roi_defect_params(self.roi_index, self.get_defect_params())
        # Live-update current preview when any param slider moves
        self._on_update_current_preview()

    def refresh_transform(self):
        """Called by InspectionTab after each Inspect to show the latest match transform."""
        dx, dy, angle = self.pipeline.last_transform
        rel = self.pipeline._roi_relative[self.roi_index]
        if rel is not None:
            rel_cx, rel_cy, w_px, h_px = rel
            self._transform_label.setText(
                f"Offset from template centre: ({rel_cx:+.1f}, {rel_cy:+.1f}) px\n"
                f"Last match \u0394: ({dx:+.1f}, {dy:+.1f}) px  |  \u0394 Rotation: {angle:+.1f}\u00b0"
            )
        # Sync learn status in case reset_reference was called
        learned = self.pipeline.roi_no_wire_learned[self.roi_index]
        if learned:
            self._learn_status.setText("No-wire template: SET ")
            self._learn_status.setStyleSheet("color: #bbbbbb; font-size: 10px; padding: 2px;")
        else:
            self._learn_status.setText("No-wire template: NOT SET")
            self._learn_status.setStyleSheet("color: #888888; font-size: 10px; padding: 2px;")
        self._update_baseline_status()
        # Refresh current preview so baseline lines stay in sync
        self._on_update_current_preview()


# ──────────────────────────────────────────────────────────────────────
# Histogram widget for no-wire template
# ──────────────────────────────────────────────────────────────────────

class HistogramWidget(QWidget):
    """Draws a grayscale histogram of the no-wire template with lower/upper markers.

    Bars inside the selected [lower, upper] range are drawn in green;
    bars outside are drawn in dark grey.
    A cyan vertical line marks *lower* and an orange line marks *upper*.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._hist = None          # normalised float array, shape (256,)
        self._lower: int = 0
        self._upper: int = 255
        self.setMinimumHeight(64)
        self.setMaximumHeight(80)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set_image(self, gray: np.ndarray):
        """Compute and cache the normalised histogram from a grayscale image."""
        if gray is None or gray.size == 0:
            self._hist = None
        else:
            hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten().astype(float)
            mx = hist.max()
            self._hist = hist / mx if mx > 0 else hist
        self.update()

    def set_bounds(self, lower: int, upper: int):
        self._lower = int(lower)
        self._upper = int(upper)
        self.update()

    def clear(self):
        self._hist = None
        self.update()

    def paintEvent(self, event):  # noqa: N802
        painter = QPainter(self)
        w, h = self.width(), self.height()
        bar_area = h - 2

        painter.fillRect(0, 0, w, h, QColor(28, 28, 28))

        if self._hist is not None:
            bar_w = w / 256.0
            for i, val in enumerate(self._hist):
                bh = max(1, int(val * bar_area))
                bx = int(i * bar_w)
                bw = max(1, int((i + 1) * bar_w) - bx)
                color = QColor(75, 170, 90) if self._lower <= i <= self._upper else QColor(60, 60, 60)
                painter.fillRect(bx, h - bh, bw, bh, color)

        # Lower bound marker (cyan)
        lx = max(1, int(self._lower / 255.0 * (w - 1)))
        painter.setPen(QPen(QColor(0, 210, 230), 2))
        painter.drawLine(lx, 0, lx, h)

        # Upper bound marker (orange)
        ux = min(w - 2, int(self._upper / 255.0 * (w - 1)))
        painter.setPen(QPen(QColor(240, 140, 30), 2))
        painter.drawLine(ux, 0, ux, h)

        painter.end()


# ──────────────────────────────────────────────────────────────────────
# ROI preview label (interactive - supports H/V baseline drawing)
# ──────────────────────────────────────────────────────────────────────

class RoiPreviewLabel(QLabel):
    PREVIEW_W = 192
    PREVIEW_H = 108

    # Emits normalized fraction [0,1] within the ROI crop
    baseline_h_set = pyqtSignal(float)   # y fraction to horizontal line
    baseline_v_set = pyqtSignal(float)   # x fraction to vertical line

    def __init__(self, roi_index: int, parent=None):
        super().__init__(parent)
        self.roi_index = roi_index
        self.setFixedSize(self.PREVIEW_W, self.PREVIEW_H)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet(
            "background-color: #111111; border: 1px solid #333333; border-radius: 0px;"
        )
        self._draw_mode: str = None        # 'h', 'v', or None
        self._baseline_h_px: int = None    # pixel y in preview coords
        self._baseline_v_px: int = None    # pixel x in preview coords
        self._set_empty()

    def set_draw_mode(self, mode: str):
        """Activate 'h' or 'v' draw mode; next click sets that baseline."""
        self._draw_mode = mode
        if mode == 'h':
            self.setCursor(Qt.SplitVCursor)
        elif mode == 'v':
            self.setCursor(Qt.SplitHCursor)
        else:
            self.setCursor(Qt.ArrowCursor)

    def clear_baselines(self):
        self._baseline_h_px = None
        self._baseline_v_px = None
        self.update()

    def _set_empty(self):
        self.setPixmap(QPixmap())
        self.setText(f"ROI {self.roi_index + 1} - not set")
        self.setStyleSheet(
            "background-color: #111111; border: 1px dashed #444444;"
            "border-radius: 0px; color: #555555; font-size: 10px;"
        )

    def update_from_image(self, bgr: np.ndarray):
        if bgr is None or bgr.size == 0:
            self._set_empty()
            return
        resized = cv2.resize(bgr, (self.PREVIEW_W, self.PREVIEW_H), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        qimg = QImage(rgb.data, w, h, w * 3, QImage.Format_RGB888)
        self.setPixmap(QPixmap.fromImage(qimg.copy()))
        self.setText("")
        self.setStyleSheet(
            "background-color: #111111; border: 1px solid #444444; border-radius: 0px;"
        )

    # ------------------------------------------------------------------
    # Interactive baseline drawing
    # ------------------------------------------------------------------

    def mousePressEvent(self, event):
        if self._draw_mode == 'h' and event.button() == Qt.LeftButton:
            self._baseline_h_px = max(0, min(self.PREVIEW_H - 1, event.y()))
            frac = self._baseline_h_px / self.PREVIEW_H
            self._draw_mode = None
            self.setCursor(Qt.ArrowCursor)
            self.update()
            self.baseline_h_set.emit(frac)
        elif self._draw_mode == 'v' and event.button() == Qt.LeftButton:
            self._baseline_v_px = max(0, min(self.PREVIEW_W - 1, event.x()))
            frac = self._baseline_v_px / self.PREVIEW_W
            self._draw_mode = None
            self.setCursor(Qt.ArrowCursor)
            self.update()
            self.baseline_v_set.emit(frac)
        else:
            super().mousePressEvent(event)

    def paintEvent(self, event):
        super().paintEvent(event)
        if self._baseline_h_px is None and self._baseline_v_px is None:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, False)
        if self._baseline_h_px is not None:
            pen = QPen(QColor(0, 255, 255), 1)   # cyan - H baseline
            painter.setPen(pen)
            painter.drawLine(0, self._baseline_h_px, self.PREVIEW_W - 1, self._baseline_h_px)
        if self._baseline_v_px is not None:
            pen = QPen(QColor(255, 0, 255), 1)   # magenta - V baseline
            painter.setPen(pen)
            painter.drawLine(self._baseline_v_px, 0, self._baseline_v_px, self.PREVIEW_H - 1)
        painter.end()


# ──────────────────────────────────────────────────────────────────────
# Inspection sub-tab for one camera
# ──────────────────────────────────────────────────────────────────────


class CriteriaTab(QWidget):
    """
    Stand-alone tab for selecting which checks run during Inspection.
    InspectionTab reads this via get_enabled_checks().
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        def _section_label(text, color):
            lbl = QLabel(text)
            lbl.setStyleSheet(f"color: {color}; font-size: 11px; font-weight: bold;")
            return lbl

        # ── ROI wire measurement ──
        roi1_group = QGroupBox("ROI 1 - Wire Measurement")
        r1l = QVBoxLayout(roi1_group)
        r1l.setContentsMargins(10, 10, 10, 8)
        r1l.setSpacing(5)
        r1l.addWidget(_section_label("Wire measurement in ROI 1", "#777777"))
        self.chk_roi1_wire = QCheckBox("Wire Measurement (H + V)")
        self.chk_roi1_wire.setChecked(True)
        r1l.addWidget(self.chk_roi1_wire)
        layout.addWidget(roi1_group)

        roi2_group = QGroupBox("ROI 2 - Wire Measurement")
        r2l = QVBoxLayout(roi2_group)
        r2l.setContentsMargins(10, 10, 10, 8)
        r2l.setSpacing(5)
        r2l.addWidget(_section_label("Wire measurement in ROI 2", "#777777"))
        self.chk_roi2_wire = QCheckBox("Wire Measurement (H + V)")
        self.chk_roi2_wire.setChecked(True)
        r2l.addWidget(self.chk_roi2_wire)
        layout.addWidget(roi2_group)

        layout.addStretch()

    def get_enabled_checks(self) -> dict:
        return {
            "roi": [
                {"wire_measurement": self.chk_roi1_wire.isChecked()},
                {"wire_measurement": self.chk_roi2_wire.isChecked()},
            ],
        }



class InspectionTab(QWidget):
    mode_changed = pyqtSignal(str)

    def _on_mode_changed(self):
        # Switch UI elements based on selected mode
        if self.rb_ccv.isChecked():
            # Show CCV controls, hide AD
            for group in self._roi_groups:
                group.show()
            self._ad_status.hide()
            self.inspect_btn.setText("Inspect")
        else:
            # Hide CCV controls, show AD
            for group in self._roi_groups:
                group.hide()
            self._ad_status.show()
            self.inspect_btn.setText("Run AD Inspection")
        # Optionally, reset overlays/status
        self.on_reset()

    def __init__(self, camera_panel, camera_id: int, pipeline: VisionPipeline,
                 criteria_tab: "CriteriaTab", learn_tab: "LearnTab" = None, roi_tabs: list = None, parent=None):
        super().__init__(parent)
        self.camera_panel = camera_panel
        self.camera_id = camera_id
        self.pipeline = pipeline
        self.criteria_tab = criteria_tab
        self.learn_tab = learn_tab  # Reference to LearnTab for sequence checking
        self._roi_tabs = roi_tabs or []  # RoiTab instances to refresh after inspect

        # Connect ROI signal once
        self.camera_panel.roi_drawn.connect(self._on_roi_drawn)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)


        # ── Mode selector ──
        mode_group = QGroupBox("Inspection Mode")
        mode_layout = QHBoxLayout(mode_group)
        mode_layout.setContentsMargins(8, 8, 8, 8)
        mode_layout.setSpacing(8)
        self.rb_ccv = QRadioButton("CCV (Classical Vision)")
        self.rb_ad = QRadioButton("AD (Anomaly Detection)")
        self.rb_ccv.setChecked(True)
        self.rb_ccv.toggled.connect(self._on_mode_changed)
        self.rb_ad.toggled.connect(self._on_mode_changed)
        mode_layout.addWidget(self.rb_ccv)
        mode_layout.addWidget(self.rb_ad)
        layout.addWidget(mode_group)

        # ── Action buttons ──
        action_group = QGroupBox("Actions")
        action_layout = QVBoxLayout(action_group)
        action_layout.setSpacing(6)

        self.inspect_btn = QPushButton("Inspect")
        self.inspect_btn.setObjectName("inspect_btn")


        self.reset_btn = QPushButton("Reset")
        self.reset_btn.setObjectName("reset_btn")


        for btn in (self.inspect_btn, self.reset_btn):
            btn.setMinimumHeight(34)
            action_layout.addWidget(btn)

        self.inspect_btn.clicked.connect(self.on_inspect)
        self.reset_btn.clicked.connect(self.on_reset)

        layout.addWidget(action_group)


        # ── ROI previews (CCV only) ──
        self._roi_previews = []
        self._roi_groups = []
        for i in range(2):
            group, preview = self._build_roi_group(i)
            self._roi_previews.append(preview)
            self._roi_groups.append(group)
            layout.addWidget(group)

        # ── AD preview/status (AD only) ──
        self._ad_status = QLabel("Ready for AD inspection.")
        self._ad_status.setWordWrap(True)
        self._ad_status.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self._ad_status.setMinimumHeight(48)
        self._ad_status.hide()
        layout.addWidget(self._ad_status)

        # ── Status ──
        self.status_label = QLabel("Ready.")
        self.status_label.setObjectName("status_label")
        self.status_label.setWordWrap(True)
        self.status_label.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.status_label.setMinimumHeight(48)
        layout.addWidget(self.status_label)

        # ── Transform results ──
        transform_group = QGroupBox("Transform Results")
        tg_layout = QVBoxLayout(transform_group)
        tg_layout.setContentsMargins(10, 10, 10, 10)
        tg_layout.setSpacing(4)

        self._template_transform_label = QLabel("-")
        self._template_transform_label.setStyleSheet(
            "color: #aaaaaa; font-size: 10px;"
        )
        self._template_transform_label.setWordWrap(True)
        _tmpl_hdr = QLabel("Template")
        _tmpl_hdr.setStyleSheet("color: #666666; font-size: 10px; font-weight: bold;")
        tg_layout.addWidget(_tmpl_hdr)
        tg_layout.addWidget(self._template_transform_label)

        self._roi_transform_labels = []
        for i in range(2):
            hdr = QLabel(f"ROI {i + 1}")
            hdr.setStyleSheet("color: #666666; font-size: 10px; font-weight: bold;")
            lbl = QLabel("-")
            lbl.setStyleSheet("color: #aaaaaa; font-size: 10px;")
            lbl.setWordWrap(True)
            tg_layout.addWidget(hdr)
            tg_layout.addWidget(lbl)
            self._roi_transform_labels.append(lbl)

        layout.addWidget(transform_group)

        layout.addStretch()

    # ------------------------------------------------------------------
    # ROI preview-only group (no Draw ROI button - that lives in RoiTab)
    # ------------------------------------------------------------------

    def _build_roi_group(self, roi_index: int):
        label_num = roi_index + 1
        group = QGroupBox(f"ROI {label_num} Preview")
        layout = QVBoxLayout(group)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(4)

        preview = RoiPreviewLabel(roi_index)
        layout.addWidget(preview, alignment=Qt.AlignCenter)


        return group, preview

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------

    def _on_roi_drawn(self, camera_id: int, roi_index: int, rect: QRect):
        if camera_id != self.camera_id:
            return
        crop = self.camera_panel.get_roi_crop(roi_index)
        self._roi_previews[roi_index].update_from_image(crop)

    def _get_enabled_checks(self) -> dict:
        return self.criteria_tab.get_enabled_checks()

    def on_inspect(self):
        try:
            self._run_inspect()
        except Exception as exc:
            import traceback
            traceback.print_exc()
            self.status_label.setText(f"Inspection error: {exc}")

    def _run_inspect(self, silent: bool = False):
        if self.rb_ad.isChecked():
            self._run_inspect_ad()
            return
            def _on_mode_changed(self):
                # Switch UI elements based on selected mode
                if self.rb_ccv.isChecked():
                    # Show CCV controls, hide AD
                    for group in self._roi_groups:
                        group.show()
                    self._ad_status.hide()
                    self.inspect_btn.setText("Inspect")
                else:
                    # Hide CCV controls, show AD
                    for group in self._roi_groups:
                        group.hide()
                    self._ad_status.show()
                    self.inspect_btn.setText("Run AD Inspection")
                # Optionally, reset overlays/status
                self.on_reset()
        img = self.camera_panel.original_image
        if img is None:
            if not silent:
                self.status_label.setText(
                    "No image loaded - drop a 640×480 image onto the camera view first."
                )
            return
        # Allow inspect if any single ROI is defined (ROI 1, ROI 2, or both)
        has_rois = (
            any(r is not None for r in self.camera_panel.rois)
            or self.pipeline.has_roi_defined
        )
        if not has_rois:
            if not silent:
                self.status_label.setText(
                    "No ROIs defined - draw a region in the ROI 1 or ROI 2 tab first."
                )
            return
        if not silent:
            self.status_label.setText("Running Inspection pipeline...")
        t0 = time.perf_counter()
        result_img, report, abs_rois = self.pipeline.inspect(
            img, self.camera_panel.rois, self._get_enabled_checks()
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000
        if result_img is not None:
            _draw_inspection_time(result_img, elapsed_ms)
            self.camera_panel.set_overlay(result_img)
            self.mode_changed.emit("inspect")
        # Re-apply projected ROI boxes (abs_rois: (cx, cy, w, h, angle) per slot)
        for i, roi_def in enumerate(abs_rois):
            if roi_def is not None:
                cx, cy, w, h, ang = roi_def
                self.camera_panel.rois[i] = QRect(int(cx - w / 2), int(cy - h / 2), int(w), int(h))
                self.camera_panel.roi_angles[i] = ang
            else:
                self.camera_panel.rois[i] = None
                self.camera_panel.roi_angles[i] = 0.0
        self.camera_panel.update()
        # Refresh ROI previews from the re-projected (rotated) crops
        for i, roi_def in enumerate(abs_rois):
            if roi_def is not None and i < len(self._roi_previews):
                crop = self.camera_panel.get_roi_crop(i)
                self._roi_previews[i].update_from_image(crop)
        if not silent:
            self.status_label.setText(report or "Inspection complete.")
        # Update transform results panel
        dx, dy, angle = self.pipeline.last_transform
        ref = self.pipeline.ref_centre
        if ref is not None:
            self._template_transform_label.setText(
                f"Ref centre: ({ref[0]:.0f}, {ref[1]:.0f}) px\n"
                f"Δ Translation: ({dx:+.1f}, {dy:+.1f}) px\n"
                f"Δ Rotation: {angle:+.1f}°"
            )
        else:
            self._template_transform_label.setText("No template - run Learn first")
        for i, lbl in enumerate(self._roi_transform_labels):
            rel = self.pipeline._roi_relative[i]
            if rel is not None and abs_rois[i] is not None:
                rel_cx, rel_cy, w_px, h_px = rel
                cur_cx, cur_cy, _w, _h, _ang = abs_rois[i]
                lbl.setText(
                    f"Fixed offset: ({rel_cx:+.1f}, {rel_cy:+.1f}) px\n"
                    f"Current centre: ({cur_cx:.0f}, {cur_cy:.0f}) px\n"
                    f"Δ Rotation: {angle:+.1f}°"
                )
            elif rel is not None:
                lbl.setText("ROI defined but not projected (no terminal found)")
            else:
                lbl.setText("-")
        # Refresh transform displays in ROI tabs
        for tab in self._roi_tabs:
            tab.refresh_transform()

    def _run_inspect_ad(self):
        """Run Anomaly Detection inspection."""
        img = self.camera_panel.original_image
        if img is None:
            self.status_label.setText(
                "No image loaded - drop a 640×480 image onto the camera view first."
            )
            return
        self.status_label.setText("Running AD Inspection...")
        t0 = time.perf_counter()
        result_img, report, abs_rois = self.pipeline.inspect_ad(
            img, self.camera_panel.rois
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000
        if result_img is not None:
            _draw_inspection_time(result_img, elapsed_ms)
            self.camera_panel.set_overlay(result_img)
        for i, roi_def in enumerate(abs_rois):
            if roi_def is not None:
                cx, cy, w, h, ang = roi_def
                self.camera_panel.rois[i] = QRect(
                    int(cx - w / 2), int(cy - h / 2), int(w), int(h))
                self.camera_panel.roi_angles[i] = ang
            else:
                self.camera_panel.rois[i] = None
                self.camera_panel.roi_angles[i] = 0.0
        self.camera_panel.update()
        self.status_label.setText(report or "AD Inspection complete.")

    def on_reset(self):
        self.camera_panel.reset_overlay()
        self.mode_changed.emit("none")
        self.status_label.setText("Overlay cleared.")
        self._template_transform_label.setText("-")
        for lbl in self._roi_transform_labels:
            lbl.setText("-")

    def validate_received_image_sequence(self, template_type: str) -> tuple[bool, str]:
        """
        Validate received image against sequence during live inspection.
        Returns (is_valid, message).
        """
        if not self.learn_tab or not self.learn_tab.is_sequence_check_enabled():
            return True, ""
        
        return self.learn_tab.validate_sequence_and_report(template_type)


# ──────────────────────────────────────────────────────────────────────
# AD sub-tabs - background training worker
# ──────────────────────────────────────────────────────────────────────

class _DropBankWidget(QListWidget):
    """QListWidget that accepts multi-file image drops directly onto its gallery area.

    QListWidget uses an internal viewport sub-widget for rendering; OS drag events
    land on the viewport, not the outer frame. We install an event filter on the
    viewport so file drops are intercepted at the right level.
    """

    images_dropped = pyqtSignal(list)   # list[str] of local file paths

    _IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp'}

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.viewport().setAcceptDrops(True)
        self.viewport().installEventFilter(self)

    # ── event filter on viewport ──────────────────────────────────────

    def eventFilter(self, obj, event):
        if obj is self.viewport():
            t = event.type()
            if t == QEvent.DragEnter:
                if self._has_images(event.mimeData()):
                    event.acceptProposedAction()
                else:
                    event.ignore()
                return True
            if t == QEvent.DragMove:
                if self._has_images(event.mimeData()):
                    event.acceptProposedAction()
                else:
                    event.ignore()
                return True
            if t == QEvent.Drop:
                paths = self._image_paths(event.mimeData())
                if paths:
                    event.acceptProposedAction()
                    self.images_dropped.emit(paths)
                else:
                    event.ignore()
                return True
        return super().eventFilter(obj, event)

    # ── helpers ───────────────────────────────────────────────────────

    def _has_images(self, mime) -> bool:
        return mime.hasUrls() and any(
            Path(u.toLocalFile()).suffix.lower() in self._IMAGE_EXTS
            for u in mime.urls() if u.isLocalFile()
        )

    def _image_paths(self, mime) -> list:
        return [
            u.toLocalFile() for u in mime.urls()
            if u.isLocalFile()
            and Path(u.toLocalFile()).suffix.lower() in self._IMAGE_EXTS
        ]


class _ContinuousTrainWorker(QThread):
    """Run EfficientADEngine.train_continuous() off the UI thread."""

    # epoch, accuracy, best_accuracy, best_epoch, overlay_bgr, ok_quality, ng_quality, ok_pass_count
    epoch_done = pyqtSignal(int, float, float, int, object, float, float, int)
    # success, message, best_state_dict, best_accuracy, best_epoch
    finished   = pyqtSignal(bool, str, object, float, int)

    def __init__(self, engine, crops, ng_crops=None, parent=None):
        super().__init__(parent)
        self._engine   = engine
        self._crops    = crops
        self._ng_crops = ng_crops or []
        self._stop     = False

    def request_stop(self) -> None:
        self._stop = True

    def run(self):
        try:
            self._engine.clear_crops()
            for c in self._crops:
                self._engine.add_crop(c)
            best_state, best_acc, best_epoch = self._engine.train_continuous(
                stop_flag=lambda: self._stop,
                epoch_cb=lambda ep, acc, bacc, bep, ov, okq, ngq, okp:
                    self.epoch_done.emit(ep, acc, bacc, bep, ov, okq, ngq, okp),
                ng_crops=self._ng_crops if self._ng_crops else None,
            )
            label = "Separation" if self._ng_crops else "Quality"
            msg = (
                f"Best {label}: {best_acc * 100:.1f}%  @  epoch {best_epoch}  "
                f"[{self._engine.device_name}]"
            )
            self.finished.emit(True, msg, best_state, best_acc, best_epoch)
        except Exception as exc:
            self.finished.emit(False, f"Training error: {exc}", None, 0.0, 0)


# ── Auto-inspect worker ───────────────────────────────────────────────────

class _AutoInspectWorker(QThread):
    """Continuously picks random images from the OK/NG bank and runs predict().

    Selection: 90% from OK bank, 10% from NG bank (when NG images exist).
    Emits one signal per inspection, then sleeps briefly before the next.
    """

    # raw_bgr, overlay_bgr, quality, is_fail, source_label ("OK" | "NG")
    result_ready = pyqtSignal(object, object, float, bool, str)
    finished     = pyqtSignal(int, int, int)   # total, pass_count, fail_count

    _INTERVAL_MS = 250   # pause between inspections (ms)

    def __init__(self, engine, ok_samples, ng_samples, threshold,
                 viz_style: str = "heatmap", parent=None):
        super().__init__(parent)
        self._engine    = engine
        self._ok           = ok_samples        # list of BGR ndarrays
        self._ng           = ng_samples        # list of BGR ndarrays (may be empty)
        self._threshold    = threshold
        self._viz_style    = viz_style
        self._stop         = False
        self._force_source = "normal"   # 'normal' | 'ok' | 'ng'

    def request_stop(self) -> None:
        self._stop = True

    def set_force_source(self, mode: str) -> None:
        """Override image selection: 'normal' = default mix, 'ok' = OK-only, 'ng' = NG-only."""
        self._force_source = mode

    def run(self):
        import time
        total = pass_count = fail_count = 0
        while not self._stop:
            # pick source according to current force mode
            if self._force_source == "ng" and self._ng:
                img   = random.choice(self._ng).copy()
                label = "NG"
            elif self._force_source == "ok" or not (self._ng and random.random() < 0.10):
                img   = random.choice(self._ok).copy()
                label = "OK"
            else:
                img   = random.choice(self._ng).copy()
                label = "NG"
            try:
                t0 = time.perf_counter()
                amap, quality, is_fail = self._engine.predict(img, self._threshold)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                # Build overlay according to selected viz style
                colored = cv2.applyColorMap(amap, cv2.COLORMAP_JET)
                if self._viz_style == "contour":
                    overlay = img.copy()
                else:
                    overlay = cv2.addWeighted(img, 0.55, colored, 0.45, 0)
                if self._viz_style != "heatmap":
                    mark_color = (0, 60, 220) if is_fail else (180, 255, 180)
                    draw_anomaly_regions(overlay, amap, self._viz_style,
                                         color=mark_color)
                # Result badge (top-left)
                badge_color = (0, 60, 220) if is_fail else (0, 180, 60)
                result_text = f"[{label}]  {quality * 100:.1f}%  {'FAIL' if is_fail else 'PASS'}"
                cv2.putText(overlay, result_text, (8, 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, badge_color, 2,
                            cv2.LINE_AA)
                # Inspection time (bottom-right) - reuse shared helper
                _draw_inspection_time(overlay, elapsed_ms)
                total      += 1
                pass_count += 0 if is_fail else 1
                fail_count += 1 if is_fail else 0
                self.result_ready.emit(img, overlay, quality, is_fail, label)
            except Exception:
                pass
            time.sleep(self._INTERVAL_MS / 1000.0)
        self.finished.emit(total, pass_count, fail_count)


# ── Accuracy plot widget ───────────────────────────────────────────────────

class _AccuracyPlot(QWidget):
    """Live accuracy line chart drawn with QPainter."""

    _MAX_POINTS = 500   # keep only the most recent N points for performance

    def __init__(self, parent=None):
        super().__init__(parent)
        self._qualities:      list  = []
        self._best_quality:   float = 0.0   # higher is better
        self._deviation:      float = 0.05
        self.setMinimumHeight(90)
        self.setStyleSheet("background: #121212; border-radius: 4px;")

    def append(self, quality: float, best_quality: float) -> None:
        self._qualities.append(quality)
        if len(self._qualities) > self._MAX_POINTS:
            self._qualities.pop(0)
        self._best_quality = best_quality
        self.update()

    def clear(self) -> None:
        self._qualities.clear()
        self._best_quality = 0.0
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        pad_l, pad_r, pad_t, pad_b = 6, 6, 6, 6

        # Background
        painter.fillRect(0, 0, w, h, QColor("#121212"))

        n = len(self._qualities)
        if n == 0:
            painter.setPen(QColor("#444444"))
            painter.drawText(
                0, 0, w, h, Qt.AlignCenter, "No data yet"
            )
            painter.end()
            return

        plot_w = w - pad_l - pad_r
        plot_h = h - pad_t - pad_b

        def x_pos(i: int) -> float:
            return pad_l + (i / max(n - 1, 1)) * plot_w

        def y_pos(v: float) -> float:
            return h - pad_b - max(0.0, min(1.0, v)) * plot_h

        # Deviation-stop zone (below best × (1 − δ)) - quality dropped too far from best
        stop_line = self._best_quality * (1.0 - self._deviation)
        y_stop = y_pos(stop_line)
        stop_rect_top = int(y_stop)
        stop_rect_h   = int(h - pad_b - y_stop)
        if stop_rect_h > 0:
            painter.fillRect(
                pad_l, stop_rect_top, plot_w, stop_rect_h,
                QColor(100, 20, 20, 80),
            )

        # Best-quality dashed line (higher = better, closer to top)
        if self._best_quality > 0:
            y_best = y_pos(self._best_quality)
            pen = QPen(QColor("#aaaaaa"), 1, Qt.DashLine)
            painter.setPen(pen)
            painter.drawLine(pad_l, int(y_best), w - pad_r, int(y_best))

        # Quality curve
        pen = QPen(QColor("#cccccc"), 1.5)
        painter.setPen(pen)
        for i in range(1, n):
            painter.drawLine(
                int(x_pos(i - 1)), int(y_pos(self._qualities[i - 1])),
                int(x_pos(i)),     int(y_pos(self._qualities[i])),
            )

        painter.end()


# ──────────────────────────────────────────────────────────────────────

class SIADTab(QWidget):
    """Vision student-teacher anomaly detection tab (Vision sub-tab)."""

    _SS_OK  = "color: #dddddd; font-size: 10px; padding: 2px;"
    _SS_BAD = "color: #888888; font-size: 10px; padding: 2px;"
    _SS_MID = "color: #aaaaaa; font-size: 10px; padding: 2px;"

    operator_mode_requested = pyqtSignal()

    def __init__(self, camera_panel, camera_id: int,
                 pipeline: VisionPipeline, learn_tab: "LearnTab" = None, parent=None):
        super().__init__(parent)
        self.camera_panel = camera_panel
        self.camera_id    = camera_id
        self.pipeline     = pipeline
        self.learn_tab    = learn_tab  # Reference to LearnTab for template type checking
        self._samples:    list = []    # OK (good) BGR crops for training
        self._ng_samples: list = []    # NG (defective) BGR crops for validation
        self._worker      = None       # _ContinuousTrainWorker | None
        self._auto_worker = None       # _AutoInspectWorker | None
        self._test_run_busy = False
        self._model_dir = Path(__file__).resolve().parents[1] / "models" / "efficientad"
        self._model_dir.mkdir(parents=True, exist_ok=True)

        # Create engine when torch is available; keep failure details for UI.
        engine_err = _AD_ENGINE_ERR
        if _AD_ENGINE_OK and _EfficientADEngine is not None:
            try:
                self._engine = _EfficientADEngine()
            except Exception as exc:
                self._engine = None
                engine_err = str(exc)
        else:
            self._engine = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)


        if self._engine is None:
            warn_text = (
                "\u26a0  torch / torchvision not installed.\n"
                "Run:  pip install torch torchvision"
            )
            if engine_err:
                warn_text += f"\nDetails: {engine_err}"
            warn = QLabel(
                warn_text
            )
            warn.setStyleSheet("color: #aaaaaa; font-size: 10px; padding: 4px;")
            warn.setWordWrap(True)
            layout.addWidget(warn)

        sep = QFrame(); sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet("color: #333333;")
        layout.addWidget(sep)

        # ── Reference image bank ──
        min_n = _EfficientADEngine.MIN_IMAGES if _AD_ENGINE_OK else 5
        ref_grp = QGroupBox("Good-Image Reference Bank")
        rg = QVBoxLayout(ref_grp)
        rg.setContentsMargins(8, 8, 8, 8); rg.setSpacing(5)
        self._sample_count_lbl = QLabel("Good images: 0")
        self._sample_count_lbl.setStyleSheet("color: #aaaaaa; font-size: 10px;")
        rg.addWidget(self._sample_count_lbl)
        # Thumbnail gallery - one cell per stored reference crop
        self._bank_list = _DropBankWidget()
        self._bank_list.setViewMode(QListWidget.IconMode)
        self._bank_list.setIconSize(QSize(80, 60))
        self._bank_list.setFixedHeight(140)
        self._bank_list.setResizeMode(QListWidget.Adjust)
        self._bank_list.setMovement(QListWidget.Static)
        self._bank_list.setStyleSheet(
            "QListWidget { background: #1a1a1a; border: 1px solid #333333; }"
            "QListWidget::item { color: #aaaaaa; font-size: 9px; }"
        )
        self._bank_list.images_dropped.connect(self._on_ok_bank_drop)
        rg.addWidget(self._bank_list)
        ok_btn_row = QHBoxLayout()
        self._add_ok_btn = QPushButton("Add OK Image")
        self._add_ok_btn.setMinimumHeight(28)
        self._add_ok_btn.setCheckable(True)
        self._add_ok_btn.toggled.connect(self._on_add_ok_toggled)
        self._add_ok_btn.setStyleSheet(
            "QPushButton:checked { background: #ffffff; color: #000000; "
            "font-weight: bold; }"
        )
        self._add_ok_btn.setEnabled(self._engine is not None)
        ok_btn_row.addWidget(self._add_ok_btn)
        imp_ok_btn = QPushButton("Import OK Images")
        imp_ok_btn.setMinimumHeight(28)

        imp_ok_btn.clicked.connect(self._on_import_ok)
        imp_ok_btn.setEnabled(self._engine is not None)
        ok_btn_row.addWidget(imp_ok_btn)
        clr_btn = QPushButton("Clear OK Bank")
        clr_btn.setMinimumHeight(28)
        clr_btn.clicked.connect(self._on_clear_samples)
        clr_btn.setEnabled(self._engine is not None)
        ok_btn_row.addWidget(clr_btn)
        rg.addLayout(ok_btn_row)
        layout.addWidget(ref_grp)

        # ── NG Image Bank ──
        ng_grp = QGroupBox("NG Image Bank  (validation only - not used for training)")
        ngg = QVBoxLayout(ng_grp)
        ngg.setContentsMargins(8, 8, 8, 8); ngg.setSpacing(5)
        self._ng_sample_count_lbl = QLabel("NG images: 0")
        self._ng_sample_count_lbl.setStyleSheet("color: #aaaaaa; font-size: 10px;")
        ngg.addWidget(self._ng_sample_count_lbl)
        self._ng_bank_list = _DropBankWidget()
        self._ng_bank_list.setViewMode(QListWidget.IconMode)
        self._ng_bank_list.setIconSize(QSize(80, 60))
        self._ng_bank_list.setFixedHeight(100)
        self._ng_bank_list.setResizeMode(QListWidget.Adjust)
        self._ng_bank_list.setMovement(QListWidget.Static)
        self._ng_bank_list.setStyleSheet(
            "QListWidget { background: #1e1e1e; border: 1px solid #333333; }"
            "QListWidget::item { color: #aaaaaa; font-size: 9px; }"
        )
        self._ng_bank_list.images_dropped.connect(self._on_ng_bank_drop)
        ngg.addWidget(self._ng_bank_list)
        ng_btn_row = QHBoxLayout()
        add_ng_btn = QPushButton("Add NG Image")
        add_ng_btn.setMinimumHeight(28)
        add_ng_btn.setStyleSheet("color: #aaaaaa;")
        add_ng_btn.clicked.connect(self._on_add_ng_sample)
        add_ng_btn.setEnabled(self._engine is not None)
        ng_btn_row.addWidget(add_ng_btn)
        imp_ng_btn = QPushButton("Import NG Images")
        imp_ng_btn.setMinimumHeight(28)
        imp_ng_btn.setStyleSheet("color: #aaaaaa;")

        imp_ng_btn.clicked.connect(self._on_import_ng)
        imp_ng_btn.setEnabled(self._engine is not None)
        ng_btn_row.addWidget(imp_ng_btn)
        clr_ng_btn = QPushButton("Clear NG Bank")
        clr_ng_btn.setMinimumHeight(28)
        clr_ng_btn.clicked.connect(self._on_clear_ng_samples)
        clr_ng_btn.setEnabled(self._engine is not None)
        ng_btn_row.addWidget(clr_ng_btn)
        ngg.addLayout(ng_btn_row)
        layout.addWidget(ng_grp)

        # ── Training ──
        train_grp = QGroupBox("Training")
        tng = QVBoxLayout(train_grp)
        tng.setContentsMargins(8, 8, 8, 8); tng.setSpacing(5)
        self._epoch_lbl = QLabel("Epoch: -  |  Accuracy: -  |  Best: -")
        self._epoch_lbl.setStyleSheet("color: #aaaaaa; font-size: 10px;")
        tng.addWidget(self._epoch_lbl)
        self._plot = _AccuracyPlot()
        tng.addWidget(self._plot)
        train_btn_row = QHBoxLayout()
        self._train_btn = QPushButton("\u25b6  Train Vision")
        self._train_btn.setMinimumHeight(32)
        self._train_btn.clicked.connect(self._on_train)
        self._train_btn.setEnabled(False)
        train_btn_row.addWidget(self._train_btn)
        self._stop_btn = QPushButton("\u25a0  Early Stop")
        self._stop_btn.setMinimumHeight(32)
        self._stop_btn.setStyleSheet("color: #aaaaaa;")
        self._stop_btn.clicked.connect(self._on_early_stop)
        self._stop_btn.setVisible(False)
        train_btn_row.addWidget(self._stop_btn)
        tng.addLayout(train_btn_row)
        self._train_status = QLabel("Status: not trained")
        self._train_status.setStyleSheet(self._SS_BAD)
        self._train_status.setWordWrap(True)
        tng.addWidget(self._train_status)
        layout.addWidget(train_grp)

        # ── Model persistence ──
        persist_grp = QGroupBox("Model File")
        pg = QVBoxLayout(persist_grp)
        pg.setContentsMargins(8, 8, 8, 8); pg.setSpacing(6)
        self._model_list = QListWidget()
        self._model_list.setMinimumHeight(120)
        self._model_list.setMaximumHeight(200)
        self._model_list.setStyleSheet(
            "QListWidget { background: #1a1a1a; border: 1px solid #333333; }"
            "QListWidget::item { color: #aaaaaa; font-size: 10px; padding: 4px; }"
            "QListWidget::item:hover { background: #2a2a2a; }"
            "QListWidget::item:selected { background: #444444; color: #ffffff; }"
        )
        self._model_list.itemClicked.connect(self._on_model_item_clicked)
        self._model_list.setContextMenuPolicy(Qt.CustomContextMenu)
        self._model_list.customContextMenuRequested.connect(self._on_model_context_menu)
        self._model_list.setEnabled(self._engine is not None)
        pg.addWidget(self._model_list)
        layout.addWidget(persist_grp)
        
        self._selected_model_path = None  # Track currently selected model path

        # ── Inference ──
        infer_grp = QGroupBox("Inspection")
        ig = QVBoxLayout(infer_grp)
        ig.setContentsMargins(8, 8, 8, 8); ig.setSpacing(5)
        self.sl_threshold = LabeledSlider("Threshold", 0, 100, 50)
        ig.addWidget(self.sl_threshold)
        viz_row = QHBoxLayout()
        viz_lbl = QLabel("Anomaly display:")
        viz_lbl.setStyleSheet("color: #bbbbbb; font-size: 10px;")
        viz_row.addWidget(viz_lbl)
        self._viz_combo = QComboBox()
        for label, key in [
            ("Heat map all",            "heatmap_all"),
            ("Heat map NG",             "heatmap_ng"),
            ("Heatmap + Contours",      "heatmap+contour"),
            ("Heatmap + Ellipses",      "heatmap+ellipse"),
            ("Heatmap + Bounding Box",  "heatmap+bbox"),
            ("Contours only",           "contour"),
        ]:
            self._viz_combo.addItem(label, key)
        self._viz_combo.setCurrentIndex(1)
        self._viz_combo.setMinimumHeight(26)
        viz_row.addWidget(self._viz_combo, 1)
        ig.addLayout(viz_row)
        self.run_btn = QPushButton("TEST RUN")
        self.run_btn.setObjectName("inspect_btn")
        self.run_btn.setMinimumHeight(34)
        self.run_btn.setCheckable(True)
        self.run_btn.toggled.connect(self._on_test_run_toggled)
        self.run_btn.setStyleSheet(
            "QPushButton:checked { background: #ffffff; color: #000000; "
            "font-weight: bold; }"
        )
        self.run_btn.setEnabled(False)
        ig.addWidget(self.run_btn)
        self._auto_btn = QPushButton("Auto Inspect")
        self._auto_btn.setMinimumHeight(30)
        self._auto_btn.setCheckable(True)
        self._auto_btn.setStyleSheet(
            "QPushButton:checked { background: #333333; color: #cccccc; "
            "border: 1px solid #666666; }"
        )
        self._auto_btn.clicked.connect(self._on_auto_inspect_toggle)
        self._auto_btn.setEnabled(False)
        ig.addWidget(self._auto_btn)

        self._operator_btn = QPushButton("Operator Mode")
        self._operator_btn.setMinimumHeight(30)
        self._operator_btn.setStyleSheet(
            "QPushButton { background: #1e1e1e; color: #aaaaaa;"
            " border: 1px solid #444444; border-radius: 3px; }"
            "QPushButton:hover { background: #2a2a2a; }"
        )
        self._operator_btn.clicked.connect(self._on_operator_mode)
        self._operator_btn.setEnabled(False)
        ig.addWidget(self._operator_btn)

        layout.addWidget(infer_grp)

        self.status_label = QLabel("Ready.")
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("color: #aaaaaa; font-size: 10px;")
        layout.addWidget(self.status_label)

        layout.addStretch()
        self._refresh_model_list()

        # Show status when image is loaded on this camera's canvas
        camera_panel.image_loaded.connect(self._on_camera_image_loaded)

    # ── helpers ──

    def _refresh_ui(self):
        """Sync button states and labels with current engine state."""
        if self._engine is None:
            return
        n    = len(self._samples)
        n_ng = len(self._ng_samples)
        min_n = self._engine.MIN_IMAGES
        self._sample_count_lbl.setText(f"Good images: {n}")
        self._ng_sample_count_lbl.setText(f"NG images: {n_ng}")
        training = self._worker is not None
        can_train = (n >= min_n) and not training
        self._train_btn.setEnabled(can_train)
        self._train_btn.setVisible(not training)
        self._stop_btn.setVisible(training)
        if self._engine.trained:
            self._train_status.setText(
                f"Trained: {self._engine.n_crops_trained} crops  "
                f"[{self._engine.device_name}]"
            )
            self._train_status.setStyleSheet(self._SS_OK)
            self.run_btn.setEnabled(True)
            can_auto = bool(self._samples) and self._auto_worker is None
            self._auto_btn.setEnabled(can_auto)
            self._operator_btn.setEnabled(True)
        else:
            self._train_status.setText("Status: not trained")
            self._train_status.setStyleSheet(self._SS_BAD)
            self.run_btn.setEnabled(False)
            self._auto_btn.setEnabled(False)
            self._operator_btn.setEnabled(False)

    def _autosave_model_path(self) -> Path:
        """Return a dated+timed model path (YYYY-MM-DD_HH-MM-SS.pt)."""
        return self._model_dir / f"{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.pt"

    def _add_thumbnail(self, crop: np.ndarray) -> None:
        """Append one BGR crop as a thumbnail in the reference bank gallery."""
        th, tw = 60, 80
        resized = cv2.resize(crop, (tw, th), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        qimg = QImage(
            rgb.data.tobytes(), tw, th, rgb.strides[0], QImage.Format_RGB888
        )
        item = QListWidgetItem(
            QIcon(QPixmap.fromImage(qimg)),
            f"#{len(self._samples)}",
        )
        item.setSizeHint(QSize(90, 78))
        self._bank_list.addItem(item)

    def _add_ng_thumbnail(self, crop: np.ndarray) -> None:
        """Append one BGR crop as a thumbnail in the NG bank gallery."""
        th, tw = 60, 80
        resized = cv2.resize(crop, (tw, th), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        qimg = QImage(
            rgb.data.tobytes(), tw, th, rgb.strides[0], QImage.Format_RGB888
        )
        item = QListWidgetItem(
            QIcon(QPixmap.fromImage(qimg)),
            f"NG#{len(self._ng_samples)}",
        )
        item.setSizeHint(QSize(90, 78))
        self._ng_bank_list.addItem(item)

    def _refresh_model_list(self, select_name: str = None):
        """Reload saved EfficientAD models into the list."""
        if not hasattr(self, "_model_list"):
            return
        models = sorted(self._model_dir.glob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
        self._model_list.blockSignals(True)
        self._model_list.clear()
        for p in models:
            item = QListWidgetItem(p.name)
            item.setData(Qt.UserRole, str(p))  # Store full path as user data
            self._model_list.addItem(item)
        self._model_list.blockSignals(False)
        
        # Select the model if specified
        if select_name:
            for i in range(self._model_list.count()):
                if self._model_list.item(i).text() == select_name:
                    self._model_list.setCurrentRow(i)
                    self._selected_model_path = str(self._model_dir / select_name)
                    break

    def recipe_state(self, folder: Path) -> dict:
        state = {"threshold": self.sl_threshold.value(), "viz_style": self._viz_combo.currentData(),
                 "model": None, "ok_images": [], "ng_images": []}
        if self._selected_model_path and Path(self._selected_model_path).exists():
            shutil.copy2(self._selected_model_path, folder / "model.pt")
            state["model"] = "model.pt"
        for key, images in (("ok_images", self._samples), ("ng_images", self._ng_samples)):
            prefix = "ok" if key == "ok_images" else "ng"
            for index, image in enumerate(images):
                filename = f"{prefix}_{index:04d}.png"
                cv2.imwrite(str(folder / filename), image)
                state[key].append(filename)
        return state

    def load_recipe_state(self, state: dict, folder: Path) -> None:
        self._samples = [cv2.imread(str(folder / name)) for name in state.get("ok_images", [])]
        self._ng_samples = [cv2.imread(str(folder / name)) for name in state.get("ng_images", [])]
        self._samples = [image for image in self._samples if image is not None]
        self._ng_samples = [image for image in self._ng_samples if image is not None]
        self._refresh_reference_banks()
        self.sl_threshold._slider.setValue(int(state.get("threshold", self.sl_threshold.value())))
        viz_style = state.get("viz_style")
        if viz_style:
            index = self._viz_combo.findData(viz_style)
            if index >= 0:
                self._viz_combo.setCurrentIndex(index)
        model_name = state.get("model")
        if model_name and (folder / model_name).exists() and self._engine is not None:
            model_path = folder / model_name
            self._engine.load(str(model_path))
            self._selected_model_path = str(model_path)
            self._model_list.blockSignals(True)
            self._model_list.clear()
            model_item = QListWidgetItem(model_path.name)
            model_item.setData(Qt.UserRole, str(model_path))
            self._model_list.addItem(model_item)
            self._model_list.setCurrentItem(model_item)
            self._model_list.blockSignals(False)
        self._refresh_ui()

    def _refresh_reference_banks(self) -> None:
        """Rebuild reference-bank thumbnails after loading persisted images."""
        self._bank_list.clear()
        self._ng_bank_list.clear()
        for image in self._samples:
            self._add_thumbnail(image)
        for image in self._ng_samples:
            self._add_ng_thumbnail(image)

    # ── slots ──

    def _on_camera_image_loaded(self, _camera_id: int):
        """Handle each newly received center-panel camera frame."""
        if self._add_ok_btn.isChecked():
            self._add_current_frame_to_ok_bank()
        if self.run_btn.isChecked():
            self._run_test_inspection()
            return
        if self._add_ok_btn.isChecked():
            return
        self.status_label.setText(
            f"Image loaded on Camera {self.camera_id} \u2014 "
            f"click 'Add OK Image' or 'Add NG Image' to add to bank."
        )

    def _on_add_ok_toggled(self, enabled: bool):
        if enabled:
            self.status_label.setText(
                f"Add OK Image active - waiting for a new Camera {self.camera_id} image..."
            )
        else:
            self.status_label.setText(
                f"Add OK Image stopped. Bank total: {len(self._samples)}."
            )

    def _add_current_frame_to_ok_bank(self):
        """Add the current frame once in response to a new-frame signal."""
        img = self.camera_panel.original_image
        if img is None:
            return
        added = 0
        for r in self.camera_panel.rois:
            if r is None:
                continue
            crop = img[r.y():r.y() + r.height(), r.x():r.x() + r.width()]
            if crop.size > 0:
                self._samples.append(crop.copy())
                self._add_thumbnail(crop)
                added += 1
        if added == 0:
            self._samples.append(img.copy())
            self._add_thumbnail(img)
            added = 1
        self._refresh_ui()
        self.status_label.setText(
            f"Captured {added} OK image(s). Bank total: {len(self._samples)}."
        )

    def _on_add_sample(self):
        img = self.camera_panel.original_image
        if img is None:
            self.status_label.setText(
                f"No image loaded - drop an image onto the Camera {self.camera_id} canvas first."
            )
            return
        rois = self.camera_panel.rois
        added = 0
        for r in rois:
            if r is None:
                continue
            crop = img[r.y():r.y() + r.height(), r.x():r.x() + r.width()]
            if crop.size > 0:
                self._samples.append(crop.copy())
                self._add_thumbnail(crop)
                added += 1
        if added == 0:
            # No ROIs defined - use the full frame
            self._samples.append(img.copy())
            self._add_thumbnail(img)
            added = 1
        self._refresh_ui()
        self.status_label.setText(
            f"Added {added} crop(s). Bank total: {len(self._samples)}.")

    def _on_clear_samples(self):
        self._samples.clear()
        if self._engine is not None:
            self._engine.clear_crops()
        self._bank_list.clear()
        self._refresh_ui()
        self.status_label.setText("OK bank cleared.")

    def _on_add_ng_sample(self):
        img = self.camera_panel.original_image
        if img is None:
            self.status_label.setText(
                f"No image loaded \u2014 drop an image onto the Camera {self.camera_id} canvas first."
            )
            return
        rois = self.camera_panel.rois
        added = 0
        for r in rois:
            if r is None:
                continue
            crop = img[r.y():r.y() + r.height(), r.x():r.x() + r.width()]
            if crop.size > 0:
                self._ng_samples.append(crop.copy())
                self._add_ng_thumbnail(crop)
                added += 1
        if added == 0:
            self._ng_samples.append(img.copy())
            self._add_ng_thumbnail(img)
            added = 1
        self._refresh_ui()
        self.status_label.setText(
            f"Added {added} NG crop(s). NG bank total: {len(self._ng_samples)}.")

    def _on_import_ok(self):
        """Open a file dialog to import multiple OK images."""
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Import OK Images", "",
            "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp)"
        )
        if paths:
            self._on_ok_bank_drop(paths)

    def _on_import_ng(self):
        """Open a file dialog to import multiple NG images."""
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Import NG Images", "",
            "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp)"
        )
        if paths:
            self._on_ng_bank_drop(paths)

    def _on_ok_bank_drop(self, paths: list):
        """Load image files dropped onto the OK bank gallery."""
        rois = self.camera_panel.rois
        loaded = 0
        for path in paths:
            img = cv2.imread(path)
            if img is None:
                continue
            added = False
            for r in rois:
                if r is None:
                    continue
                crop = img[r.y():r.y() + r.height(), r.x():r.x() + r.width()]
                if crop.size > 0:
                    self._samples.append(crop.copy())
                    self._add_thumbnail(crop)
                    added = True
            if not added:
                self._samples.append(img.copy())
                self._add_thumbnail(img)
            loaded += 1
        if loaded:
            self._refresh_ui()
            self.status_label.setText(
                f"Added {loaded} OK image(s) from file.  Bank total: {len(self._samples)}.")

    def _on_ng_bank_drop(self, paths: list):
        """Load image files dropped onto the NG bank gallery."""
        rois = self.camera_panel.rois
        loaded = 0
        for path in paths:
            img = cv2.imread(path)
            if img is None:
                continue
            added = False
            for r in rois:
                if r is None:
                    continue
                crop = img[r.y():r.y() + r.height(), r.x():r.x() + r.width()]
                if crop.size > 0:
                    self._ng_samples.append(crop.copy())
                    self._add_ng_thumbnail(crop)
                    added = True
            if not added:
                self._ng_samples.append(img.copy())
                self._add_ng_thumbnail(img)
            loaded += 1
        if loaded:
            self._refresh_ui()
            self.status_label.setText(
                f"Added {loaded} NG image(s) from file.  Bank total: {len(self._ng_samples)}.")

    def _on_clear_ng_samples(self):
        self._ng_samples.clear()
        self._ng_bank_list.clear()
        self._refresh_ui()
        self.status_label.setText("NG bank cleared.")

    def _on_train(self):
        if self._engine is None or self._worker is not None:
            return
        if self.run_btn.isChecked():
            self.run_btn.setChecked(False)
        # Stop auto-inspect if it's running
        if self._auto_worker is not None:
            self._auto_worker.request_stop()
            self._auto_worker = None
            self._auto_btn.setText("Auto Inspect")
            self._auto_btn.setChecked(False)
        self._plot.clear()
        self._epoch_lbl.setText("Epoch: -  |  Accuracy: -  |  Best: -")
        self._train_status.setText("Training\u2026")
        self._train_status.setStyleSheet(self._SS_MID)
        self._worker = _ContinuousTrainWorker(
            self._engine, list(self._samples),
            ng_crops=list(self._ng_samples) if self._ng_samples else None,
            parent=self
        )
        self._worker.epoch_done.connect(self._on_epoch_done)
        self._worker.finished.connect(self._on_train_finished)
        self._worker.start()
        self._refresh_ui()

    def _on_early_stop(self):
        if self._worker is not None:
            self._worker.request_stop()
            self._stop_btn.setEnabled(False)
            self._train_status.setText("Stopping after this epoch\u2026")
            self._train_status.setStyleSheet(self._SS_MID)

    def _on_epoch_done(
        self,
        epoch: int,
        mean_quality: float,
        best_quality: float,
        best_epoch: int,
        overlay,
        ok_quality: float = 0.0,
        ng_quality: float = 0.0,
        ok_pass_count: int = 0,
    ):
        n_ok = len(self._samples)
        ok_gate = f"  │  OK ≥90%: {ok_pass_count}/{n_ok}"
        if self._ng_samples:
            self._epoch_lbl.setText(
                f"Epoch: {epoch}  |  Sep: {mean_quality * 100:.1f}%"
                f"  (OK: {ok_quality * 100:.1f}%  NG: {ng_quality * 100:.1f}%)"
                f"  |  Best: {best_quality * 100:.1f}% @ ep {best_epoch}"
                f"{ok_gate}"
            )
        else:
            self._epoch_lbl.setText(
                f"Epoch: {epoch}  |  Quality: {mean_quality * 100:.1f}%  |  "
                f"Best: {best_quality * 100:.1f}% @ ep {best_epoch}"
                f"{ok_gate}"
            )
        self._plot.append(mean_quality, best_quality)
        if overlay is not None:
            self.camera_panel.set_overlay(overlay.copy())

    def _on_train_finished(
        self,
        success: bool,
        msg: str,
        best_state,
        best_accuracy: float,
        best_epoch: int,
    ):
        self._worker = None
        self._stop_btn.setEnabled(True)
        status_msg = msg
        if success:
            self._train_status.setText(msg)
            self._train_status.setStyleSheet(self._SS_OK)
            try:
                path = self._autosave_model_path()
                self._engine.save_with_meta(
                    str(path), best_state, best_accuracy, best_epoch
                )
                self._refresh_model_list(select_name=path.name)
                status_msg = f"{msg} | Saved: {path.name}"
            except Exception as exc:
                status_msg = f"{msg} | Save error: {exc}"
        else:
            self._train_status.setText(f"Failed: {msg}")
            self._train_status.setStyleSheet(self._SS_BAD)
        self.status_label.setText(status_msg)
        self._refresh_ui()

    def _on_model_item_clicked(self, item: QListWidgetItem):
        """Handle left-click on a model item to select and load it."""
        if self._engine is None:
            return
        path = item.data(Qt.UserRole)
        if not path:
            return
        try:
            self._engine.load(path)
            self._selected_model_path = path
            self._refresh_ui()
            self.status_label.setText(f"Model selected: {item.text()}")
        except Exception as exc:
            self.status_label.setText(f"Load error: {exc}")

    def _on_model_context_menu(self, position: QPoint):
        """Show context menu for model operations (rename, delete)."""
        item = self._model_list.itemAt(position)
        if not item:
            return
        
        menu = QMenu(self)
        rename_action = QAction("Rename", self)
        delete_action = QAction("Delete", self)
        
        rename_action.triggered.connect(lambda: self._rename_model(item))
        delete_action.triggered.connect(lambda: self._delete_model(item))
        
        menu.addAction(rename_action)
        menu.addAction(delete_action)
        menu.exec_(self._model_list.mapToGlobal(position))

    def _rename_model(self, item: QListWidgetItem):
        """Rename a model file."""
        old_name = item.text()
        old_path = Path(item.data(Qt.UserRole))
        
        # Ask for new name
        new_name, ok = QInputDialog.getText(
            self, "Rename Model", 
            f"Enter new name (without .pt):",
            text=old_name.replace('.pt', '')
        )
        
        if not ok or not new_name:
            return
        
        # Ensure .pt extension
        if not new_name.endswith('.pt'):
            new_name += '.pt'
        
        # Check if name already exists
        new_path = self._model_dir / new_name
        if new_path.exists() and str(new_path) != str(old_path):
            QMessageBox.warning(self, "Error", f"Model '{new_name}' already exists.")
            return
        
        try:
            old_path.rename(new_path)
            
            # If this was the selected model, update the path
            if self._selected_model_path == str(old_path):
                self._selected_model_path = str(new_path)
            
            self._refresh_model_list(select_name=new_name)
            self.status_label.setText(f"Model renamed to: {new_name}")
        except Exception as exc:
            QMessageBox.critical(self, "Rename Error", str(exc))

    def _delete_model(self, item: QListWidgetItem):
        """Delete a model file."""
        model_name = item.text()
        model_path = Path(item.data(Qt.UserRole))
        
        reply = QMessageBox.question(
            self, "Confirm Delete",
            f"Delete model '{model_name}'?",
            QMessageBox.Yes | QMessageBox.No
        )
        
        if reply != QMessageBox.Yes:
            return
        
        try:
            model_path.unlink()
            
            # If this was the selected model, clear selection
            if self._selected_model_path == str(model_path):
                self._selected_model_path = None
                self.status_label.setText("Model deleted. Select another model to continue.")
            else:
                self.status_label.setText(f"Model '{model_name}' deleted.")
            
            self._refresh_model_list()
        except Exception as exc:
            QMessageBox.critical(self, "Delete Error", str(exc))

    # ── Auto Inspect ──────────────────────────────────────────────────────────

    def _on_auto_inspect_toggle(self):
        if self._auto_worker is not None:
            # User pressed Stop
            self._auto_worker.request_stop()
            # Worker will emit finished to _on_auto_inspect_finished
            return
        if self.run_btn.isChecked():
            self.run_btn.setChecked(False)
        if not self._samples:
            self.status_label.setText("Add OK images to the bank before auto inspect.")
            self._auto_btn.setChecked(False)
            return
        self._auto_worker = _AutoInspectWorker(
            self._engine,
            list(self._samples),
            list(self._ng_samples),
            float(self.sl_threshold.value() / 100.0),
            viz_style=self._viz_combo.currentData(),
            parent=self,
        )
        self._auto_worker.result_ready.connect(self._on_auto_inspect_result)
        self._auto_worker.finished.connect(self._on_auto_inspect_finished)
        self._auto_btn.setText("Stop Auto Inspect")
        self._auto_btn.setChecked(True)
        self.run_btn.setEnabled(False)
        self._train_btn.setEnabled(False)
        self.camera_panel.set_fps_visible(False)
        self.status_label.setText("Auto Inspect running\u2026")
        self._auto_worker.start()

    def _on_auto_inspect_result(self, _raw, overlay, quality: float,
                                 is_fail: bool, label: str):
        self.camera_panel.set_overlay(overlay)
        verdict = "FAIL" if is_fail else "PASS"
        self.status_label.setText(
            f"Auto Inspect \u2192 [{label}]  {quality * 100:.1f}%  {verdict}"
        )

    def _on_auto_inspect_finished(self, total: int, pass_count: int, fail_count: int):
        self._auto_worker = None
        self._auto_btn.setText("Auto Inspect")
        self._auto_btn.setChecked(False)
        self.camera_panel.set_fps_visible(True)
        self.status_label.setText(
            f"Auto Inspect stopped.  "
            f"Total: {total}  \u2022  PASS: {pass_count}  \u2022  FAIL: {fail_count}"
        )
        self._refresh_ui()

    def _on_operator_mode(self):
        self.operator_mode_requested.emit()

    def _on_test_run_toggled(self, enabled: bool):
        if enabled:
            self.status_label.setText(
                f"TEST RUN active - waiting for a new Camera {self.camera_id} image..."
            )
        else:
            self.status_label.setText("TEST RUN stopped.")

    def _run_test_inspection(self):
        if self._test_run_busy:
            return
        img = self.camera_panel.original_image
        if img is None:
            self.status_label.setText(
                "TEST RUN active - waiting for a camera image...")
            return
        self._test_run_busy = True
        self.status_label.setText("TEST RUN - running Vision...")
        try:
            # Check if Vision AD should run only on Crimped images
            # Vision AD only runs if Crimped template exists
            if self.learn_tab and not self.learn_tab.has_template_type("Crimped"):
                self.status_label.setText("Vision AD skipped - Crimped template not learned yet.")
                self._test_run_busy = False
                return
            
            t0 = time.perf_counter()
            result_img, report, abs_rois = self.pipeline.inspect_siad(
                img, self.camera_panel.rois,
                engine=self._engine,
                threshold=self.sl_threshold.value() / 100.0,
                viz_style=self._viz_combo.currentData(),
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000
            if result_img is not None:
                _draw_inspection_time(result_img, elapsed_ms)
                self.camera_panel.set_overlay(result_img)
            
            # During received image phase, validate sequence if enabled
            # Note: This is a manual test run, so sequence check doesn't apply here
            # It will be applied during automatic received image inspection
            self.status_label.setText(report or "Vision complete.")
        except Exception as exc:
            self.status_label.setText(f"Vision run error: {exc}")
        finally:
            self._test_run_busy = False

    def get_engine(self):
        return self._engine

    def get_threshold(self) -> float:
        return float(self.sl_threshold.value() / 100.0)


class _BuildBankWorker(QThread):
    """Run AnomalyDINOEngine.build_memory_bank() off the UI thread."""

    finished      = pyqtSignal(bool, str)   # success, message
    status_update = pyqtSignal(str)         # live progress text

    def __init__(self, engine, samples, parent=None):
        super().__init__(parent)
        self._engine  = engine
        self._samples = samples

    def run(self):
        try:
            n = len(self._samples)
            # Step 1 - load / warm up the backbone
            self.status_update.emit("Loading DINOv2 backbone...")
            self._engine._ensure_model()
            dev = self._engine._device
            self.status_update.emit(
                f"Backbone ready on [{dev}].  Extracting features from {n} image(s)..."
            )

            # Step 2 - build the bank (feature extraction + FAISS index)
            self._engine.build_memory_bank(self._samples)

            self.status_update.emit(
                f"Memory bank built - {n} image(s), device [{dev}]."
            )
            self.finished.emit(
                True,
                f"Memory bank ready: {n} image(s)  [{dev}]"
            )
        except Exception as exc:
            self.finished.emit(False, f"Build error: {exc}")


# ──────────────────────────────────────────────────────────────────────

class MIADTab(QWidget):
    """AnomalyDINO - DINOv2 feature-matching anomaly detection tab.

    Builds a kNN FAISS memory bank from good images and uses cosine distance
    of DINOv2 patch features to detect anomalies at inference time.
    """

    operator_mode_requested = pyqtSignal()

    _SS_OK  = "color: #55dd55; font-size: 10px; padding: 2px;"
    _SS_MID = "color: #ddaa33; font-size: 10px; padding: 2px;"
    _SS_BAD = "color: #dd4444; font-size: 10px; padding: 2px;"

    def __init__(self, camera_panel, camera_id: int,
                 pipeline: VisionPipeline, parent=None):
        super().__init__(parent)
        self.camera_panel = camera_panel
        self.camera_id    = camera_id
        self.pipeline     = pipeline

        self._samples:    list = []   # OK BGR crops
        self._ng_samples: list = []   # NG BGR crops
        self._auto_worker = None
        self._build_worker = None
        self._bank_dir    = Path(__file__).resolve().parents[1] / "models" / "anomalydino"
        self._bank_dir.mkdir(parents=True, exist_ok=True)

        # Engine - created on first build (or load)
        if _DINO_ENGINE_OK and _AnomalyDINOEngine is not None:
            self._engine = _AnomalyDINOEngine()
        else:
            self._engine = None

        self._build_ui()
        self._refresh_ui()

        # Listen for new images on the camera canvas
        if hasattr(camera_panel, "image_loaded"):
            camera_panel.image_loaded.connect(self._on_camera_image_loaded)

    # ── UI construction ───────────────────────────────────────────────

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        # ── Availability banner (shown only when deps missing) ───────
        if not _DINO_ENGINE_OK:
            banner = QLabel(
                f"⚠  AnomalyDINO dependencies not available:\n{_DINO_ENGINE_ERR}\n"
                "Install: pip install torch torchvision faiss-cpu scikit-learn"
            )
            banner.setStyleSheet(
                "background:#5a2020; color:#ffaaaa; padding:6px; border-radius:4px;"
                "font-size:10px;"
            )
            banner.setWordWrap(True)
            layout.addWidget(banner)

        # ── Header ──────────────────────────────────────────────────
        hdr = QLabel("AnomalyDINO - DINOv2 Feature-Matching Anomaly Detection")
        hdr.setStyleSheet("font-size: 12px; font-weight: bold; color: #dddddd;")
        layout.addWidget(hdr)

        desc = QLabel(
            "Extracts DINOv2 patch features from good images into a FAISS kNN "
            "memory bank.  At test time, the distance to the nearest memory-bank "
            "feature per patch is used as the per-pixel anomaly score.\n"
            "No epochs - just build the bank and inspect."
        )
        desc.setStyleSheet("color: #888888; font-size: 10px;")
        desc.setWordWrap(True)
        layout.addWidget(desc)

        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet("color: #333333;")
        layout.addWidget(sep)

        # ── Scroll area for the groups ───────────────────────────────
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setStyleSheet("QScrollArea { background: transparent; }")
        inner = QWidget()
        inner.setStyleSheet("background: transparent;")
        vbox  = QVBoxLayout(inner)
        vbox.setContentsMargins(0, 0, 4, 0)
        vbox.setSpacing(8)
        scroll.setWidget(inner)
        layout.addWidget(scroll, 1)

        # ── Good Image Bank ──────────────────────────────────────────
        ok_group = QGroupBox("Good-Image Reference Bank")
        og = QVBoxLayout(ok_group)
        og.setContentsMargins(8, 8, 8, 8)
        og.setSpacing(6)

        self._bank_list = _DropBankWidget(self)
        self._bank_list.images_dropped.connect(self._on_bank_drop)
        self._bank_list.setFixedHeight(96)
        og.addWidget(self._bank_list)

        self._bank_count_lbl = QLabel("OK bank: 0 images")
        self._bank_count_lbl.setStyleSheet("color: #aaaaaa; font-size: 10px;")
        og.addWidget(self._bank_count_lbl)

        ok_btn_row = QHBoxLayout()
        self._add_ok_btn = QPushButton("Add OK Image")
        self._add_ok_btn.setMinimumHeight(26)
        self._add_ok_btn.clicked.connect(self._on_add_sample)
        ok_btn_row.addWidget(self._add_ok_btn)

        self._import_ok_btn = QPushButton("Import OK...")
        self._import_ok_btn.setMinimumHeight(26)
        self._import_ok_btn.clicked.connect(self._on_import_ok_samples)
        ok_btn_row.addWidget(self._import_ok_btn)

        self._clear_ok_btn = QPushButton("Clear OK")
        self._clear_ok_btn.setMinimumHeight(26)
        self._clear_ok_btn.clicked.connect(self._on_clear_samples)
        ok_btn_row.addWidget(self._clear_ok_btn)
        og.addLayout(ok_btn_row)

        vbox.addWidget(ok_group)

        # ── NG Image Bank (for auto-inspect cycling) ─────────────────
        ng_group = QGroupBox("NG Image Bank  (optional - for Auto Inspect)")
        ng = QVBoxLayout(ng_group)
        ng.setContentsMargins(8, 8, 8, 8)
        ng.setSpacing(6)

        self._ng_bank_list = _DropBankWidget(self)
        self._ng_bank_list.images_dropped.connect(self._on_ng_bank_drop)
        self._ng_bank_list.setFixedHeight(80)
        ng.addWidget(self._ng_bank_list)

        self._ng_count_lbl = QLabel("NG bank: 0 images")
        self._ng_count_lbl.setStyleSheet("color: #aaaaaa; font-size: 10px;")
        ng.addWidget(self._ng_count_lbl)

        ng_btn_row = QHBoxLayout()
        self._add_ng_btn = QPushButton("Add NG Image")
        self._add_ng_btn.setMinimumHeight(26)
        self._add_ng_btn.clicked.connect(self._on_add_ng_sample)
        ng_btn_row.addWidget(self._add_ng_btn)

        self._import_ng_btn = QPushButton("Import NG...")
        self._import_ng_btn.setMinimumHeight(26)
        self._import_ng_btn.clicked.connect(self._on_import_ng_samples)
        ng_btn_row.addWidget(self._import_ng_btn)

        self._clear_ng_btn = QPushButton("Clear NG")
        self._clear_ng_btn.setMinimumHeight(26)
        self._clear_ng_btn.clicked.connect(self._on_clear_ng_samples)
        ng_btn_row.addWidget(self._clear_ng_btn)
        ng.addLayout(ng_btn_row)

        vbox.addWidget(ng_group)

        # ── Memory Bank Builder ───────────────────────────────────────
        mb_group = QGroupBox("Memory Bank")
        mb = QVBoxLayout(mb_group)
        mb.setContentsMargins(8, 8, 8, 8)
        mb.setSpacing(6)

        bb_row = QHBoxLayout()
        bb_lbl = QLabel("Backbone:")
        bb_lbl.setStyleSheet("color: #bbbbbb; font-size: 10px;")
        bb_row.addWidget(bb_lbl)
        self._backbone_combo = QComboBox()
        if _AnomalyDINOEngine is not None:
            for name in _AnomalyDINOEngine.BACKBONE_OPTIONS:
                self._backbone_combo.addItem(name)
        self._backbone_combo.setCurrentIndex(0)
        self._backbone_combo.currentIndexChanged.connect(self._on_backbone_changed)
        bb_row.addWidget(self._backbone_combo, 1)
        mb.addLayout(bb_row)

        res_row = QHBoxLayout()
        res_lbl = QLabel("Resolution:")
        res_lbl.setStyleSheet("color: #bbbbbb; font-size: 10px;")
        res_row.addWidget(res_lbl)
        self._resolution_combo = QComboBox()
        for res, hint in [(112, "112 - fastest"), (224, "224 - balanced"),
                          (336, "336 - accurate"), (448, "448 - best")]:
            self._resolution_combo.addItem(hint, res)
        self._resolution_combo.setCurrentIndex(1)   # 224 default
        self._resolution_combo.currentIndexChanged.connect(self._on_resolution_changed)
        res_row.addWidget(self._resolution_combo, 1)
        mb.addLayout(res_row)

        self._build_btn = QPushButton("Build Memory Bank")
        self._build_btn.setMinimumHeight(30)
        self._build_btn.setObjectName("build_bank_btn")
        self._build_btn.clicked.connect(self._on_build_bank)
        mb.addWidget(self._build_btn)

        self._build_status = QLabel("Bank: not built")
        self._build_status.setStyleSheet(self._SS_MID)
        mb.addWidget(self._build_status)

        vbox.addWidget(mb_group)

        # ── Bank File ─────────────────────────────────────────────────
        file_group = QGroupBox("Bank File")
        fg = QVBoxLayout(file_group)
        fg.setContentsMargins(8, 8, 8, 8)
        fg.setSpacing(6)

        self._bank_combo = QComboBox()
        self._bank_combo.addItem("Select saved bank...", None)
        self._bank_combo.currentIndexChanged.connect(self._on_bank_selected)
        fg.addWidget(self._bank_combo)

        bank_file_row = QHBoxLayout()
        self._save_bank_btn = QPushButton("Save Bank")
        self._save_bank_btn.setMinimumHeight(26)
        self._save_bank_btn.clicked.connect(self._on_save_bank)
        bank_file_row.addWidget(self._save_bank_btn)

        self._load_bank_btn = QPushButton("Load Bank...")
        self._load_bank_btn.setMinimumHeight(26)
        self._load_bank_btn.clicked.connect(self._on_load_bank)
        bank_file_row.addWidget(self._load_bank_btn)
        fg.addLayout(bank_file_row)

        self._refresh_bank_list()
        vbox.addWidget(file_group)

        # ── Inspection ────────────────────────────────────────────────
        insp_group = QGroupBox("Inspection")
        ig = QVBoxLayout(insp_group)
        ig.setContentsMargins(8, 8, 8, 8)
        ig.setSpacing(6)

        self.sl_threshold = LabeledSlider("Threshold", 0, 100, 50)
        ig.addWidget(self.sl_threshold)

        viz_row = QHBoxLayout()
        viz_lbl = QLabel("Anomaly display:")
        viz_lbl.setStyleSheet("color: #bbbbbb; font-size: 10px;")
        viz_row.addWidget(viz_lbl)
        self._viz_combo = QComboBox()
        for label, key in [
            ("Heatmap only",           "heatmap"),
            ("Heatmap + Contours",     "heatmap+contour"),
            ("Heatmap + Ellipses",     "heatmap+ellipse"),
            ("Heatmap + Bounding Box", "heatmap+bbox"),
            ("Contours only",          "contour"),
        ]:
            self._viz_combo.addItem(label, key)
        self._viz_combo.setCurrentIndex(0)
        self._viz_combo.setMinimumHeight(26)
        viz_row.addWidget(self._viz_combo, 1)
        ig.addLayout(viz_row)

        self.run_btn = QPushButton("Run AnomalyDINO")
        self.run_btn.setObjectName("inspect_btn")
        self.run_btn.setMinimumHeight(30)
        self.run_btn.clicked.connect(self._on_run)
        ig.addWidget(self.run_btn)

        self._auto_btn = QPushButton("Auto Inspect")
        self._auto_btn.setMinimumHeight(28)
        self._auto_btn.setCheckable(True)
        self._auto_btn.clicked.connect(self._on_auto_inspect_toggle)
        ig.addWidget(self._auto_btn)

        vbox.addWidget(insp_group)
        vbox.addStretch()

        # ── Operator Mode ─────────────────────────────────────────────
        self._op_btn = QPushButton("Operator Mode")
        self._op_btn.setMinimumHeight(32)
        self._op_btn.clicked.connect(self._on_operator_mode)
        layout.addWidget(self._op_btn)

        # ── Status label ──────────────────────────────────────────────
        self.status_label = QLabel("Ready.")
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("color: #aaaaaa; font-size: 10px;")
        layout.addWidget(self.status_label)

    # ── Thumbnail helpers ─────────────────────────────────────────────

    def _add_thumbnail(self, crop: np.ndarray) -> None:
        th, tw = 60, 80
        resized = cv2.resize(crop, (tw, th), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        qimg = QImage(
            rgb.data.tobytes(), tw, th, rgb.strides[0], QImage.Format_RGB888
        )
        item = QListWidgetItem(
            QIcon(QPixmap.fromImage(qimg)),
            f"#{len(self._samples)}",
        )
        item.setSizeHint(QSize(90, 78))
        self._bank_list.addItem(item)

    def _add_ng_thumbnail(self, crop: np.ndarray) -> None:
        th, tw = 60, 80
        resized = cv2.resize(crop, (tw, th), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        qimg = QImage(
            rgb.data.tobytes(), tw, th, rgb.strides[0], QImage.Format_RGB888
        )
        item = QListWidgetItem(
            QIcon(QPixmap.fromImage(qimg)),
            f"NG#{len(self._ng_samples)}",
        )
        item.setSizeHint(QSize(90, 78))
        self._ng_bank_list.addItem(item)

    # ── UI state refresh ──────────────────────────────────────────────

    def _refresh_ui(self):
        has_ok     = len(self._samples) > 0
        is_trained = self._engine is not None and getattr(self._engine, "trained", False)
        is_running = self._auto_worker is not None
        is_building = self._build_worker is not None
        dino_ok    = _DINO_ENGINE_OK and self._engine is not None

        self._build_btn.setEnabled(dino_ok and has_ok and not is_running and not is_building)
        self.run_btn.setEnabled(is_trained and not is_running and not is_building)
        self._auto_btn.setEnabled((has_ok and not is_running or is_running) and not is_building)
        self._save_bank_btn.setEnabled(is_trained and not is_building)
        self._bank_count_lbl.setText(f"OK bank: {len(self._samples)} images")
        self._ng_count_lbl.setText(f"NG bank: {len(self._ng_samples)} images")
        if is_trained:
            self._build_status.setText("Bank: ready")
            self._build_status.setStyleSheet(self._SS_OK)
        elif dino_ok:
            self._build_status.setText("Bank: not built - add images and press Build")
            self._build_status.setStyleSheet(self._SS_MID)
        else:
            self._build_status.setText("Bank: AnomalyDINO not available")
            self._build_status.setStyleSheet(self._SS_BAD)

    def _refresh_bank_list(self, select_name: str = None):
        """Reload saved AnomalyDINO bank directories into the combo."""
        banks = sorted(
            [p for p in self._bank_dir.iterdir() if p.is_dir()],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        self._bank_combo.blockSignals(True)
        self._bank_combo.clear()
        self._bank_combo.addItem("Select saved bank...", None)
        for p in banks:
            self._bank_combo.addItem(p.name, str(p))
        self._bank_combo.blockSignals(False)
        if select_name:
            idx = self._bank_combo.findText(select_name)
            if idx >= 0:
                self._bank_combo.setCurrentIndex(idx)

    # ── OK bank slots ─────────────────────────────────────────────────

    def _on_camera_image_loaded(self, _camera_id: int):
        self.status_label.setText(
            f"Image loaded on Camera {self.camera_id} - "
            "click 'Add OK Image' or 'Add NG Image' to add to bank."
        )

    def _on_add_sample(self):
        img = self.camera_panel.original_image
        if img is None:
            self.status_label.setText(
                f"No image loaded - drop an image onto the Camera {self.camera_id} canvas first."
            )
            return
        rois = self.camera_panel.rois
        added = False
        for r in rois:
            if r is None:
                continue
            crop = img[r.y():r.y() + r.height(), r.x():r.x() + r.width()]
            if crop.size > 0:
                self._samples.append(crop.copy())
                self._add_thumbnail(crop)
                added = True
        if not added:
            self._samples.append(img.copy())
            self._add_thumbnail(img)
        self._refresh_ui()
        self.status_label.setText(
            f"Added image #{len(self._samples)} to OK bank."
        )

    def _on_import_ok_samples(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Import Good Images", "",
            "Images (*.png *.jpg *.jpeg *.bmp *.tiff *.tif)"
        )
        rois = self.camera_panel.rois
        loaded = 0
        for path in paths:
            img = cv2.imread(path)
            if img is None:
                continue
            added = False
            for r in rois:
                if r is None:
                    continue
                crop = img[r.y():r.y() + r.height(), r.x():r.x() + r.width()]
                if crop.size > 0:
                    self._samples.append(crop.copy())
                    self._add_thumbnail(crop)
                    added = True
            if not added:
                self._samples.append(img.copy())
                self._add_thumbnail(img)
            loaded += 1
        if loaded:
            self._refresh_ui()
            self.status_label.setText(
                f"Added {loaded} OK image(s).  Bank total: {len(self._samples)}."
            )

    def _on_clear_samples(self):
        self._samples.clear()
        self._bank_list.clear()
        if self._engine is not None:
            self._engine.trained = False
        self._refresh_ui()
        self.status_label.setText("OK bank cleared.  Memory bank reset.")

    def _on_bank_drop(self, paths: list):
        rois = self.camera_panel.rois
        loaded = 0
        for path in paths:
            img = cv2.imread(path)
            if img is None:
                continue
            added = False
            for r in rois:
                if r is None:
                    continue
                crop = img[r.y():r.y() + r.height(), r.x():r.x() + r.width()]
                if crop.size > 0:
                    self._samples.append(crop.copy())
                    self._add_thumbnail(crop)
                    added = True
            if not added:
                self._samples.append(img.copy())
                self._add_thumbnail(img)
            loaded += 1
        if loaded:
            self._refresh_ui()
            self.status_label.setText(
                f"Added {loaded} OK image(s).  Bank total: {len(self._samples)}."
            )

    # ── NG bank slots ─────────────────────────────────────────────────

    def _on_add_ng_sample(self):
        img = self.camera_panel.original_image
        if img is None:
            self.status_label.setText(
                f"No image loaded - drop an image onto the Camera {self.camera_id} canvas first."
            )
            return
        rois = self.camera_panel.rois
        added = False
        for r in rois:
            if r is None:
                continue
            crop = img[r.y():r.y() + r.height(), r.x():r.x() + r.width()]
            if crop.size > 0:
                self._ng_samples.append(crop.copy())
                self._add_ng_thumbnail(crop)
                added = True
        if not added:
            self._ng_samples.append(img.copy())
            self._add_ng_thumbnail(img)
        self._refresh_ui()
        self.status_label.setText(
            f"Added image #{len(self._ng_samples)} to NG bank."
        )

    def _on_import_ng_samples(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Import NG Images", "",
            "Images (*.png *.jpg *.jpeg *.bmp *.tiff *.tif)"
        )
        rois = self.camera_panel.rois
        loaded = 0
        for path in paths:
            img = cv2.imread(path)
            if img is None:
                continue
            added = False
            for r in rois:
                if r is None:
                    continue
                crop = img[r.y():r.y() + r.height(), r.x():r.x() + r.width()]
                if crop.size > 0:
                    self._ng_samples.append(crop.copy())
                    self._add_ng_thumbnail(crop)
                    added = True
            if not added:
                self._ng_samples.append(img.copy())
                self._add_ng_thumbnail(img)
            loaded += 1
        if loaded:
            self._refresh_ui()
            self.status_label.setText(
                f"Added {loaded} NG image(s).  Bank total: {len(self._ng_samples)}."
            )

    def _on_clear_ng_samples(self):
        self._ng_samples.clear()
        self._ng_bank_list.clear()
        self._refresh_ui()
        self.status_label.setText("NG bank cleared.")

    def _on_ng_bank_drop(self, paths: list):
        rois = self.camera_panel.rois
        loaded = 0
        for path in paths:
            img = cv2.imread(path)
            if img is None:
                continue
            added = False
            for r in rois:
                if r is None:
                    continue
                crop = img[r.y():r.y() + r.height(), r.x():r.x() + r.width()]
                if crop.size > 0:
                    self._ng_samples.append(crop.copy())
                    self._add_ng_thumbnail(crop)
                    added = True
            if not added:
                self._ng_samples.append(img.copy())
                self._add_ng_thumbnail(img)
            loaded += 1
        if loaded:
            self._refresh_ui()
            self.status_label.setText(
                f"Added {loaded} NG image(s).  Bank total: {len(self._ng_samples)}."
            )

    # ── Memory bank build ─────────────────────────────────────────────

    def _current_resolution(self) -> int:
        return int(self._resolution_combo.currentData() or 224)

    def _on_backbone_changed(self, index: int):
        """Reset the engine when the user selects a different backbone."""
        if self._engine is None:
            return
        new_name = self._backbone_combo.itemText(index)
        res = self._current_resolution()
        if new_name and (new_name != getattr(self._engine, "_model_name", "")
                         or res != getattr(self._engine, "_resolution", 224)):
            self._engine = _AnomalyDINOEngine(model_name=new_name, resolution=res)
            self._refresh_ui()
            self.status_label.setText(
                f"Backbone: {new_name}  res: {res}px - rebuild the memory bank."
            )

    def _on_resolution_changed(self, _index: int):
        """Reset the engine when resolution changes."""
        if self._engine is None:
            return
        res = self._current_resolution()
        name = self._backbone_combo.currentText()
        if res != getattr(self._engine, "_resolution", 224):
            self._engine = _AnomalyDINOEngine(model_name=name, resolution=res)
            self._refresh_ui()
            self.status_label.setText(
                f"Resolution set to {res}px - rebuild the memory bank."
            )

    def _on_build_bank(self):
        if not self._samples:
            self.status_label.setText("Add at least one OK image before building.")
            return
        if self._engine is None:
            self.status_label.setText("AnomalyDINO not available - check dependencies.")
            return
        if self._build_worker is not None:
            return   # already building
        self._build_btn.setEnabled(False)
        self._build_btn.setText("Building...")
        self._build_status.setText("Building memory bank...")
        self._build_status.setStyleSheet(self._SS_MID)
        self.status_label.setText("Extracting DINOv2 features - please wait...")
        self._build_worker = _BuildBankWorker(self._engine, list(self._samples), parent=self)
        self._build_worker.status_update.connect(self.status_label.setText)
        self._build_worker.finished.connect(self._on_build_finished)
        self._build_worker.start()

    def _on_build_finished(self, success: bool, msg: str):
        self._build_worker = None
        self._build_btn.setText("Build Memory Bank")
        if success:
            self._build_status.setText(f"Bank: ready  ({len(self._samples)} image(s))")
            self._build_status.setStyleSheet(self._SS_OK)
        else:
            self._build_status.setText(f"Build failed")
            self._build_status.setStyleSheet(self._SS_BAD)
        self.status_label.setText(msg)
        self._refresh_ui()

    # ── Save / load ───────────────────────────────────────────────────

    def _on_save_bank(self):
        if self._engine is None or not getattr(self._engine, "trained", False):
            self.status_label.setText("No trained memory bank to save.")
            return
        name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        path = self._bank_dir / name
        try:
            self._engine.save(path)
            self._refresh_bank_list(select_name=name)
            self.status_label.setText(f"Bank saved: {name}")
        except Exception as exc:
            self.status_label.setText(f"Save error: {exc}")

    def _sync_combos_from_engine(self):
        """Update backbone and resolution combos to match the loaded engine."""
        idx = self._backbone_combo.findText(self._engine._model_name)
        if idx >= 0:
            self._backbone_combo.blockSignals(True)
            self._backbone_combo.setCurrentIndex(idx)
            self._backbone_combo.blockSignals(False)
        # find closest resolution
        res = getattr(self._engine, "_resolution", 224)
        for i in range(self._resolution_combo.count()):
            if self._resolution_combo.itemData(i) == res:
                self._resolution_combo.blockSignals(True)
                self._resolution_combo.setCurrentIndex(i)
                self._resolution_combo.blockSignals(False)
                break

    def _on_load_bank(self):
        if self._engine is None:
            self.status_label.setText("AnomalyDINO not available.")
            return
        path = QFileDialog.getExistingDirectory(
            self, "Select Bank Directory", str(self._bank_dir)
        )
        if not path:
            return
        try:
            self._engine.load(path)
            name = Path(path).name
            self._sync_combos_from_engine()
            self._refresh_bank_list(select_name=name)
            self._refresh_ui()
            self.status_label.setText(f"Bank loaded: {name}")
        except Exception as exc:
            self.status_label.setText(f"Load error: {exc}")

    def _on_bank_selected(self, index: int):
        if self._engine is None:
            return
        path = self._bank_combo.itemData(index)
        if not path:
            return
        try:
            self._engine.load(path)
            self._sync_combos_from_engine()
            self._refresh_ui()
            self.status_label.setText(f"Bank loaded: {Path(path).name}")
        except Exception as exc:
            self.status_label.setText(f"Load error: {exc}")

    # ── Auto Inspect ──────────────────────────────────────────────────

    def _on_auto_inspect_toggle(self):
        if self._auto_worker is not None:
            self._auto_worker.request_stop()
            return
        if not self._samples:
            self.status_label.setText("Add OK images before starting Auto Inspect.")
            self._auto_btn.setChecked(False)
            return
        self._auto_worker = _AutoInspectWorker(
            self._engine,
            list(self._samples),
            list(self._ng_samples),
            float(self.sl_threshold.value() / 100.0),
            viz_style=self._viz_combo.currentData(),
            parent=self,
        )
        self._auto_worker.result_ready.connect(self._on_auto_inspect_result)
        self._auto_worker.finished.connect(self._on_auto_inspect_finished)
        self._auto_btn.setText("Stop Auto Inspect")
        self._auto_btn.setChecked(True)
        self.run_btn.setEnabled(False)
        self._build_btn.setEnabled(False)
        self.camera_panel.set_fps_visible(False)
        self.status_label.setText("Auto Inspect running...")
        self._auto_worker.start()

    def _on_auto_inspect_result(self, _raw, overlay, quality: float,
                                 is_fail: bool, label: str):
        self.camera_panel.set_overlay(overlay)
        verdict = "FAIL" if is_fail else "PASS"
        self.status_label.setText(
            f"Auto Inspect to [{label}]  {quality * 100:.1f}%  {verdict}"
        )

    def _on_auto_inspect_finished(self, total: int, pass_count: int, fail_count: int):
        self._auto_worker = None
        self._auto_btn.setText("Auto Inspect")
        self._auto_btn.setChecked(False)
        self.camera_panel.set_fps_visible(True)
        self.status_label.setText(
            f"Auto Inspect stopped.  "
            f"Total: {total}  •  PASS: {pass_count}  •  FAIL: {fail_count}"
        )
        self._refresh_ui()

    # ── Run / Operator mode ───────────────────────────────────────────

    def _on_run(self):
        img = self.camera_panel.original_image
        if img is None:
            self.status_label.setText(
                "No image loaded - drop an image onto the camera view first."
            )
            return
        self.status_label.setText("Running AnomalyDINO...")
        try:
            t0 = time.perf_counter()
            result_img, report, abs_rois = self.pipeline.inspect_anomalydino(
                img, self.camera_panel.rois,
                engine=self._engine,
                threshold=self.sl_threshold.value() / 100.0,
                viz_style=self._viz_combo.currentData(),
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000
            if result_img is not None:
                _draw_inspection_time(result_img, elapsed_ms)
                self.camera_panel.set_overlay(result_img)
            self.status_label.setText(report or "AnomalyDINO complete.")
        except Exception as exc:
            self.status_label.setText(f"AnomalyDINO run error: {exc}")

    def _on_operator_mode(self):
        self.operator_mode_requested.emit()

    # ── Public API ────────────────────────────────────────────────────

    def get_engine(self):
        return self._engine

    def get_threshold(self) -> float:
        return float(self.sl_threshold.value() / 100.0)


# ──────────────────────────────────────────────────────────────────────

class CameraTab(QWidget):
    def __init__(self, camera_panel, camera_id: int, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        # One shared pipeline - Learn params and ROI defect params persist
        self.pipeline = VisionPipeline()
        self._learn_live_enabled = False
        self._inspect_live_enabled = False

        sub_tabs = QTabWidget()

        def _wrap(widget):
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            scroll.setWidget(widget)
            return scroll

        # ── ROI 1 and ROI 2 sub-tabs (created before Inspection so their
        #    roi_drawn handlers fire first and clip the rect) ──
        roi1 = RoiTab(camera_panel, camera_id, roi_index=0, pipeline=self.pipeline)
        roi2 = RoiTab(camera_panel, camera_id, roi_index=1, pipeline=self.pipeline)

        # ── Criteria sub-tab (created before Inspection so it can be passed in) ──
        self.criteria = CriteriaTab()

        # ── Learn tab (created before Inspection so it can be passed in) ──
        self.learn_tab = LearnTab(camera_panel, camera_id, self.pipeline)

        # ── Inspection ──
        self.inspection_tab = InspectionTab(camera_panel, camera_id, self.pipeline, self.criteria,
                                            learn_tab=self.learn_tab, roi_tabs=[roi1, roi2])
        # Learn and Vision now form one pipeline: Learn gates frames before Vision.
        sub_tabs.addTab(_wrap(self.learn_tab), "Learn")
        self.siad_tab = SIADTab(camera_panel, camera_id, self.pipeline, learn_tab=self.learn_tab)
        sub_tabs.addTab(_wrap(self.siad_tab), "Vision")

        self.learn_tab.mode_changed.connect(self._on_learn_mode_changed)
        self.inspection_tab.mode_changed.connect(self._on_inspect_mode_changed)

        layout.addWidget(sub_tabs)

    def _on_learn_mode_changed(self, mode: str):
        # Learn saves a fixed template; incoming frames must not replace it.
        self._learn_live_enabled = False

    def _on_inspect_mode_changed(self, mode: str):
        self._inspect_live_enabled = mode == "inspect"

    def process_live_frame(self):
        if self._inspect_live_enabled:
            self.inspection_tab._run_inspect(silent=True)

    def get_siad_engine(self):
        return self.siad_tab.get_engine()

    def get_siad_threshold(self) -> float:
        return self.siad_tab.get_threshold()


# ──────────────────────────────────────────────────────────────────────
# Dual-camera inspection tab
# ──────────────────────────────────────────────────────────────────────

class DualInspectionTab(QWidget):
    mode_changed = pyqtSignal(str)

    """
    Top-level Inspection tab - runs vision on both cameras simultaneously
    and shows ROI previews for both.
    """

    def __init__(self,
                 cam1_panel, pipeline1: VisionPipeline, criteria1: CriteriaTab,
                 cam2_panel, pipeline2: VisionPipeline, criteria2: CriteriaTab,
                 trigger_getters=None,
                 dark_trigger_getters=None,
                 light_value_setters=None,
                 siad_engine_getters=None,
                 siad_threshold_getters=None,
                 parent=None):
        super().__init__(parent)
        self._cams = [
            (cam1_panel, pipeline1, criteria1),
            (cam2_panel, pipeline2, criteria2),
        ]
        self._trigger_getters = trigger_getters or [lambda: 128, lambda: 128]
        self._dark_trigger_getters = dark_trigger_getters or [lambda: 64, lambda: 64]
        self._light_value_setters = light_value_setters or [lambda _v: None, lambda _v: None]
        self._siad_engine_getters = siad_engine_getters or [lambda: None, lambda: None]
        self._siad_threshold_getters = siad_threshold_getters or [lambda: 0.5, lambda: 0.5]
        self._auto_enabled = False
        self._trigger_armed = [True, True]

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)


        # ── Mode selector ──
        mode_group = QGroupBox("Inspection Mode")
        mode_layout = QHBoxLayout(mode_group)
        mode_layout.setContentsMargins(8, 8, 8, 8)
        mode_layout.setSpacing(8)
        self.rb_ccv = QRadioButton("CCV (Classical Vision)")
        self.rb_ad = QRadioButton("AD (Anomaly Detection)")
        self.rb_ccv.setChecked(True)
        self.rb_ccv.toggled.connect(self._on_mode_changed)
        self.rb_ad.toggled.connect(self._on_mode_changed)
        mode_layout.addWidget(self.rb_ccv)
        mode_layout.addWidget(self.rb_ad)
        layout.addWidget(mode_group)

        camera_sel_group = QGroupBox("Camera Participation")
        camera_sel_layout = QVBoxLayout(camera_sel_group)
        camera_sel_layout.setContentsMargins(8, 8, 8, 8)
        camera_sel_layout.setSpacing(6)
        self.sl_use_cam1 = LabeledSlider("Use Camera 1", 0, 1, 1)

        self.sl_use_cam2 = LabeledSlider("Use Camera 2", 0, 1, 1)

        camera_sel_layout.addWidget(self.sl_use_cam1)
        camera_sel_layout.addWidget(self.sl_use_cam2)
        layout.addWidget(camera_sel_group)

        # ── Action buttons ──
        action_group = QGroupBox("Actions")
        action_layout = QHBoxLayout(action_group)
        action_layout.setSpacing(8)

        self.inspect_btn = QPushButton("Inspect All")
        self.inspect_btn.setObjectName("inspect_btn")
        self.inspect_btn.setMinimumHeight(34)


        self.auto_btn = QPushButton("Auto Inspect")
        self.auto_btn.setObjectName("auto_inspect_btn")
        self.auto_btn.setMinimumHeight(34)


        self.reset_btn = QPushButton("Reset All")
        self.reset_btn.setObjectName("reset_btn")
        self.reset_btn.setMinimumHeight(34)


        action_layout.addWidget(self.inspect_btn)
        action_layout.addWidget(self.auto_btn)
        action_layout.addWidget(self.reset_btn)
        layout.addWidget(action_group)

        # ── ROI previews per camera ──
        self._camera_roi_groups = []
        self._roi_previews = [[], []]   # [cam_idx][roi_idx]
        for cam_idx, (cam_panel, _, _) in enumerate(self._cams):
            cam_num = cam_idx + 1
            cam_group = QGroupBox(f"Camera {cam_num}")
            cam_layout = QVBoxLayout(cam_group)
            cam_layout.setContentsMargins(8, 8, 8, 8)
            cam_layout.setSpacing(6)
            self._camera_roi_groups.append(cam_group)

            roi_container = QWidget()
            roi_row = QHBoxLayout(roi_container)
            roi_row.setContentsMargins(0, 0, 0, 0)
            roi_row.setSpacing(8)
            for roi_idx in range(2):
                col = QVBoxLayout()
                col.setSpacing(3)
                preview = RoiPreviewLabel(roi_idx)
                lbl = QLabel(f"ROI {roi_idx + 1}")
                lbl.setStyleSheet("color: #555555; font-size: 10px;")
                lbl.setAlignment(Qt.AlignCenter)
                col.addWidget(preview, alignment=Qt.AlignCenter)
                col.addWidget(lbl)
                roi_row.addLayout(col)
                self._roi_previews[cam_idx].append(preview)

            cam_layout.addWidget(roi_container)
            layout.addWidget(cam_group)

            # Update previews when an ROI is drawn on this camera
            cam_panel.roi_drawn.connect(
                lambda cid, ridx, rect, ci=cam_idx, cp=cam_panel:
                    self._on_roi_drawn(ci, cp, ridx)
            )

        # ── AD history stack (shown only in AD mode) ──
        self._history_max = 6
        self._history_labels = [[], []]
        self._ad_history_group = QGroupBox("AD Auto Inspection History")
        hist_layout = QHBoxLayout(self._ad_history_group)
        hist_layout.setContentsMargins(8, 8, 8, 8)
        hist_layout.setSpacing(12)
        self._history_columns = []
        for cam_idx in range(2):
            col_widget = QWidget()
            col_layout = QVBoxLayout(col_widget)
            col_layout.setContentsMargins(0, 0, 0, 0)
            col_layout.setSpacing(6)
            title = QLabel(f"Camera {cam_idx + 1}")
            title.setStyleSheet("color: #bbbbbb; font-size: 11px; font-weight: bold;")
            col_layout.addWidget(title)
            self._history_columns.append(col_layout)
            hist_layout.addWidget(col_widget)
        self._ad_history_group.hide()
        layout.addWidget(self._ad_history_group)

        # ── Status ──
        self.status_label = QLabel("Ready.")
        self.status_label.setObjectName("status_label")
        self.status_label.setWordWrap(True)
        self.status_label.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.status_label.setMinimumHeight(60)
        layout.addWidget(self.status_label)

        layout.addStretch()

        self.inspect_btn.clicked.connect(self.on_inspect_all)
        self.auto_btn.clicked.connect(self.on_toggle_auto)
        self.reset_btn.clicked.connect(self.on_reset_all)
        self._on_mode_changed()

    # ------------------------------------------------------------------

    def is_auto_enabled(self) -> bool:
        return self._auto_enabled

    def _active_camera_indices(self):
        active = []
        if self.sl_use_cam1.value() == 1:
            active.append(0)
        if self.sl_use_cam2.value() == 1:
            active.append(1)
        if not active:
            active = [0]
        return active

    def _on_mode_changed(self):
        is_ad = self.rb_ad.isChecked()
        for group in self._camera_roi_groups:
            group.setVisible(not is_ad)
        self._ad_history_group.setVisible(is_ad)

    def _to_thumb_pixmap(self, bgr: np.ndarray) -> QPixmap:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        qimg = QImage(rgb.data, w, h, w * 3, QImage.Format_RGB888)
        return QPixmap.fromImage(qimg.copy()).scaled(
            220, 132, Qt.KeepAspectRatio, Qt.SmoothTransformation
        )

    def _append_history(self, cam_idx: int, result_img: np.ndarray, report: str):
        if result_img is None:
            return
        lbl = QLabel()
        lbl.setPixmap(self._to_thumb_pixmap(result_img))

        lbl.setStyleSheet("border: 1px solid #444444; padding: 1px;")
        col = self._history_columns[cam_idx]
        self._history_labels[cam_idx].insert(0, lbl)
        col.insertWidget(1, lbl)
        while len(self._history_labels[cam_idx]) > self._history_max:
            old = self._history_labels[cam_idx].pop()
            old.setParent(None)

    def _run_camera_inspection(self, cam_idx: int):
        cam_panel, pipeline, criteria_tab = self._cams[cam_idx]
        cam_num = cam_idx + 1
        img = cam_panel.original_image
        if img is None:
            return f"Camera {cam_num}: No image loaded."
        t0 = time.perf_counter()
        if self.rb_ad.isChecked():
            result_img, report, abs_rois = pipeline.inspect_siad(
                img, cam_panel.rois,
                engine=self._siad_engine_getters[cam_idx](),
                threshold=float(self._siad_threshold_getters[cam_idx]()),
            )
            if result_img is not None:
                self._append_history(cam_idx, result_img, report)
        else:
            has_rois = (
                any(r is not None for r in cam_panel.rois)
                or pipeline.has_roi_defined
            )
            if not has_rois:
                return f"Camera {cam_num}: No ROIs defined."
            result_img, report, abs_rois = pipeline.inspect(
                img, cam_panel.rois, criteria_tab.get_enabled_checks()
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000
        if result_img is not None:
            _draw_inspection_time(result_img, elapsed_ms)
            cam_panel.set_overlay(result_img)
        for i, roi_def in enumerate(abs_rois):
            if roi_def is not None:
                cx, cy, w, h, ang = roi_def
                cam_panel.rois[i] = QRect(int(cx - w / 2), int(cy - h / 2), int(w), int(h))
                cam_panel.roi_angles[i] = ang
            else:
                cam_panel.rois[i] = None
                cam_panel.roi_angles[i] = 0.0
        cam_panel.update()
        for i, roi_def in enumerate(abs_rois):
            if roi_def is not None and i < len(self._roi_previews[cam_idx]):
                crop = cam_panel.get_roi_crop(i)
                self._roi_previews[cam_idx][i].update_from_image(crop)
        return f"Camera {cam_num}: {report or 'OK'}"

    def _on_roi_drawn(self, cam_idx: int, cam_panel, roi_index: int):
        crop = cam_panel.get_roi_crop(roi_index)
        self._roi_previews[cam_idx][roi_index].update_from_image(crop)

    def on_inspect_all(self):
        try:
            self._run_inspect_all()
        except Exception as exc:
            import traceback
            traceback.print_exc()
            self.status_label.setText(f"Inspection error: {exc}")

    def _run_inspect_all(self, silent: bool = False):
        reports = []
        for cam_idx in self._active_camera_indices():
            reports.append(self._run_camera_inspection(cam_idx))
        if not silent:
            self.status_label.setText("\n".join(reports))
        self.mode_changed.emit("dual-auto" if self._auto_enabled else "dual-inspect")

    def on_toggle_auto(self):
        self._auto_enabled = not self._auto_enabled
        self._trigger_armed = [True, True]
        if self._auto_enabled:
            self.auto_btn.setText("Stop Auto")
            self.status_label.setText("Auto Inspect ON: waiting for dark to light trigger.")
            self.mode_changed.emit("dual-auto")
        else:
            self.auto_btn.setText("Auto Inspect")
            self.status_label.setText("Auto Inspect OFF.")
            self.mode_changed.emit("none")

    def process_live_frame(self, camera_id: int, allow_auto: bool = True):
        cam_idx = camera_id - 1
        if cam_idx < 0 or cam_idx >= len(self._cams):
            return
        cam_panel, _pipeline, _criteria = self._cams[cam_idx]
        img = cam_panel.original_image
        if img is None:
            return
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        avg_light = float(np.mean(gray))
        self._light_value_setters[cam_idx](avg_light)

        if not allow_auto or (not self._auto_enabled):
            return
        if cam_idx not in self._active_camera_indices():
            return

        threshold = float(self._trigger_getters[cam_idx]())
        dark_threshold = float(self._dark_trigger_getters[cam_idx]())
        cam_panel.set_trigger_live_preview(img)
        if self._trigger_armed[cam_idx] and avg_light >= threshold:
            report = self._run_camera_inspection(cam_idx)
            self._trigger_armed[cam_idx] = False
            self.status_label.setText(
                f"Trigger Camera {camera_id}: avg={avg_light:.1f} >= {threshold:.1f} | {report}"
            )
        elif (not self._trigger_armed[cam_idx]) and avg_light <= dark_threshold:
            self._trigger_armed[cam_idx] = True

    def on_reset_all(self):
        for cam_panel, _, _ in self._cams:
            cam_panel.reset_overlay()
            cam_panel.set_trigger_preview_mode(False)
        for cam_idx in range(2):
            for lbl in self._history_labels[cam_idx]:
                lbl.setParent(None)
            self._history_labels[cam_idx].clear()
        self.status_label.setText("Both cameras reset.")
        self.mode_changed.emit("none")


# ──────────────────────────────────────────────────────────────────────
# Main right-panel widget
# ──────────────────────────────────────────────────────────────────────

class _RecipePlaceholder(QWidget):
    """Recipe management tab - list with Create / Edit / Delete actions."""

    def __init__(self, settings_panel, camera_settings, parent=None):
        super().__init__(parent)
        self._settings_panel = settings_panel
        self._camera_settings = camera_settings
        self._recipe_dir = Path(__file__).resolve().parents[1] / "files" / "recipes"
        self._recipe_dir.mkdir(parents=True, exist_ok=True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        title = QLabel("Recipe Management")
        title.setStyleSheet("font-size: 13px; font-weight: bold; color: #dddddd;")
        layout.addWidget(title)

        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setFrameShadow(QFrame.Sunken)
        sep.setStyleSheet("color: #333333;")
        layout.addWidget(sep)

        self._list = QListWidget()
        self._list.setStyleSheet(
            "QListWidget {"
            "  background-color: #1a1a1a;"
            "  border: 1px solid #333333;"
            "  color: #dddddd;"
            "  font-size: 12px;"
            "}"
            "QListWidget::item:selected {"
            "  background-color: #2e2e2e;"
            "  color: #ffffff;"
            "}"
            "QListWidget::item:hover {"
            "  background-color: #2a2a2a;"
            "}"
        )
        layout.addWidget(self._list, stretch=1)
        for folder in sorted(self._recipe_dir.iterdir()):
            if folder.is_dir() and (folder / "recipe.json").exists():
                self._list.addItem(QListWidgetItem(folder.name))

        # ── Bottom action buttons ──
        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)

        self._btn_create = QPushButton("Create")
        self._btn_create.setStyleSheet(
            "QPushButton { background-color: #2a2a2a; color: #cccccc;"
            " border: 1px solid #555555; padding: 6px 10px; }"
            "QPushButton:hover { background-color: #3a3a3a; color: #ffffff; }"
            "QPushButton:pressed { background-color: #1e1e1e; }"
        )

        self._btn_edit = QPushButton("Edit")
        self._btn_edit.setEnabled(False)
        self._btn_edit.setStyleSheet(
            "QPushButton { background-color: #2a2a2a; color: #cccccc;"
            " border: 1px solid #555555; padding: 6px 10px; }"
            "QPushButton:hover { background-color: #3a3a3a; color: #ffffff; }"
            "QPushButton:pressed { background-color: #1e1e1e; }"
            "QPushButton:disabled { background-color: #1a1a1a; color: #444444;"
            " border-color: #2a2a2a; }"
        )

        self._btn_delete = QPushButton("Delete")
        self._btn_delete.setEnabled(False)
        self._btn_delete.setStyleSheet(
            "QPushButton { background-color: #2a2a2a; color: #cccccc;"
            " border: 1px solid #555555; padding: 6px 10px; }"
            "QPushButton:hover { background-color: #3a3a3a; color: #ffffff; }"
            "QPushButton:pressed { background-color: #1e1e1e; }"
            "QPushButton:disabled { background-color: #1a1a1a; color: #444444;"
            " border-color: #2a2a2a; }"
        )

        btn_row.addWidget(self._btn_create)
        btn_row.addWidget(self._btn_edit)
        btn_row.addWidget(self._btn_delete)
        layout.addLayout(btn_row)

        # ── Load and Save buttons ──
        recipe_io_row = QHBoxLayout()
        recipe_io_row.setSpacing(6)

        self._btn_load = QPushButton("Load")
        self._btn_load.setEnabled(False)
        self._btn_load.setStyleSheet(
            "QPushButton { background-color: #2a2a2a; color: #cccccc;"
            " border: 1px solid #555555; padding: 6px 10px; }"
            "QPushButton:hover { background-color: #3a3a3a; color: #ffffff; }"
            "QPushButton:pressed { background-color: #1e1e1e; }"
            "QPushButton:disabled { background-color: #1a1a1a; color: #444444;"
            " border-color: #2a2a2a; }"
        )
        self._btn_save = QPushButton("Save")
        self._btn_save.setEnabled(False)
        self._btn_save.setStyleSheet(
            "QPushButton { background-color: #2a2a2a; color: #cccccc;"
            " border: 1px solid #555555; padding: 6px 10px; }"
            "QPushButton:hover { background-color: #3a3a3a; color: #ffffff; }"
            "QPushButton:pressed { background-color: #1e1e1e; }"
            "QPushButton:disabled { background-color: #1a1a1a; color: #444444;"
            " border-color: #2a2a2a; }"
        )
        recipe_io_row.addWidget(self._btn_load)
        recipe_io_row.addWidget(self._btn_save)
        layout.addLayout(recipe_io_row)

        # ── Connections ──
        self._list.itemSelectionChanged.connect(self._on_selection_changed)
        self._btn_create.clicked.connect(self._on_create)
        self._btn_edit.clicked.connect(self._on_edit)
        self._btn_delete.clicked.connect(self._on_delete)
        self._btn_load.clicked.connect(self._on_load)
        self._btn_save.clicked.connect(self._on_save)

    # ------------------------------------------------------------------

    def _on_selection_changed(self):
        has = bool(self._list.selectedItems())
        self._btn_edit.setEnabled(has)
        self._btn_delete.setEnabled(has)
        self._btn_load.setEnabled(has)
        self._btn_save.setEnabled(has)

    def _on_create(self):
        name, ok = QInputDialog.getText(self, "New Recipe", "Recipe name:")
        if ok and name.strip():
            name = name.strip()
            folder = self._recipe_dir / name
            if folder.exists():
                QMessageBox.warning(self, "Create Recipe", "A recipe with that name already exists.")
                return
            folder.mkdir(parents=True)
            self._list.addItem(QListWidgetItem(name))
            self._list.setCurrentRow(self._list.count() - 1)
            self._save_recipe(name)

    def _on_edit(self):
        item = self._list.currentItem()
        if item is None:
            return
        name, ok = QInputDialog.getText(self, "Rename Recipe", "New name:", text=item.text())
        if ok and name.strip():
            new_name = name.strip()
            old_folder = self._recipe_dir / item.text()
            new_folder = self._recipe_dir / new_name
            if new_folder.exists() and new_folder != old_folder:
                QMessageBox.warning(self, "Rename Recipe", "A recipe with that name already exists.")
                return
            old_folder.rename(new_folder)
            item.setText(new_name)

    def _on_delete(self):
        item = self._list.currentItem()
        if item is None:
            return
        reply = QMessageBox.question(
            self, "Delete Recipe",
            f'Delete recipe "{item.text()}"?',
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply == QMessageBox.Yes:
            shutil.rmtree(self._recipe_dir / item.text(), ignore_errors=True)
            self._list.takeItem(self._list.row(item))

    def _on_load(self):
        item = self._list.currentItem()
        if item is None:
            return
        self._load_recipe(item.text())

    def _on_save(self):
        item = self._list.currentItem()
        if item is None:
            return
        try:
            self._save_recipe(item.text())
            QMessageBox.information(self, "Save Recipe", f'Recipe "{item.text()}" updated.')
        except Exception as exc:
            QMessageBox.critical(self, "Save Recipe", f"Could not save recipe: {exc}")

    def _save_recipe(self, name: str):
        folder = self._recipe_dir / name
        data = {"camera": self._camera_settings(), "cameras": {}}
        for camera_id, tab in ((1, self._settings_panel.cam1_tab), (2, self._settings_panel.cam2_tab)):
            data["cameras"][str(camera_id)] = {
                "learn": tab.learn_tab.recipe_state(folder),
                "vision": tab.siad_tab.recipe_state(folder),
            }
        (folder / "recipe.json").write_text(json.dumps(data, indent=2), encoding="utf-8")

    def _load_recipe(self, name: str):
        folder = self._recipe_dir / name
        try:
            data = json.loads((folder / "recipe.json").read_text(encoding="utf-8"))
            self._camera_settings(data.get("camera", {}), apply=True)
            for camera_id, tab in ((1, self._settings_panel.cam1_tab), (2, self._settings_panel.cam2_tab)):
                state = data.get("cameras", {}).get(str(camera_id), {})
                tab.learn_tab.load_recipe_state(state.get("learn", {}), folder)
                tab.siad_tab.load_recipe_state(state.get("vision", {}), folder)
            QMessageBox.information(self, "Load Recipe", f'Recipe "{name}" loaded.')
        except Exception as exc:
            QMessageBox.critical(self, "Load Recipe", f"Could not load recipe: {exc}")


# ──────────────────────────────────────────────────────────────────────
# Operator Mode - secondary full-screen monitoring window
# ──────────────────────────────────────────────────────────────────────

class _OpPlot(QWidget):
    """Compact quality-over-time plot with red NG markers for OperatorWindow."""

    _MAX_POINTS = 300

    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self._title     = title
        self._qualities: list = []
        self._ng_flags:  list = []
        self.setFixedHeight(88)
        self.setStyleSheet("background: #121212; border-radius: 3px;")

    def append(self, quality: float, is_fail: bool) -> None:
        self._qualities.append(quality)
        self._ng_flags.append(is_fail)
        if len(self._qualities) > self._MAX_POINTS:
            self._qualities.pop(0)
            self._ng_flags.pop(0)
        self.update()

    def clear(self) -> None:
        self._qualities.clear()
        self._ng_flags.clear()
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        pad_l, pad_r, pad_t, pad_b = 5, 5, 14, 5

        painter.fillRect(0, 0, w, h, QColor("#121212"))

        # Title
        painter.setPen(QColor("#666666"))
        painter.setFont(QFont("Helvetica Neue", 8))
        painter.drawText(pad_l, 1, w - pad_l - pad_r, 13,
                         Qt.AlignLeft | Qt.AlignVCenter, self._title)

        n = len(self._qualities)
        if n == 0:
            painter.setPen(QColor("#444444"))
            painter.drawText(0, pad_t, w, h - pad_t,
                             Qt.AlignCenter, "No data yet")
            painter.end()
            return

        plot_w = w - pad_l - pad_r
        plot_h = h - pad_t - pad_b

        def x_pos(i: int) -> float:
            return pad_l + (i / max(n - 1, 1)) * plot_w

        def y_pos(v: float) -> float:
            return h - pad_b - max(0.0, min(1.0, v)) * plot_h

        # 50 % quality reference line
        y_ref = int(y_pos(0.5))
        painter.setPen(QPen(QColor("#2a2a2a"), 1, Qt.DashLine))
        painter.drawLine(pad_l, y_ref, w - pad_r, y_ref)

        # Quality line
        pen = QPen(QColor("#888888"), 1.2)
        painter.setPen(pen)
        for i in range(1, n):
            painter.drawLine(
                int(x_pos(i - 1)), int(y_pos(self._qualities[i - 1])),
                int(x_pos(i)),     int(y_pos(self._qualities[i])),
            )

        # NG dots - red to stand out clearly
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor("#ff3333"))
        for i, (q, ng) in enumerate(zip(self._qualities, self._ng_flags)):
            if ng:
                cx, cy = int(x_pos(i)), int(y_pos(q))
                painter.drawEllipse(cx - 3, cy - 3, 6, 6)

        painter.end()


class _OperatorCamPanel(QFrame):
    """Bordered camera preview panel for OperatorWindow.

    Shows a title, a resizable image area, and a verdict badge. The frame
    border pulses red when a consecutive-NG warning is active.
    """

    _S_NORMAL    = ("QFrame { border: 2px solid #3a3a3a; border-radius: 5px;"
                    " background: #0d0d0d; }")
    _S_PULSE_ON  = ("QFrame { border: 3px solid #dddddd; border-radius: 5px;"
                    " background: #1a1a1a; }")
    _S_PULSE_OFF = ("QFrame { border: 3px solid #555555; border-radius: 5px;"
                    " background: #0d0d0d; }")
    _CHILD_SS    = "background: transparent; border: none;"

    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self.setStyleSheet(self._S_NORMAL)
        self._pulse_timer = QTimer(self)
        self._pulse_state = False
        self._pulse_timer.timeout.connect(self._tick)

        # state for image-overlay verdict
        self._current_bgr   = None
        self._overlay_text  = ""
        self._overlay_fail  = False

        lv = QVBoxLayout(self)
        lv.setContentsMargins(5, 5, 5, 5)
        lv.setSpacing(2)

        title_lbl = QLabel(title)
        title_lbl.setStyleSheet(self._CHILD_SS + " color: #888888; font-size: 10px;"
                                " font-weight: bold;")
        title_lbl.setAlignment(Qt.AlignCenter)
        lv.addWidget(title_lbl)

        self._img_lbl = QLabel()
        self._img_lbl.setAlignment(Qt.AlignCenter)
        self._img_lbl.setStyleSheet("background: #060606; border: none;")
        # Ignored policy: layout allocates space based on the parent frame,
        # not the pixmap size - prevents the sizeHint feedback loop that
        # causes the window to slowly grow while inspecting.
        self._img_lbl.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self._img_lbl.setMinimumSize(1, 1)
        lv.addWidget(self._img_lbl, stretch=1)

    # ── public API ────────────────────────────────────────────────────

    def set_image(self, bgr: np.ndarray) -> None:
        if bgr is None:
            return
        self._current_bgr = bgr
        self._redraw()

    def set_verdict(self, quality: float, is_fail: bool, src_label: str = "") -> None:
        self._overlay_text = "No Good" if is_fail else "Good"
        self._overlay_fail = is_fail
        self._redraw()

    def _redraw(self) -> None:
        """Scale the stored frame and composite the GOOD/NO GOOD verdict overlay."""
        bgr = self._current_bgr
        if bgr is None:
            return
        h, w = bgr.shape[:2]
        lw = max(self._img_lbl.width(), 160)
        lh = max(self._img_lbl.height(), 120)
        scale = min(lw / w, lh / h)
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        rgb = cv2.cvtColor(cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA),
                           cv2.COLOR_BGR2RGB)
        rgb_bytes = rgb.tobytes()
        qimg = QImage(rgb_bytes, nw, nh, rgb.strides[0], QImage.Format_RGB888)
        px = QPixmap.fromImage(qimg)

        if self._overlay_text:
            painter = QPainter(px)
            painter.setRenderHint(QPainter.Antialiasing)
            # Fit font to ~1/4 image height, shrink until text fits within width
            font = QFont("Arial")
            font.setBold(True)
            fs = max(10, int(nh // 4 * 0.8))
            font.setPixelSize(fs)
            painter.setFont(font)
            margin = 4
            max_tw = nw - margin * 2
            while fs > 10 and painter.fontMetrics().horizontalAdvance(self._overlay_text) > max_tw:
                fs -= 2
                font.setPixelSize(fs)
                painter.setFont(font)
            fm = painter.fontMetrics()
            tw = fm.horizontalAdvance(self._overlay_text)
            th = fm.height()
            text_rect = QRect(nw - tw - margin, nh - th - margin, tw, th)
            text_color = (QColor("#ff3333") if self._overlay_fail
                          else QColor("#33cc55"))
            painter.setPen(text_color)
            painter.drawText(text_rect, Qt.AlignLeft | Qt.AlignTop,
                             self._overlay_text)
            painter.end()

        self._img_lbl.setPixmap(px)

    def start_pulse(self) -> None:
        if not self._pulse_timer.isActive():
            self._pulse_state = False
            self._pulse_timer.start(400)

    def stop_pulse(self) -> None:
        self._pulse_timer.stop()
        self._pulse_state = False
        self.setStyleSheet(self._S_NORMAL)

    # ── private ───────────────────────────────────────────────────────

    def _tick(self) -> None:
        self._pulse_state = not self._pulse_state
        self.setStyleSheet(self._S_PULSE_ON if self._pulse_state else self._S_PULSE_OFF)


# ── combined verdict banner ────────────────────────────────────────────────────

class _CombinedVerdictBanner(QFrame):
    """Thin banner between the two inspection panels showing the combined result.

    GOOD  if both cameras pass.
    NO GOOD if either camera fails.
    """

    _SS_IDLE     = ("QFrame { background: #111111; border: 1px solid #252525;"
                    " border-radius: 4px; }")
    _SS_GOOD     = ("QFrame { background: #141414; border: 1px solid #2e2e2e;"
                    " border-radius: 4px; }")
    _SS_NO_GOOD  = ("QFrame { background: #1c1c1c; border: 1px solid #3c3c3c;"
                    " border-radius: 4px; }")
    _LBL_SS      = "background: transparent; border: none;"

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(46)
        self.setStyleSheet(self._SS_IDLE)

        row = QHBoxLayout(self)
        row.setContentsMargins(10, 4, 10, 4)

        tag = QLabel("Combined")
        tag.setStyleSheet(self._LBL_SS + " color: #3a3a3a; font-size: 9px;")
        row.addWidget(tag)
        row.addStretch()

        self._lbl = QLabel("-")
        self._lbl.setStyleSheet(self._LBL_SS +
                                " color: #444444; font-size: 18px; font-weight: bold;")
        self._lbl.setAlignment(Qt.AlignCenter)
        row.addWidget(self._lbl)
        row.addStretch()

    def set_combined_verdict(self, fail_states: list) -> None:
        """Update banner from a list of bool fail flags (one per camera)."""
        if any(fail_states):
            self._lbl.setText("NG")
            self._lbl.setStyleSheet(self._LBL_SS +
                " color: #ff3333; font-size: 18px; font-weight: bold;")
            self.setStyleSheet(self._SS_NO_GOOD)
        else:
            self._lbl.setText("OK")
            self._lbl.setStyleSheet(self._LBL_SS +
                " color: #33cc55; font-size: 18px; font-weight: bold;")
            self.setStyleSheet(self._SS_GOOD)


class OperatorWindow(QWidget):
    """Full-screen operator monitoring window.

    Layout
    ──────
    Left  (stretch=4) : 2×2 camera grid
      Column 0 : original live frame (no overlay)
      Column 1 : inspection overlay + OK/NG verdict
      Row 0    : Camera 1
      Row 1    : Camera 2

    Right (fixed 270 px) : NG-image history per camera +
                           consecutive-NG warning slider +
                           Exit button.
    """

    _NG_W       = 72
    _NG_H       = 54
    _REFRESH_MS = 300   # live-frame refresh interval (ms)
    _MAX_NG     = 60    # max NG thumbnails per camera

    def __init__(self,
                 cam1_panel, cam2_panel,
                 engine1, ok1: list, ng1: list, threshold1: float,
                 engine2, ok2: list, ng2: list, threshold2: float,
                 viz_style: str = "heatmap",
                 parent=None):
        super().__init__(parent, Qt.Window)
        self.setWindowTitle("Operator Mode")
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.setStyleSheet("QWidget { background: #080808; color: #cccccc; }")

        self._cam_panels = [cam1_panel, cam2_panel]
        self._engines    = [engine1,    engine2]
        self._ok_banks   = [ok1, ok2]
        self._ng_banks   = [ng1, ng2]
        self._thresholds = [threshold1, threshold2]
        self._viz_style  = viz_style
        self._consec_ng  = [1, 1]
        self._fail_states = [False, False]   # tracks latest verdict per camera
        self._workers    = [None, None]

        # self-test state
        self._test_phase        = 0    # 0=idle, 1=OK-phase, 2=NG-phase
        self._test_ok_count     = 0    # Good inspections seen in phase 1
        self._test_ng_count     = 0    # No-Good inspections seen in phase 2
        _GOOD_TARGET  = 60
        _NG_TARGET    = 5
        self._TEST_GOOD_TARGET  = _GOOD_TARGET
        self._TEST_NG_TARGET    = _NG_TARGET

        self._build_ui()
        self._start_workers()
        # auto-start sequence the moment operator mode opens
        self._run_self_test()

        self._refresh_timer = QTimer(self)
        self._refresh_timer.timeout.connect(self._refresh_originals)
        self._refresh_timer.start(self._REFRESH_MS)

    # ── UI construction ───────────────────────────────────────────────

    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        # ── left: camera grid ──────────────────────────────────────────
        left_w = QWidget()
        lv = QVBoxLayout(left_w)
        lv.setContentsMargins(0, 0, 0, 0)
        lv.setSpacing(6)

        hdr = QLabel("  \u25cf  OPERATOR MODE")
        hdr.setStyleSheet("font-size: 15px; font-weight: bold; color: #888888;"
                          " letter-spacing: 4px;")
        lv.addWidget(hdr)

        grid = QGridLayout()
        grid.setSpacing(6)
        for col, txt in enumerate(["Original (Live)", "Inspection Result"]):
            lbl = QLabel(txt)
            lbl.setAlignment(Qt.AlignCenter)
            lbl.setStyleSheet("color: #555555; font-size: 10px;")
            grid.addWidget(lbl, 0, col)

        self._orig_panels: list = []
        self._insp_panels: list = []

        # Column 1 (inspection) uses a vertical container so we can insert
        # the combined verdict banner between the two camera rows.
        self._insp_col_frame = QFrame()
        self._insp_col_frame.setStyleSheet(
            "QFrame { background: transparent; border: 2px solid #2a2a2a;"
            " border-radius: 5px; }"
        )
        insp_col_v = QVBoxLayout(self._insp_col_frame)
        insp_col_v.setContentsMargins(4, 4, 4, 4)
        insp_col_v.setSpacing(4)

        for row, cam_id in enumerate([1, 2]):
            orig = _OperatorCamPanel(f"Camera {cam_id}  -  Live")
            insp = _OperatorCamPanel(f"Camera {cam_id}  -  Inspection")
            self._orig_panels.append(orig)
            self._insp_panels.append(insp)
            grid.addWidget(orig, row + 1, 0)
            grid.setRowStretch(row + 1, 1)
            insp_col_v.addWidget(insp, stretch=1)
            if row == 0:
                self._combined_banner = _CombinedVerdictBanner()
                insp_col_v.addWidget(self._combined_banner, stretch=0)

        grid.addWidget(self._insp_col_frame, 1, 1, 2, 1)  # span both camera rows
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        lv.addLayout(grid, stretch=1)

        self._stats_lbl = QLabel("Waiting for inspection\u2026")
        self._stats_lbl.setStyleSheet("color: #555555; font-size: 10px;")
        lv.addWidget(self._stats_lbl)

        root.addWidget(left_w, stretch=4)

        # ── right: NG history + controls ───────────────────────────────
        right_w = QFrame()
        right_w.setFrameShape(QFrame.StyledPanel)
        right_w.setFixedWidth(270)
        right_w.setStyleSheet("QFrame { background: #0c0c0c; border: 1px solid #1e1e1e;"
                              " border-radius: 5px; }")
        rv = QVBoxLayout(right_w)
        rv.setContentsMargins(10, 10, 10, 10)
        rv.setSpacing(6)

        ng_hdr = QLabel("NG History")
        ng_hdr.setStyleSheet("font-size: 13px; font-weight: bold; color: #aaaaaa;")
        rv.addWidget(ng_hdr)

        self._ng_lists: list = []
        for i, cam_id in enumerate([1, 2]):
            cam_lbl = QLabel(f"\u25b8  Camera {cam_id}")
            cam_lbl.setStyleSheet("color: #888888; font-size: 10px; font-weight: bold;")
            rv.addWidget(cam_lbl)
            ng_list = QListWidget()
            ng_list.setViewMode(QListWidget.IconMode)
            ng_list.setIconSize(QSize(self._NG_W, self._NG_H))
            ng_list.setFixedHeight(128)
            ng_list.setResizeMode(QListWidget.Adjust)
            ng_list.setMovement(QListWidget.Static)
            ng_list.setStyleSheet(
                "QListWidget { background: #1a1a1a; border: 1px solid #333333; }"
                "QListWidget::item { color: #888888; font-size: 8px; }"
            )
            rv.addWidget(ng_list)
            self._ng_lists.append(ng_list)

        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet("color: #2a2a2a;")
        rv.addWidget(sep)

        warn_hdr = QLabel("Consecutive NG Warning")
        warn_hdr.setStyleSheet("font-size: 10px; font-weight: bold; color: #aaaaaa;")
        rv.addWidget(warn_hdr)

        self._consec_val_lbl = QLabel("Threshold:  5")
        self._consec_val_lbl.setStyleSheet("color: #aaaaaa; font-size: 10px;")
        rv.addWidget(self._consec_val_lbl)

        self._consec_slider = QSlider(Qt.Horizontal)
        self._consec_slider.setRange(1, 50)
        self._consec_slider.setValue(5)
        self._consec_slider.setTickInterval(5)
        self._consec_slider.setTickPosition(QSlider.TicksBelow)
        self._consec_slider.valueChanged.connect(self._on_threshold_changed)
        rv.addWidget(self._consec_slider)

        self._consec_status = QLabel("")
        self._consec_status.setStyleSheet("color: #bbbbbb; font-size: 9px;")
        self._consec_status.setWordWrap(True)
        rv.addWidget(self._consec_status)

        sep_plot = QFrame()
        sep_plot.setFrameShape(QFrame.HLine)
        sep_plot.setStyleSheet("color: #2a2a2a;")
        rv.addWidget(sep_plot)

        plot_hdr = QLabel("Quality & NG History")
        plot_hdr.setStyleSheet("font-size: 10px; font-weight: bold; color: #aaaaaa;")
        rv.addWidget(plot_hdr)

        self._plots: list = []
        for cam_id in [1, 2]:
            lbl = QLabel(f"\u25b8  Camera {cam_id}")
            lbl.setStyleSheet("color: #888888; font-size: 9px;")
            rv.addWidget(lbl)
            plot = _OpPlot(f"Cam {cam_id}  - quality (0–1)  \u25cf red = NG")
            rv.addWidget(plot)
            self._plots.append(plot)

        sep_prev = QFrame()
        sep_prev.setFrameShape(QFrame.HLine)
        sep_prev.setStyleSheet("color: #2a2a2a;")
        rv.addWidget(sep_prev)

        prev_hdr = QLabel("Defect Preview  (click NG thumbnail)")
        prev_hdr.setStyleSheet("font-size: 10px; font-weight: bold; color: #aaaaaa;")
        rv.addWidget(prev_hdr)

        self._preview_lbl = QLabel("No selection")
        self._preview_lbl.setFixedHeight(160)
        self._preview_lbl.setAlignment(Qt.AlignCenter)
        self._preview_lbl.setStyleSheet(
            "background: #0a0a0a; color: #555555; font-size: 9px;"
        )
        rv.addWidget(self._preview_lbl)

        rv.addStretch()

        sep2 = QFrame()
        sep2.setFrameShape(QFrame.HLine)
        sep2.setStyleSheet("color: #2a2a2a;")
        rv.addWidget(sep2)

        # status label kept as attribute for internal state updates but not shown
        self._test_status_lbl = QLabel()

        self._test_btn = QPushButton("Run Self-Test")
        self._test_btn.setMinimumHeight(30)
        self._test_btn.setStyleSheet(
            "QPushButton { background: #1a1a2e; color: #8888cc;"
            " border: 1px solid #333366; border-radius: 4px; font-size: 10px; }"
            "QPushButton:hover { background: #22224a; }"
            "QPushButton:disabled { color: #444466; }"
        )
        self._test_btn.clicked.connect(self._run_self_test)
        rv.addWidget(self._test_btn)

        sep_exit = QFrame()
        sep_exit.setFrameShape(QFrame.HLine)
        sep_exit.setStyleSheet("color: #2a2a2a;")
        rv.addWidget(sep_exit)

        exit_btn = QPushButton("Exit Operator Mode")
        exit_btn.setMinimumHeight(36)
        exit_btn.setStyleSheet(
            "QPushButton { background: #1e1e1e; color: #cccccc;"
            " border: 1px solid #444444; border-radius: 4px; font-weight: bold; }"
            "QPushButton:hover { background: #2a2a2a; }"
        )
        exit_btn.clicked.connect(self.close)
        rv.addWidget(exit_btn)

        for ng_list in self._ng_lists:
            ng_list.itemClicked.connect(self._on_ng_item_clicked)

        root.addWidget(right_w, stretch=0)

    # ── workers ───────────────────────────────────────────────────────

    def _start_workers(self) -> None:
        for i in range(2):
            if (self._engines[i] is None
                    or not getattr(self._engines[i], "trained", False)
                    or not self._ok_banks[i]):
                continue
            w = _AutoInspectWorker(
                self._engines[i],
                list(self._ok_banks[i]),
                list(self._ng_banks[i]),
                self._thresholds[i],
                viz_style=self._viz_style,
                parent=self,
            )
            cam_idx = i
            w.result_ready.connect(
                lambda raw, ov, q, fail, lbl, idx=cam_idx:
                    self._on_result(idx, raw, ov, q, fail, lbl)
            )
            w.start()
            self._workers[i] = w

    # ── periodic live-frame refresh ───────────────────────────────────

    def _refresh_originals(self) -> None:
        for i, panel in enumerate(self._cam_panels):
            img = panel.original_image
            if img is not None:
                self._orig_panels[i].set_image(img)

    # ── inspection result handler ─────────────────────────────────────

    def _on_result(self, cam_idx: int, raw, overlay, quality: float,
                   is_fail: bool, label: str) -> None:
        # Show raw sample in live panel when no real camera feed is available
        if self._cam_panels[cam_idx].original_image is None:
            self._orig_panels[cam_idx].set_image(raw)
        self._insp_panels[cam_idx].set_image(overlay)
        self._insp_panels[cam_idx].set_verdict(quality, is_fail, label)

        # Update combined verdict banner and inspection column border
        self._fail_states[cam_idx] = is_fail
        self._combined_banner.set_combined_verdict(self._fail_states)
        if any(self._fail_states):
            self._insp_col_frame.setStyleSheet(
                "QFrame { background: transparent; border: 4px solid #ff3333;"
                " border-radius: 5px; }"
            )
        else:
            self._insp_col_frame.setStyleSheet(
                "QFrame { background: transparent; border: 2px solid #2a2a2a;"
                " border-radius: 5px; }"
            )

        # Consecutive NG tracking
        if is_fail:
            self._consec_ng[cam_idx] += 1
        else:
            self._consec_ng[cam_idx] = 0
            self._insp_panels[cam_idx].stop_pulse()

        threshold = self._consec_slider.value()
        if is_fail or self._consec_ng[cam_idx] >= threshold:
            self._insp_panels[cam_idx].start_pulse()
            if self._test_phase == 2:
                self._on_test_threshold_hit()

        # Self-test phase transitions (count-based, driven per any camera result)
        if self._test_phase == 1 and not is_fail:
            self._test_ok_count += 1
            self._test_status_lbl.setText(
                f"Phase 1/2: Good-only - {self._test_ok_count} / {self._TEST_GOOD_TARGET}"
            )
            if self._test_ok_count >= self._TEST_GOOD_TARGET:
                self._on_test_phase2()
        elif self._test_phase == 2 and is_fail:
            self._test_ng_count += 1
            self._test_status_lbl.setText(
                f"Phase 2/2: No Good-only - {self._test_ng_count} / {self._TEST_NG_TARGET}"
            )

        # Warning label
        alerts = [
            f"Camera {i + 1}: {n} consecutive NG"
            for i, n in enumerate(self._consec_ng) if n >= threshold
        ]
        self._consec_status.setText("  \u2022  ".join(alerts) if alerts else "")

        # Add thumbnail to NG history
        if is_fail:
            self._add_ng_thumb(cam_idx, raw, overlay, quality)

        # Feed quality graph
        self._plots[cam_idx].append(quality, is_fail)

        self._stats_lbl.setText(
            f"Cam1 consec NG: {self._consec_ng[0]}"
            f"   \u2502   Cam2 consec NG: {self._consec_ng[1]}"
        )

    def _add_ng_thumb(self, cam_idx: int, raw: np.ndarray,
                      bgr: np.ndarray, quality: float) -> None:
        ng_list = self._ng_lists[cam_idx]
        if ng_list.count() >= self._MAX_NG:
            ng_list.takeItem(0)
        tw, th = self._NG_W, self._NG_H
        rgb = cv2.cvtColor(cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_AREA),
                           cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb.data.tobytes(), tw, th, rgb.strides[0], QImage.Format_RGB888)
        item = QListWidgetItem(QIcon(QPixmap.fromImage(qimg)),
                               f"NG {quality * 100:.0f}%")
        item.setSizeHint(QSize(tw + 8, th + 18))
        # Store the raw (no-overlay) image for the defect preview
        item.setData(Qt.UserRole, raw.copy() if raw is not None else bgr.copy())
        ng_list.addItem(item)
        ng_list.scrollToBottom()

    def _on_ng_item_clicked(self, item) -> None:
        """Show the raw (no-overlay) defect image in the preview panel."""
        raw = item.data(Qt.UserRole)
        if raw is None:
            return
        pw = max(self._preview_lbl.width(), 120)
        ph = max(self._preview_lbl.height(), 90)
        h, w = raw.shape[:2]
        scale = min(pw / w, ph / h)
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        rgb = cv2.cvtColor(
            cv2.resize(raw, (nw, nh), interpolation=cv2.INTER_AREA),
            cv2.COLOR_BGR2RGB,
        )
        qimg = QImage(rgb.data.tobytes(), nw, nh, rgb.strides[0], QImage.Format_RGB888)
        self._preview_lbl.setText("")
        self._preview_lbl.setPixmap(QPixmap.fromImage(qimg))

    def _on_threshold_changed(self, value: int) -> None:
        self._consec_val_lbl.setText(f"Threshold:  {value}")
        for i, n in enumerate(self._consec_ng):
            if n >= value:
                self._insp_panels[i].start_pulse()
            else:
                self._insp_panels[i].stop_pulse()

    # ── self-test ─────────────────────────────────────────────────────

    def _run_self_test(self) -> None:
        """Phase 1: force Good-only for 60 inspections, then phase 2: No Good-only
        until the consecutive-NG threshold is reached, then stop with red alert."""
        # Require at least one active worker with an NG bank for phase 2
        has_ng = any(w is not None and w._ng for w in self._workers)
        if not has_ng:
            self._test_status_lbl.setText(
                "⚠  No NG images loaded - cannot run test."
            )
            self._test_status_lbl.setStyleSheet("color: #cc7700; font-size: 9px;")
            return

        self._test_phase    = 1
        self._test_ok_count = 0
        self._test_ng_count = 0
        self._test_btn.setEnabled(False)

        # Reset consecutive NG state and plots
        self._consec_ng = [0, 0]
        for panel in self._insp_panels:
            panel.stop_pulse()
        for plot in self._plots:
            plot.clear()

        for w in self._workers:
            if w is not None:
                w.set_force_source("ok")

        self._test_status_lbl.setText(
            f"Phase 1/2: Good-only - 0 / {self._TEST_GOOD_TARGET}"
        )
        self._test_status_lbl.setStyleSheet("color: #8888cc; font-size: 9px;")

    def _on_test_phase2(self) -> None:
        """Phase 2: switch all workers to NG-only for 10 inspections."""
        if self._test_phase != 1:
            return
        self._test_phase    = 2
        self._test_ng_count = 0
        self._consec_ng     = [0, 0]
        for w in self._workers:
            if w is not None:
                w.set_force_source("ng")
        self._test_status_lbl.setText(
            f"Phase 2/2: No Good-only - 0 / {self._TEST_NG_TARGET}"
        )
        self._test_status_lbl.setStyleSheet("color: #cc8833; font-size: 9px;")

    def _on_test_threshold_hit(self) -> None:
        """Threshold reached during phase 2: stop all inspection, flash red background."""
        if self._test_phase != 2:
            return
        self._test_phase = 0
        # Stop workers - last No Good image stays frozen in the panels
        for w in self._workers:
            if w is not None:
                w.request_stop()
        # Red alert background
        self.setStyleSheet(
            "QWidget { background: #cc0000; color: #ffffff; }"
        )
        threshold = self._consec_slider.value()
        self._test_status_lbl.setText(
            f"⛔  ALERT - {threshold}× consecutive No Good threshold reached!"
        )
        self._test_status_lbl.setStyleSheet(
            "color: #ff4444; font-size: 9px; font-weight: bold;"
        )
        self._test_btn.setEnabled(True)

    # ── cleanup ───────────────────────────────────────────────────────

    def closeEvent(self, event) -> None:
        self._refresh_timer.stop()
        for w in self._workers:
            if w is not None:
                w.request_stop()
                w.wait(600)
        super().closeEvent(event)


# ──────────────────────────────────────────────────────────────────────
# Software trigger - MCU serial link
# ──────────────────────────────────────────────────────────────────────


# ──────────────────────────────────────────────────────────────────────

class SettingsPanel(QWidget):

    def __init__(self, camera1_panel, camera2_panel, camera_settings=None, parent=None):
        super().__init__(parent)
        self.setMinimumWidth(420)
        self.setMaximumWidth(700)
        self._camera1_panel = camera1_panel
        self._camera2_panel = camera2_panel
        self._camera_settings = camera_settings or (lambda *args, **kwargs: {})

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        def _scroll(widget):
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            scroll.setWidget(widget)
            return scroll

        self.cam1_tab = CameraTab(camera1_panel, camera_id=1)
        self.cam2_tab = CameraTab(camera2_panel, camera_id=2)
        self._dual_live_enabled = False

        self.dual_tab = DualInspectionTab(
            camera1_panel, self.cam1_tab.pipeline, self.cam1_tab.criteria,
            camera2_panel, self.cam2_tab.pipeline, self.cam2_tab.criteria,
            siad_engine_getters=[
                self.cam1_tab.get_siad_engine,
                self.cam2_tab.get_siad_engine,
            ],
            siad_threshold_getters=[
                self.cam1_tab.get_siad_threshold,
                self.cam2_tab.get_siad_threshold,
            ],
        )

        self._tabs = QTabWidget()
        self._tabs.addTab(self.cam1_tab, "Camera 1")
        self._tabs.addTab(self.cam2_tab, "Camera 2")
        self._tabs.addTab(_RecipePlaceholder(self, self._camera_settings), "Recipe")

        layout.addWidget(self._tabs)

        self.dual_tab.mode_changed.connect(self._on_dual_mode_changed)
        self._tabs.currentChanged.connect(self._on_main_tab_changed)
        camera1_panel.image_loaded.connect(self._on_frame_loaded)
        camera2_panel.image_loaded.connect(self._on_frame_loaded)

        self._operator_window = None
        self.cam1_tab.siad_tab.operator_mode_requested.connect(self._open_operator_window)
        self.cam2_tab.siad_tab.operator_mode_requested.connect(self._open_operator_window)

    def _on_dual_mode_changed(self, mode: str):
        self._dual_live_enabled = mode == "dual-auto"
        self._update_trigger_preview_mode()

    def _open_operator_window(self) -> None:
        """Open (or raise) the Operator Mode monitoring window."""
        if self._operator_window is not None:
            self._operator_window.raise_()
            self._operator_window.activateWindow()
            return
        st1 = self.cam1_tab.siad_tab
        st2 = self.cam2_tab.siad_tab
        self._operator_window = OperatorWindow(
            self._camera1_panel, self._camera2_panel,
            st1.get_engine(), list(st1._samples), list(st1._ng_samples), st1.get_threshold(),
            st2.get_engine(), list(st2._samples), list(st2._ng_samples), st2.get_threshold(),
            viz_style=st1._viz_combo.currentData(),
            parent=self,
        )
        top = self.window()
        self._operator_window.resize(top.size())
        self._operator_window.destroyed.connect(
            lambda: setattr(self, "_operator_window", None)
        )
        self._operator_window.show()

    def _on_main_tab_changed(self, _index: int):
        self._update_trigger_preview_mode()

    def _update_trigger_preview_mode(self):
        self._camera1_panel.set_trigger_preview_mode(False)
        self._camera2_panel.set_trigger_preview_mode(False)

    def _on_frame_loaded(self, camera_id: int):
        if camera_id == 1:
            self.cam1_tab.process_live_frame()
        elif camera_id == 2:
            self.cam2_tab.process_live_frame()

    def filter_received_frame(self, camera_id: int, frame):
        """Gate and centre a raw frame using the template saved by Learn."""
        camera_tab = self.cam1_tab if camera_id == 1 else self.cam2_tab
        accepted, aligned, message = camera_tab.pipeline.validate_and_align_object(frame)
        camera_tab.learn_tab.status_label.setText(message)
        return accepted, aligned

    def shutdown(self):
        """Release background resources on app close."""
        pass
