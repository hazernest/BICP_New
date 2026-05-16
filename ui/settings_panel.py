import time
import cv2
import numpy as np
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QTabWidget,
    QPushButton, QLabel, QGroupBox, QScrollArea, QSlider, QCheckBox, QFrame,
    QListWidget, QListWidgetItem, QInputDialog, QMessageBox, QSizePolicy,
    QRadioButton, QButtonGroup, QProgressBar, QFileDialog,
)
from PyQt5.QtCore import Qt, QRect, pyqtSignal, QPoint, QThread
from PyQt5.QtGui import QPixmap, QImage, QFont, QPainter, QPen, QColor

from vision.pipeline import VisionPipeline
try:
    from vision.ad_engine import EfficientADEngine as _EfficientADEngine
    _AD_ENGINE_OK = True
except (ImportError, RuntimeError):
    _EfficientADEngine = None  # type: ignore[assignment,misc]
    _AD_ENGINE_OK = False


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

    _ACTIVE   = "background:#4a9eff; color:#ffffff; font-size:11px; font-weight:bold; border-radius:3px; padding:2px 6px;"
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
    """

    mode_changed = pyqtSignal(str)

    def __init__(self, camera_panel, camera_id: int, pipeline: VisionPipeline, parent=None):
        super().__init__(parent)
        self.camera_panel = camera_panel
        self.camera_id = camera_id
        self.pipeline = pipeline

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(10)

        # ── Action buttons ──
        btn_row = QHBoxLayout()
        self.learn_btn = QPushButton("Learn")
        self.learn_btn.setObjectName("learn_btn")
        self.learn_btn.setMinimumHeight(34)

        self.reset_btn = QPushButton("Reset")
        self.reset_btn.setObjectName("reset_btn")
        self.reset_btn.setMinimumHeight(34)

        btn_row.addWidget(self.learn_btn)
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
        self.status_label = QLabel("Adjust sliders then click Learn.")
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

        # ── Template Preview ──
        tmpl_group = QGroupBox("Template Preview")
        tl = QVBoxLayout(tmpl_group)
        tl.setContentsMargins(8, 8, 8, 8)
        tl.setSpacing(4)

        self._tmpl_preview = QLabel("No template — run Learn first")
        self._tmpl_preview.setFixedSize(192, 108)
        self._tmpl_preview.setAlignment(Qt.AlignCenter)
        self._tmpl_preview.setWordWrap(True)
        self._tmpl_preview.setStyleSheet(
            "background-color: #111111; border: 1px dashed #444444;"
            "border-radius: 0px; color: #555555; font-size: 10px;"
        )
        tl.addWidget(self._tmpl_preview, alignment=Qt.AlignCenter)
        layout.addWidget(tmpl_group)

        layout.addStretch()

        # Connect buttons
        self.learn_btn.clicked.connect(self.on_learn)
        self.reset_btn.clicked.connect(self.on_reset)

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

    def _on_param_changed(self, _val: int):
        """Re-run learn live whenever a slider changes (if image is loaded)."""
        if self.camera_panel.original_image is not None:
            self.on_learn(silent=True)

    def on_learn(self, silent: bool = False):
        img = self.camera_panel.original_image
        if img is None:
            if not silent:
                self.status_label.setText(
                    "No image loaded. Drop a 640×480 image onto the camera view first."
                )
            return
        if not silent:
            self.status_label.setText("Running Learn…")
        result = self.pipeline.learn(img, self.get_params())
        if result is not None:
            self.camera_panel.set_overlay(result)
            self.mode_changed.emit("learn")
            if not silent:
                self.status_label.setText("Learn complete.")
            # Update transform label
            ref = self.pipeline.ref_centre
            dx, dy, angle = self.pipeline.last_transform
            if ref is not None:
                ref_txt = f"Ref centre: ({ref[0]:.0f}, {ref[1]:.0f}) px"
                delta_txt = f"Δ Translation: ({dx:+.1f}, {dy:+.1f}) px  |  Δ Rotation: {angle:+.1f}°"
                self.transform_label.setText(f"{ref_txt}\n{delta_txt}")
            # Update template preview
            self._update_template_preview(self.pipeline._template_gray)
        else:
            if not silent:
                self.status_label.setText("Learn failed — could not detect terminal outline.")
            self.transform_label.setText("")

    def _update_template_preview(self, gray):
        """Render the captured grayscale template crop in the preview label."""
        PREV_W, PREV_H = 192, 108
        if gray is None or gray.size == 0:
            self._tmpl_preview.setPixmap(QPixmap())
            self._tmpl_preview.setText("No template — run Learn first")
            self._tmpl_preview.setStyleSheet(
                "background-color: #111111; border: 1px dashed #444444;"
                "border-radius: 0px; color: #555555; font-size: 10px;"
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
        self._tmpl_preview.setPixmap(canvas)
        self._tmpl_preview.setText("")
        self._tmpl_preview.setStyleSheet(
            "background-color: #111111; border: 1px solid #555555; border-radius: 0px;"
        )

    def on_reset(self):
        self.pipeline.reset_reference()
        self.camera_panel.reset_overlay()
        self.mode_changed.emit("none")
        self.status_label.setText("Overlay cleared. Template reset.")
        self.transform_label.setText("")
        self._update_template_preview(None)


# ──────────────────────────────────────────────────────────────────────
# ROI tab — Draw ROI + defect detection sliders for one ROI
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
        roi_group = QGroupBox(f"Template Preview — ROI {roi_index + 1}")
        roi_inner = QVBoxLayout(roi_group)
        roi_inner.setContentsMargins(8, 8, 8, 8)
        roi_inner.setSpacing(6)

        self._preview = RoiPreviewLabel(roi_index)
        roi_inner.addWidget(self._preview, alignment=Qt.AlignCenter)

        self.draw_btn = QPushButton(f"Draw ROI {roi_index + 1}")
        self.draw_btn.setObjectName("draw_roi_btn")
        self.draw_btn.setMinimumHeight(30)
        roi_inner.addWidget(self.draw_btn)

        self._roi_status = QLabel("Not set — draw a region on the camera view")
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

        hint = QLabel(
            "Load an image with NO wire, then click Learn to\n"
            "capture the bare terminal as a reference template."
        )
        hint.setStyleSheet("color: #777777; font-size: 10px;")
        hint.setWordWrap(True)
        learn_inner.addWidget(hint)

        self.learn_no_wire_btn = QPushButton("Learn (No Wire)")
        self.learn_no_wire_btn.setObjectName("learn_no_wire_btn")
        self.learn_no_wire_btn.setMinimumHeight(30)
        learn_inner.addWidget(self.learn_no_wire_btn)

        self._learn_status = QLabel("No-wire template: NOT SET")
        self._learn_status.setStyleSheet("color: #884444; font-size: 10px; padding: 2px;")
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

        bl_hint = QLabel(
            "Click a button then click on the ROI preview to set that baseline.\n"
            "Cyan line = H baseline (wire height)\n"
            "Magenta line = V baseline (wire thickness)"
        )
        bl_hint.setStyleSheet("color: #777777; font-size: 10px;")
        bl_hint.setWordWrap(True)
        baseline_inner.addWidget(bl_hint)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        self.set_h_btn = QPushButton("Set H Baseline")
        self.set_h_btn.setMinimumHeight(28)
        self.set_h_btn.setToolTip("Click then click the preview to set the horizontal (height) baseline")
        self.set_v_btn = QPushButton("Set V Baseline")
        self.set_v_btn.setMinimumHeight(28)
        self.set_v_btn.setToolTip("Click then click the preview to set the vertical (thickness) baseline")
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
        wire_hint = QLabel(
            "Set the grayscale range of wire pixels using the histogram below."
        )
        wire_hint.setStyleSheet("color: #777777; font-size: 10px;")
        wire_hint.setWordWrap(True)
        wl.addWidget(wire_hint)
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

        cur_hint = QLabel(
            "Load an image WITH wire, then click Update to see\n"
            "the wire segmentation overlay and set baselines."
        )
        cur_hint.setStyleSheet("color: #777777; font-size: 10px;")
        cur_hint.setWordWrap(True)
        cur_inner.addWidget(cur_hint)

        self._current_preview = RoiPreviewLabel(roi_index)
        cur_inner.addWidget(self._current_preview, alignment=Qt.AlignCenter)

        self.update_preview_btn = QPushButton("Update Current Preview")
        self.update_preview_btn.setMinimumHeight(28)
        self.update_preview_btn.setToolTip(
            "Update the preview with the current camera image and wire threshold overlay"
        )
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
        self._roi_status.setText(f"Click and drag on Camera {self.camera_id} view…")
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
            self._learn_status.setStyleSheet("color: #44aa44; font-size: 10px; padding: 2px;")
            # Populate histogram with the template's grayscale distribution
            tmpl_gray = self.pipeline._roi_no_wire_template[self.roi_index]
            if tmpl_gray is not None:
                self._hist_widget.set_image(tmpl_gray)
                self._hist_widget.set_bounds(self.sl_hist_lower.value(), self.sl_hist_upper.value())
            # Show range-highlighted template preview
            self._update_template_preview()
        else:
            self._learn_status.setText(f"No-wire template: NOT SET — {msg}")
            self._learn_status.setStyleSheet("color: #884444; font-size: 10px; padding: 2px;")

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
            self._learn_status.setText("No-wire template: SET  ✓")
            self._learn_status.setStyleSheet("color: #44aa44; font-size: 10px; padding: 2px;")
        else:
            self._learn_status.setText("No-wire template: NOT SET")
            self._learn_status.setStyleSheet("color: #884444; font-size: 10px; padding: 2px;")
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
        self.setToolTip(
            "Grayscale histogram of the no-wire template.\n"
            "Cyan line = lower bound   Orange line = upper bound\n"
            "Green bars = pixels inside the selected range."
        )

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
# ROI preview label (interactive — supports H/V baseline drawing)
# ──────────────────────────────────────────────────────────────────────

class RoiPreviewLabel(QLabel):
    PREVIEW_W = 192
    PREVIEW_H = 108

    # Emits normalized fraction [0,1] within the ROI crop
    baseline_h_set = pyqtSignal(float)   # y fraction → horizontal line
    baseline_v_set = pyqtSignal(float)   # x fraction → vertical line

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
        self.setText(f"ROI {self.roi_index + 1} — not set")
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
            pen = QPen(QColor(0, 255, 255), 1)   # cyan — H baseline
            painter.setPen(pen)
            painter.drawLine(0, self._baseline_h_px, self.PREVIEW_W - 1, self._baseline_h_px)
        if self._baseline_v_px is not None:
            pen = QPen(QColor(255, 0, 255), 1)   # magenta — V baseline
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
        roi1_group = QGroupBox("ROI 1 — Wire Measurement")
        r1l = QVBoxLayout(roi1_group)
        r1l.setContentsMargins(10, 10, 10, 8)
        r1l.setSpacing(5)
        r1l.addWidget(_section_label("Wire measurement in ROI 1", "#777777"))
        self.chk_roi1_wire = QCheckBox("Wire Measurement (H + V)")
        self.chk_roi1_wire.setChecked(True)
        r1l.addWidget(self.chk_roi1_wire)
        layout.addWidget(roi1_group)

        roi2_group = QGroupBox("ROI 2 — Wire Measurement")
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

    def __init__(self, camera_panel, camera_id: int, pipeline: VisionPipeline,
                 criteria_tab: "CriteriaTab", roi_tabs: list = None, parent=None):
        super().__init__(parent)
        self.camera_panel = camera_panel
        self.camera_id = camera_id
        self.pipeline = pipeline
        self.criteria_tab = criteria_tab
        self._roi_tabs = roi_tabs or []  # RoiTab instances to refresh after inspect

        # Connect ROI signal once
        self.camera_panel.roi_drawn.connect(self._on_roi_drawn)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        # ── Action buttons ──
        action_group = QGroupBox("Actions")
        action_layout = QVBoxLayout(action_group)
        action_layout.setSpacing(6)

        self.inspect_btn = QPushButton("Inspect")
        self.inspect_btn.setObjectName("inspect_btn")
        self.inspect_btn.setToolTip("Run inspection using only the checked criteria")

        self.reset_btn = QPushButton("Reset")
        self.reset_btn.setObjectName("reset_btn")
        self.reset_btn.setToolTip("Remove all overlays and restore original image")

        for btn in (self.inspect_btn, self.reset_btn):
            btn.setMinimumHeight(34)
            action_layout.addWidget(btn)

        self.inspect_btn.clicked.connect(self.on_inspect)
        self.reset_btn.clicked.connect(self.on_reset)

        layout.addWidget(action_group)

        # ── ROI previews ──
        self._roi_previews = []
        for i in range(2):
            group, preview = self._build_roi_group(i)
            self._roi_previews.append(preview)
            layout.addWidget(group)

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

        self._template_transform_label = QLabel("—")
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
            lbl = QLabel("—")
            lbl.setStyleSheet("color: #aaaaaa; font-size: 10px;")
            lbl.setWordWrap(True)
            tg_layout.addWidget(hdr)
            tg_layout.addWidget(lbl)
            self._roi_transform_labels.append(lbl)

        layout.addWidget(transform_group)

        layout.addStretch()

    # ------------------------------------------------------------------
    # ROI preview-only group (no Draw ROI button — that lives in RoiTab)
    # ------------------------------------------------------------------

    def _build_roi_group(self, roi_index: int):
        label_num = roi_index + 1
        group = QGroupBox(f"ROI {label_num} Preview")
        layout = QVBoxLayout(group)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(4)

        preview = RoiPreviewLabel(roi_index)
        layout.addWidget(preview, alignment=Qt.AlignCenter)

        hint = QLabel(f"Define in ROI {label_num} tab")
        hint.setStyleSheet("color: #555555; font-size: 10px;")
        hint.setAlignment(Qt.AlignCenter)
        layout.addWidget(hint)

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
        if self._rb_ad.isChecked():
            self._run_inspect_ad()
            return
        img = self.camera_panel.original_image
        if img is None:
            if not silent:
                self.status_label.setText(
                    "No image loaded — drop a 640×480 image onto the camera view first."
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
                    "No ROIs defined — draw a region in the ROI 1 or ROI 2 tab first."
                )
            return
        if not silent:
            self.status_label.setText("Running Inspection pipeline…")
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
            self._template_transform_label.setText("No template — run Learn first")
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
                lbl.setText("—")
        # Refresh transform displays in ROI tabs
        for tab in self._roi_tabs:
            tab.refresh_transform()

    def _run_inspect_ad(self):
        """Run Anomaly Detection inspection."""
        img = self.camera_panel.original_image
        if img is None:
            self.status_label.setText(
                "No image loaded — drop a 640×480 image onto the camera view first."
            )
            return
        self.status_label.setText("Running AD Inspection…")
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
        self._template_transform_label.setText("—")
        for lbl in self._roi_transform_labels:
            lbl.setText("—")
# ──────────────────────────────────────────────────────────────────────
# AD sub-tabs — background training worker
# ──────────────────────────────────────────────────────────────────────

class _TrainWorker(QThread):
    """Run EfficientADEngine.train() off the UI thread."""
    progress = pyqtSignal(int, int)    # (epoch_done, total)
    finished = pyqtSignal(bool, str)   # (success, message)

    def __init__(self, engine, crops, n_epochs, parent=None):
        super().__init__(parent)
        self._engine   = engine
        self._crops    = crops
        self._n_epochs = n_epochs

    def run(self):
        try:
            self._engine.clear_crops()
            for c in self._crops:
                self._engine.add_crop(c)
            self._engine.train(
                n_epochs=self._n_epochs,
                progress_cb=lambda e, t: self.progress.emit(e, t),
            )
            self.finished.emit(
                True,
                f"Trained: {len(self._crops)} crops × "
                f"{self._n_epochs} epochs "
                f"[{self._engine.device_name}]",
            )
        except Exception as exc:
            self.finished.emit(False, f"Training error: {exc}")


# ──────────────────────────────────────────────────────────────────────

class SIADTab(QWidget):
    """EfficientAD student-teacher anomaly detection tab (AD sub-tab)."""

    _SS_OK  = "color: #44bb44; font-size: 10px; padding: 2px;"
    _SS_BAD = "color: #884444; font-size: 10px; padding: 2px;"
    _SS_MID = "color: #bbaa44; font-size: 10px; padding: 2px;"

    def __init__(self, camera_panel, camera_id: int,
                 pipeline: VisionPipeline, parent=None):
        super().__init__(parent)
        self.camera_panel = camera_panel
        self.camera_id    = camera_id
        self.pipeline     = pipeline
        self._samples: list = []          # BGR ndarray crops for training
        self._worker = None               # _TrainWorker | None

        # Create engine if torch is available
        if _AD_ENGINE_OK:
            try:
                self._engine = _EfficientADEngine()
            except RuntimeError:
                self._engine = None
        else:
            self._engine = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        # ── Header ──
        hdr = QLabel("\u26a1 EfficientAD \u2014 Student-Teacher Anomaly Detection")
        hdr.setStyleSheet("font-size: 12px; font-weight: bold; color: #dddddd;")
        layout.addWidget(hdr)

        desc = QLabel(
            "A frozen pretrained ResNet-18 acts as the teacher. "
            "A small student CNN is trained to mimic it on your good images. "
            "High student\u2013teacher disagreement at inference \u2192 anomaly."
        )
        desc.setStyleSheet("color: #888888; font-size: 10px;")
        desc.setWordWrap(True)
        layout.addWidget(desc)

        if self._engine is None:
            warn = QLabel(
                "\u26a0  torch / torchvision not installed.\n"
                "Run:  pip install torch torchvision"
            )
            warn.setStyleSheet("color: #cc6622; font-size: 10px; padding: 4px;")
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
        ref_hint = QLabel(
            "Add defect-free images (or ROI crops) here.\n"
            f"Minimum {min_n} images required before training."
        )
        ref_hint.setStyleSheet("color: #777777; font-size: 10px;")
        ref_hint.setWordWrap(True)
        rg.addWidget(ref_hint)
        self._sample_count_lbl = QLabel("Good images: 0")
        self._sample_count_lbl.setStyleSheet("color: #aaaaaa; font-size: 10px;")
        rg.addWidget(self._sample_count_lbl)
        add_btn = QPushButton("Add Current Frame / ROI Crops")
        add_btn.setMinimumHeight(28)
        add_btn.clicked.connect(self._on_add_sample)
        add_btn.setEnabled(self._engine is not None)
        rg.addWidget(add_btn)
        clr_btn = QPushButton("Clear Reference Bank")
        clr_btn.setMinimumHeight(28)
        clr_btn.clicked.connect(self._on_clear_samples)
        clr_btn.setEnabled(self._engine is not None)
        rg.addWidget(clr_btn)
        layout.addWidget(ref_grp)

        # ── Training ──
        train_grp = QGroupBox("Training")
        tng = QVBoxLayout(train_grp)
        tng.setContentsMargins(8, 8, 8, 8); tng.setSpacing(5)
        self._sl_epochs = LabeledSlider("Epochs", 10, 200, 50)
        self._sl_epochs.setToolTip(
            "Number of training epochs (more \u2192 better fit, slower).")
        tng.addWidget(self._sl_epochs)
        self._train_btn = QPushButton("\u25b6  Train EfficientAD")
        self._train_btn.setMinimumHeight(32)
        self._train_btn.clicked.connect(self._on_train)
        self._train_btn.setEnabled(False)
        tng.addWidget(self._train_btn)
        self._progress = QProgressBar()
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        self._progress.setVisible(False)
        self._progress.setFixedHeight(14)
        tng.addWidget(self._progress)
        self._train_status = QLabel("Status: not trained")
        self._train_status.setStyleSheet(self._SS_BAD)
        self._train_status.setWordWrap(True)
        tng.addWidget(self._train_status)
        layout.addWidget(train_grp)

        # ── Model persistence ──
        persist_grp = QGroupBox("Model File")
        pg = QHBoxLayout(persist_grp)
        pg.setContentsMargins(8, 8, 8, 8); pg.setSpacing(6)
        save_btn = QPushButton("Save .pt")
        save_btn.setMinimumHeight(28)
        save_btn.clicked.connect(self._on_save)
        load_btn = QPushButton("Load .pt")
        load_btn.setMinimumHeight(28)
        load_btn.clicked.connect(self._on_load)
        pg.addWidget(save_btn); pg.addWidget(load_btn)
        layout.addWidget(persist_grp)

        # ── Inference ──
        infer_grp = QGroupBox("Inspection")
        ig = QVBoxLayout(infer_grp)
        ig.setContentsMargins(8, 8, 8, 8); ig.setSpacing(5)
        self.sl_threshold = LabeledSlider("Threshold", 0, 100, 50)
        self.sl_threshold.setToolTip(
            "Anomaly score above this value is FAIL (0\u2013100 maps to 0.00\u20131.00).")
        ig.addWidget(self.sl_threshold)
        self.run_btn = QPushButton("\ud83d\udd0d  Run EfficientAD Inspection")
        self.run_btn.setObjectName("inspect_btn")
        self.run_btn.setMinimumHeight(34)
        self.run_btn.clicked.connect(self._on_run)
        self.run_btn.setEnabled(False)
        ig.addWidget(self.run_btn)
        layout.addWidget(infer_grp)

        self.status_label = QLabel("Ready.")
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("color: #aaaaaa; font-size: 10px;")
        layout.addWidget(self.status_label)

        layout.addStretch()

    # ── helpers ──

    def _refresh_ui(self):
        """Sync button states and labels with current engine state."""
        if self._engine is None:
            return
        n = len(self._samples)
        min_n = self._engine.MIN_IMAGES
        self._sample_count_lbl.setText(f"Good images: {n}")
        can_train = (n >= min_n) and (self._worker is None)
        self._train_btn.setEnabled(can_train)
        if not can_train and n < min_n:
            self._train_btn.setToolTip(f"Need \u2265 {min_n} images (have {n}).")
        if self._engine.trained:
            self._train_status.setText(
                f"Trained: {self._engine.n_crops_trained} crops \u00d7 "
                f"{self._engine.n_epochs_done} epochs  "
                f"[{self._engine.device_name}]"
            )
            self._train_status.setStyleSheet(self._SS_OK)
            self.run_btn.setEnabled(True)
        else:
            self._train_status.setText("Status: not trained")
            self._train_status.setStyleSheet(self._SS_BAD)
            self.run_btn.setEnabled(False)

    # ── slots ──

    def _on_add_sample(self):
        img = self.camera_panel.original_image
        if img is None:
            self.status_label.setText("No image loaded.")
            return
        rois = self.camera_panel.rois
        added = 0
        for r in rois:
            if r is None:
                continue
            crop = img[r.y():r.y() + r.height(), r.x():r.x() + r.width()]
            if crop.size > 0:
                self._samples.append(crop.copy())
                added += 1
        if added == 0:
            # No ROIs defined — use the full frame
            self._samples.append(img.copy())
            added = 1
        self._refresh_ui()
        self.status_label.setText(
            f"Added {added} crop(s). Bank total: {len(self._samples)}.")

    def _on_clear_samples(self):
        self._samples.clear()
        if self._engine is not None:
            self._engine.clear_crops()
        self._refresh_ui()
        self.status_label.setText("Reference bank cleared.")

    def _on_train(self):
        if self._engine is None or self._worker is not None:
            return
        n_epochs = self._sl_epochs.value()
        self._train_btn.setEnabled(False)
        self._progress.setValue(0)
        self._progress.setVisible(True)
        self._train_status.setText("Training\u2026")
        self._train_status.setStyleSheet(self._SS_MID)
        self._worker = _TrainWorker(
            self._engine, list(self._samples), n_epochs, parent=self
        )
        self._worker.progress.connect(self._on_train_progress)
        self._worker.finished.connect(self._on_train_finished)
        self._worker.start()

    def _on_train_progress(self, done: int, total: int):
        self._progress.setValue(int(done * 100 / total))
        self._train_status.setText(f"Training\u2026 epoch {done}/{total}")

    def _on_train_finished(self, success: bool, msg: str):
        self._progress.setVisible(False)
        self._worker = None
        self.status_label.setText(msg)
        if success:
            self._train_status.setText(msg)
            self._train_status.setStyleSheet(self._SS_OK)
        else:
            self._train_status.setText(f"Failed: {msg}")
            self._train_status.setStyleSheet(self._SS_BAD)
        self._refresh_ui()

    def _on_save(self):
        if self._engine is None or not self._engine.trained:
            self.status_label.setText("Nothing to save \u2014 train first.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save EfficientAD Model", "efficientad_model.pt",
            "PyTorch checkpoint (*.pt)"
        )
        if not path:
            return
        try:
            self._engine.save(path)
            self.status_label.setText(f"Model saved: {path}")
        except Exception as exc:
            self.status_label.setText(f"Save error: {exc}")

    def _on_load(self):
        if self._engine is None:
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Load EfficientAD Model", "",
            "PyTorch checkpoint (*.pt)"
        )
        if not path:
            return
        try:
            self._engine.load(path)
            self._refresh_ui()
            self.status_label.setText(f"Model loaded: {path}")
        except Exception as exc:
            self.status_label.setText(f"Load error: {exc}")

    def _on_run(self):
        img = self.camera_panel.original_image
        if img is None:
            self.status_label.setText(
                "No image loaded \u2014 drop an image onto the camera view first.")
            return
        self.status_label.setText("Running EfficientAD\u2026")
        t0 = time.perf_counter()
        result_img, report, abs_rois = self.pipeline.inspect_siad(
            img, self.camera_panel.rois,
            engine=self._engine,
            threshold=self.sl_threshold.value() / 100.0,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000
        if result_img is not None:
            _draw_inspection_time(result_img, elapsed_ms)
            self.camera_panel.set_overlay(result_img)
        self.status_label.setText(report or "EfficientAD complete.")


class MIADTab(QWidget):
    """Multiple-Image / Multi-View Anomaly Detection (MIAD) configuration & run tab.

    Placeholder — wire up a real model in pipeline.inspect_miad() when ready.
    """

    def __init__(self, camera_panel, camera_id: int,
                 pipeline: VisionPipeline, parent=None):
        super().__init__(parent)
        self.camera_panel = camera_panel
        self.camera_id    = camera_id
        self.pipeline     = pipeline
        self._ref_images: list = []   # list of np.ndarray — reference set

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        # ── Header ──
        hdr = QLabel("Multiple-Image Anomaly Detection (MIAD)")
        hdr.setStyleSheet("font-size: 12px; font-weight: bold; color: #dddddd;")
        layout.addWidget(hdr)

        desc = QLabel(
            "Builds a reference distribution from multiple good images before "
            "flagging anomalies.\n"
            "Typical backends: PatchCore memory bank · MVTec-AD multi-view."
        )
        desc.setStyleSheet("color: #888888; font-size: 10px;")
        desc.setWordWrap(True)
        layout.addWidget(desc)

        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet("color: #333333;")
        layout.addWidget(sep)

        # ── Reference image bank ──
        ref_group = QGroupBox("Reference Image Bank")
        rg = QVBoxLayout(ref_group)
        rg.setContentsMargins(8, 8, 8, 8)
        rg.setSpacing(6)
        ref_hint = QLabel(
            "Add good (defect-free) images to build the reference distribution.\n"
            "Then train / update the model memory bank."
        )
        ref_hint.setStyleSheet("color: #777777; font-size: 10px;")
        ref_hint.setWordWrap(True)
        rg.addWidget(ref_hint)
        self._ref_count_label = QLabel("Reference images: 0")
        self._ref_count_label.setStyleSheet("color: #aaaaaa; font-size: 10px;")
        rg.addWidget(self._ref_count_label)
        add_ref_btn = QPushButton("Add Current Image to Reference Bank")
        add_ref_btn.setMinimumHeight(28)
        add_ref_btn.clicked.connect(self._on_add_ref)
        rg.addWidget(add_ref_btn)
        clear_ref_btn = QPushButton("Clear Reference Bank")
        clear_ref_btn.setMinimumHeight(28)
        clear_ref_btn.clicked.connect(self._on_clear_ref)
        rg.addWidget(clear_ref_btn)
        layout.addWidget(ref_group)

        # ── Model ──
        model_group = QGroupBox("Model")
        mg = QVBoxLayout(model_group)
        mg.setContentsMargins(8, 8, 8, 8)
        mg.setSpacing(6)
        model_hint = QLabel(
            "Load a trained MIAD model, or build a memory bank from the "
            "reference images above."
        )
        model_hint.setStyleSheet("color: #777777; font-size: 10px;")
        model_hint.setWordWrap(True)
        mg.addWidget(model_hint)
        self._model_status = QLabel("Model: not loaded")
        self._model_status.setStyleSheet("color: #884444; font-size: 10px; padding: 2px;")
        mg.addWidget(self._model_status)
        layout.addWidget(model_group)

        # ── Threshold ──
        thresh_group = QGroupBox("Anomaly Score Threshold")
        tg = QVBoxLayout(thresh_group)
        tg.setContentsMargins(8, 8, 8, 8)
        tg.setSpacing(4)
        self.sl_threshold = LabeledSlider("Threshold", 0, 100, 50)
        self.sl_threshold.setToolTip(
            "Pixels with anomaly score above this threshold are flagged.")
        tg.addWidget(self.sl_threshold)
        layout.addWidget(thresh_group)

        # ── Run button ──
        self.run_btn = QPushButton("Run MIAD Inspection")
        self.run_btn.setObjectName("inspect_btn")
        self.run_btn.setMinimumHeight(34)
        self.run_btn.clicked.connect(self._on_run)
        layout.addWidget(self.run_btn)

        self.status_label = QLabel("Ready.")
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("color: #aaaaaa; font-size: 10px;")
        layout.addWidget(self.status_label)

        layout.addStretch()

    def _on_add_ref(self):
        img = self.camera_panel.original_image
        if img is None:
            self.status_label.setText("No image loaded.")
            return
        self._ref_images.append(img.copy())
        self._ref_count_label.setText(
            f"Reference images: {len(self._ref_images)}")
        self.status_label.setText(
            f"Added image #{len(self._ref_images)} to reference bank.")

    def _on_clear_ref(self):
        self._ref_images.clear()
        self._ref_count_label.setText("Reference images: 0")
        self.status_label.setText("Reference bank cleared.")

    def _on_run(self):
        img = self.camera_panel.original_image
        if img is None:
            self.status_label.setText(
                "No image loaded — drop an image onto the camera view first.")
            return
        self.status_label.setText("Running MIAD\u2026")
        t0 = time.perf_counter()
        result_img, report, abs_rois = self.pipeline.inspect_miad(
            img, self.camera_panel.rois,
            ref_images=self._ref_images,
            threshold=self.sl_threshold.value() / 100.0,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000
        if result_img is not None:
            _draw_inspection_time(result_img, elapsed_ms)
            self.camera_panel.set_overlay(result_img)
        self.status_label.setText(report or "MIAD complete.")


# ──────────────────────────────────────────────────────────────────────

class CameraTab(QWidget):
    def __init__(self, camera_panel, camera_id: int, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        # One shared pipeline — Learn params and ROI defect params persist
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

        # ── Inspection first ──
        self.inspection_tab = InspectionTab(camera_panel, camera_id, self.pipeline, self.criteria,
                                            roi_tabs=[roi1, roi2])
        sub_tabs.addTab(
            _wrap(self.inspection_tab),
            "Inspection",
        )

        # ── Remaining tabs ──
        self.learn_tab = LearnTab(camera_panel, camera_id, self.pipeline)
        sub_tabs.addTab(_wrap(self.learn_tab), "Learn")
        sub_tabs.addTab(_wrap(roi1), "ROI 1")
        sub_tabs.addTab(_wrap(roi2), "ROI 2")
        sub_tabs.addTab(_wrap(self.criteria), "Criteria")
        sub_tabs.addTab(
            _wrap(SIADTab(camera_panel, camera_id, self.pipeline)), "AD")
        sub_tabs.addTab(
            _wrap(MIADTab(camera_panel, camera_id, self.pipeline)), "AD1")

        self.learn_tab.mode_changed.connect(self._on_learn_mode_changed)
        self.inspection_tab.mode_changed.connect(self._on_inspect_mode_changed)

        layout.addWidget(sub_tabs)

    def _on_learn_mode_changed(self, mode: str):
        self._learn_live_enabled = mode == "learn"

    def _on_inspect_mode_changed(self, mode: str):
        self._inspect_live_enabled = mode == "inspect"

    def process_live_frame(self):
        if self._inspect_live_enabled:
            self.inspection_tab._run_inspect(silent=True)
        elif self._learn_live_enabled:
            self.learn_tab.on_learn(silent=True)


# ──────────────────────────────────────────────────────────────────────
# Dual-camera inspection tab
# ──────────────────────────────────────────────────────────────────────

class DualInspectionTab(QWidget):
    mode_changed = pyqtSignal(str)

    """
    Top-level Inspection tab — runs vision on both cameras simultaneously
    and shows ROI previews for both.
    """

    def __init__(self,
                 cam1_panel, pipeline1: VisionPipeline, criteria1: CriteriaTab,
                 cam2_panel, pipeline2: VisionPipeline, criteria2: CriteriaTab,
                 parent=None):
        super().__init__(parent)
        self._cams = [
            (cam1_panel, pipeline1, criteria1),
            (cam2_panel, pipeline2, criteria2),
        ]

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        # ── Action buttons ──
        action_group = QGroupBox("Actions")
        action_layout = QHBoxLayout(action_group)
        action_layout.setSpacing(8)

        self.inspect_btn = QPushButton("Inspect All")
        self.inspect_btn.setObjectName("inspect_btn")
        self.inspect_btn.setMinimumHeight(34)
        self.inspect_btn.setToolTip("Run inspection on both cameras simultaneously")

        self.reset_btn = QPushButton("Reset All")
        self.reset_btn.setObjectName("reset_btn")
        self.reset_btn.setMinimumHeight(34)
        self.reset_btn.setToolTip("Reset overlays and ROI boxes on both cameras")

        action_layout.addWidget(self.inspect_btn)
        action_layout.addWidget(self.reset_btn)
        layout.addWidget(action_group)

        # ── ROI previews per camera ──
        self._roi_previews = [[], []]   # [cam_idx][roi_idx]
        for cam_idx, (cam_panel, _, _) in enumerate(self._cams):
            cam_num = cam_idx + 1
            cam_group = QGroupBox(f"Camera {cam_num}")
            cam_layout = QVBoxLayout(cam_group)
            cam_layout.setContentsMargins(8, 8, 8, 8)
            cam_layout.setSpacing(6)

            roi_row = QHBoxLayout()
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

            cam_layout.addLayout(roi_row)
            layout.addWidget(cam_group)

            # Update previews when an ROI is drawn on this camera
            cam_panel.roi_drawn.connect(
                lambda cid, ridx, rect, ci=cam_idx, cp=cam_panel:
                    self._on_roi_drawn(ci, cp, ridx)
            )

        # ── Status ──
        self.status_label = QLabel("Ready.")
        self.status_label.setObjectName("status_label")
        self.status_label.setWordWrap(True)
        self.status_label.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.status_label.setMinimumHeight(60)
        layout.addWidget(self.status_label)

        layout.addStretch()

        self.inspect_btn.clicked.connect(self.on_inspect_all)
        self.reset_btn.clicked.connect(self.on_reset_all)

    # ------------------------------------------------------------------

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
        for cam_idx, (cam_panel, pipeline, criteria_tab) in enumerate(self._cams):
            cam_num = cam_idx + 1
            img = cam_panel.original_image
            if img is None:
                reports.append(f"Camera {cam_num}: No image loaded.")
                continue
            has_rois = (
                any(r is not None for r in cam_panel.rois)
                or pipeline.has_roi_defined
            )
            if not has_rois:
                reports.append(f"Camera {cam_num}: No ROIs defined.")
                continue
            t0 = time.perf_counter()
            result_img, report, abs_rois = pipeline.inspect(
                img, cam_panel.rois, criteria_tab.get_enabled_checks()
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000
            if result_img is not None:
                _draw_inspection_time(result_img, elapsed_ms)
                cam_panel.set_overlay(result_img)
            # abs_rois: list of (cx, cy, w, h, angle) or None per slot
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
            reports.append(f"Camera {cam_num}: {report or 'OK'}")
        if not silent:
            self.status_label.setText("\n".join(reports))
        self.mode_changed.emit("dual-inspect")

    def on_reset_all(self):
        for cam_panel, _, _ in self._cams:
            cam_panel.reset_overlay()
        self.status_label.setText("Both cameras reset.")
        self.mode_changed.emit("none")


# ──────────────────────────────────────────────────────────────────────
# Main right-panel widget
# ──────────────────────────────────────────────────────────────────────

class _RecipePlaceholder(QWidget):
    """Recipe management tab — list with Create / Edit / Delete actions."""

    def __init__(self, parent=None):
        super().__init__(parent)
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
            "  background-color: #2e4a6e;"
            "  color: #ffffff;"
            "}"
            "QListWidget::item:hover {"
            "  background-color: #2a2a2a;"
            "}"
        )
        layout.addWidget(self._list, stretch=1)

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

        # ── Load button (full-width, below action row) ──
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
        layout.addWidget(self._btn_load)

        # ── Connections ──
        self._list.itemSelectionChanged.connect(self._on_selection_changed)
        self._btn_create.clicked.connect(self._on_create)
        self._btn_edit.clicked.connect(self._on_edit)
        self._btn_delete.clicked.connect(self._on_delete)
        self._btn_load.clicked.connect(self._on_load)

    # ------------------------------------------------------------------

    def _on_selection_changed(self):
        has = bool(self._list.selectedItems())
        self._btn_edit.setEnabled(has)
        self._btn_delete.setEnabled(has)
        self._btn_load.setEnabled(has)

    def _on_create(self):
        name, ok = QInputDialog.getText(self, "New Recipe", "Recipe name:")
        if ok and name.strip():
            name = name.strip()
            self._list.addItem(QListWidgetItem(name))
            self._list.setCurrentRow(self._list.count() - 1)

    def _on_edit(self):
        item = self._list.currentItem()
        if item is None:
            return
        name, ok = QInputDialog.getText(self, "Rename Recipe", "New name:", text=item.text())
        if ok and name.strip():
            item.setText(name.strip())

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
            self._list.takeItem(self._list.row(item))

    def _on_load(self):
        item = self._list.currentItem()
        if item is None:
            return
        QMessageBox.information(
            self, "Load Recipe",
            f'Recipe "{item.text()}" loaded.\n\n(Full load behaviour not yet implemented.)',
        )


# ──────────────────────────────────────────────────────────────────────

class SettingsPanel(QWidget):
    def __init__(self, camera1_panel, camera2_panel, parent=None):
        super().__init__(parent)
        self.setMinimumWidth(420)
        self.setMaximumWidth(700)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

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
        )

        tabs = QTabWidget()
        tabs.addTab(_scroll(self.dual_tab), "Inspection")
        tabs.addTab(self.cam1_tab, "Camera 1")
        tabs.addTab(self.cam2_tab, "Camera 2")
        tabs.addTab(_RecipePlaceholder(), "Recipe")

        layout.addWidget(tabs)

        self.dual_tab.mode_changed.connect(self._on_dual_mode_changed)
        camera1_panel.image_loaded.connect(self._on_frame_loaded)
        camera2_panel.image_loaded.connect(self._on_frame_loaded)

    def _on_dual_mode_changed(self, mode: str):
        self._dual_live_enabled = mode == "dual-inspect"

    def _on_frame_loaded(self, camera_id: int):
        if self._dual_live_enabled:
            self.dual_tab._run_inspect_all(silent=True)
            return
        if camera_id == 1:
            self.cam1_tab.process_live_frame()
        elif camera_id == 2:
            self.cam2_tab.process_live_frame()
