import cv2
import numpy as np
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QTabWidget,
    QPushButton, QLabel, QGroupBox, QScrollArea, QSlider, QCheckBox, QFrame,
    QListWidget, QListWidgetItem, QInputDialog, QMessageBox,
)
from PyQt5.QtCore import Qt, QRect, pyqtSignal
from PyQt5.QtGui import QPixmap, QImage, QFont

from vision.pipeline import VisionPipeline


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
        self.status_label.setText("Overlay cleared. Template reset.")
        self.transform_label.setText("")
        self._update_template_preview(None)


# ──────────────────────────────────────────────────────────────────────
# ROI tab — Draw ROI + defect detection sliders for one ROI
# ──────────────────────────────────────────────────────────────────────

class RoiTab(QWidget):
    """
    Per-ROI tab: Draw ROI button, live preview, and per-defect tuning sliders.
    ROI is automatically clipped to the terminal outline bbox from Learn.
    Defect params are pushed to the shared pipeline on every slider change.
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

        # ── ROI draw group ──
        roi_group = QGroupBox(f"Region of Interest {roi_index + 1}")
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
        self._roi_status.setStyleSheet(
            "color: #555555; font-size: 10px; padding: 2px;"
        )
        self._roi_status.setWordWrap(True)
        roi_inner.addWidget(self._roi_status)

        self._transform_label = QLabel("")
        self._transform_label.setStyleSheet(
            "color: #777777; font-size: 10px; padding: 2px;"
        )
        self._transform_label.setWordWrap(True)
        roi_inner.addWidget(self._transform_label)

        layout.addWidget(roi_group)

        if roi_index == 0:
            # ── Contamination sliders ──
            contam_group = QGroupBox("Contamination Detection")
            cl = QVBoxLayout(contam_group)
            cl.setContentsMargins(10, 10, 10, 10)
            cl.setSpacing(7)

            self.sl_dark_thresh = LabeledSlider("Dark pixel threshold", 10, 120, 45)
            self.sl_texture_pct = LabeledSlider("Texture sensitivity",   70,  99, 87, unit="%")
            self.sl_contam_min  = LabeledSlider("Min area (px)",          10, 500, 60)

            for sl in (self.sl_dark_thresh, self.sl_texture_pct, self.sl_contam_min):
                cl.addWidget(sl)
            layout.addWidget(contam_group)

            # ── Corrosion sliders ──
            corr_group = QGroupBox("Corrosion Detection")
            corl = QVBoxLayout(corr_group)
            corl.setContentsMargins(10, 10, 10, 10)
            corl.setSpacing(7)

            self.sl_corr_min    = LabeledSlider("Min area (px)",         10, 500, 120)
            self.sl_hue_expand  = LabeledSlider("Hue range expansion",    0,  30,   0)

            for sl in (self.sl_corr_min, self.sl_hue_expand):
                corl.addWidget(sl)
            layout.addWidget(corr_group)

            # ── Scratch sliders ──
            scratch_group = QGroupBox("Scratch Detection")
            scl = QVBoxLayout(scratch_group)
            scl.setContentsMargins(10, 10, 10, 10)
            scl.setSpacing(7)

            self.sl_scratch_aspect = LabeledSlider("Min aspect ratio ×10", 20, 80, 35)
            self.sl_scratch_min    = LabeledSlider("Min area (px)",          5, 200, 30)

            for sl in (self.sl_scratch_aspect, self.sl_scratch_min):
                scl.addWidget(sl)
            layout.addWidget(scratch_group)

            active_sliders = (
                self.sl_dark_thresh, self.sl_texture_pct, self.sl_contam_min,
                self.sl_corr_min,    self.sl_hue_expand,
                self.sl_scratch_aspect, self.sl_scratch_min,
            )

        else:
            # ── Wire Presence sliders (ROI 2 only) ──
            wire_group = QGroupBox("Wire Presence Detection")
            wl = QVBoxLayout(wire_group)
            wl.setContentsMargins(10, 10, 10, 10)
            wl.setSpacing(7)

            hint = QLabel(
                "Measures how much wire fills this region.\n"
                "Pixels darker than the threshold are counted as wire."
            )
            hint.setStyleSheet("color: #777777; font-size: 10px;")
            hint.setWordWrap(True)
            wl.addWidget(hint)

            self.sl_wire_thresh    = LabeledSlider("Wire threshold",  10, 220, 80)
            self.sl_min_coverage   = LabeledSlider("Min coverage",     1, 100, 10, unit="%")

            for sl in (self.sl_wire_thresh, self.sl_min_coverage):
                wl.addWidget(sl)
            layout.addWidget(wire_group)

            active_sliders = (self.sl_wire_thresh, self.sl_min_coverage)

        layout.addStretch()

        # ── Connections ──
        self.draw_btn.clicked.connect(self._start_roi)
        self.camera_panel.roi_drawn.connect(self._on_roi_drawn)

        for sl in active_sliders:
            sl.value_changed.connect(self._on_param_changed)

        # Push initial defaults
        self.pipeline.set_roi_defect_params(self.roi_index, self.get_defect_params())

    # ------------------------------------------------------------------

    def get_defect_params(self) -> dict:
        if self.roi_index == 0:
            return {
                "dark_thresh":      self.sl_dark_thresh.value(),
                "texture_pct":      self.sl_texture_pct.value(),
                "contam_min_px":    self.sl_contam_min.value(),
                "corr_min_px":      self.sl_corr_min.value(),
                "hue_expand":       self.sl_hue_expand.value(),
                "min_aspect":       self.sl_scratch_aspect.value() / 10.0,
                "scratch_min_area": self.sl_scratch_min.value(),
            }
        else:
            return {
                "wire_thresh":      self.sl_wire_thresh.value(),
                "min_coverage_pct": self.sl_min_coverage.value(),
            }

    def _start_roi(self):
        self.camera_panel.start_roi_drawing(self.roi_index)
        self._roi_status.setText(
            f"Click and drag on Camera {self.camera_id} view…"
        )
        self._roi_status.setStyleSheet(
            "color: #aaaaaa; font-size: 10px; padding: 2px;"
        )

    def _on_roi_drawn(self, camera_id: int, roi_index: int, rect: QRect):
        if camera_id != self.camera_id or roi_index != self.roi_index:
            return

        # Clip ROI to terminal bounding box so it stays on the terminal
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
            # Store pixel offsets from terminal centre — used for rotation-aware
            # re-projection during Inspect (matched with template matching).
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
            # No template yet — no re-projection possible
            self.pipeline.set_roi_relative(self.roi_index, None)

        crop = self.camera_panel.get_roi_crop(self.roi_index)
        self._preview.update_from_image(crop)

        # Show locked offset from template centre
        rel = self.pipeline._roi_relative[self.roi_index]
        if rel is not None:
            rel_cx, rel_cy, w_px, h_px = rel
            self._transform_label.setText(
                f"Offset from template centre: ({rel_cx:+.1f}, {rel_cy:+.1f}) px"
            )
        else:
            self._transform_label.setText("")

        bound_note = " (locked to template)" if bbox is not None else ""
        self._roi_status.setText(
            f"{rect.width()} \u00d7 {rect.height()} px{bound_note}"
        )
        self._roi_status.setStyleSheet(
            "color: #aaaaaa; font-size: 10px; padding: 2px;"
        )

        self.pipeline.set_roi_defect_params(self.roi_index, self.get_defect_params())

    def _on_param_changed(self, _: int):
        self.pipeline.set_roi_defect_params(self.roi_index, self.get_defect_params())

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


# ──────────────────────────────────────────────────────────────────────
# ROI preview label
# ──────────────────────────────────────────────────────────────────────

class RoiPreviewLabel(QLabel):
    PREVIEW_W = 192
    PREVIEW_H = 108

    def __init__(self, roi_index: int, parent=None):
        super().__init__(parent)
        self.roi_index = roi_index
        self.setFixedSize(self.PREVIEW_W, self.PREVIEW_H)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet(
            "background-color: #111111; border: 1px solid #333333; border-radius: 0px;"
        )
        self._set_empty()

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


# ──────────────────────────────────────────────────────────────────────
# Inspection sub-tab for one camera
# ──────────────────────────────────────────────────────────────────────


class CriteriaTab(QWidget):
    """
    Stand-alone tab for selecting which defect checks run during Inspection.
    All items are checked by default. InspectionTab reads this via get_enabled_checks().
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        def _section_label(text, color):
            lbl = QLabel(text)
            lbl.setStyleSheet(
                f"color: {color}; font-size: 11px; font-weight: bold;"
            )
            return lbl

        # ── Measurements ──
        meas_group = QGroupBox("Measurements")
        ml = QVBoxLayout(meas_group)
        ml.setContentsMargins(10, 10, 10, 8)
        ml.setSpacing(5)
        ml.addWidget(_section_label("Applied to every active ROI", "#777777"))
        self.chk_crimp   = QCheckBox("Crimp Height")
        self.chk_strip   = QCheckBox("Strip Length")
        self.chk_strands = QCheckBox("Strand Count")
        for chk in (self.chk_crimp, self.chk_strip, self.chk_strands):
            chk.setChecked(True)
            ml.addWidget(chk)
        layout.addWidget(meas_group)

        # ── ROI 1 defects ──
        roi1_group = QGroupBox("ROI 1 Defects")
        r1l = QVBoxLayout(roi1_group)
        r1l.setContentsMargins(10, 10, 10, 8)
        r1l.setSpacing(5)
        r1l.addWidget(_section_label("Defect types inspected in ROI 1", "#777777"))
        self.chk_roi1_contam  = QCheckBox("Contamination")
        self.chk_roi1_corr    = QCheckBox("Corrosion")
        self.chk_roi1_scratch = QCheckBox("Scratch")
        for chk in (self.chk_roi1_contam, self.chk_roi1_corr, self.chk_roi1_scratch):
            chk.setChecked(True)
            r1l.addWidget(chk)
        layout.addWidget(roi1_group)

        # ── ROI 2 wire presence ──
        roi2_group = QGroupBox("ROI 2 — Wire Presence")
        r2l = QVBoxLayout(roi2_group)
        r2l.setContentsMargins(10, 10, 10, 8)
        r2l.setSpacing(5)
        r2l.addWidget(_section_label("Measurement performed in ROI 2", "#777777"))
        self.chk_roi2_wire = QCheckBox("Wire Coverage %")
        self.chk_roi2_wire.setChecked(True)
        r2l.addWidget(self.chk_roi2_wire)
        layout.addWidget(roi2_group)

        layout.addStretch()

    def get_enabled_checks(self) -> dict:
        return {
            "crimp_height": self.chk_crimp.isChecked(),
            "strip_length": self.chk_strip.isChecked(),
            "strand_count": self.chk_strands.isChecked(),
            "roi": [
                {
                    "contamination": self.chk_roi1_contam.isChecked(),
                    "corrosion":     self.chk_roi1_corr.isChecked(),
                    "scratch":       self.chk_roi1_scratch.isChecked(),
                },
                {
                    "wire_presence": self.chk_roi2_wire.isChecked(),
                },
            ],
        }


class InspectionTab(QWidget):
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

    def _run_inspect(self):
        img = self.camera_panel.original_image
        if img is None:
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
            self.status_label.setText(
                "No ROIs defined — draw a region in the ROI 1 or ROI 2 tab first."
            )
            return
        self.status_label.setText("Running Inspection pipeline…")
        result_img, report, abs_rois = self.pipeline.inspect(
            img, self.camera_panel.rois, self._get_enabled_checks()
        )
        if result_img is not None:
            self.camera_panel.set_overlay(result_img)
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

    def on_reset(self):
        self.camera_panel.reset_overlay()
        self.status_label.setText("Overlay cleared.")
        self._template_transform_label.setText("—")
        for lbl in self._roi_transform_labels:
            lbl.setText("—")
# ──────────────────────────────────────────────────────────────────────

class CameraTab(QWidget):
    def __init__(self, camera_panel, camera_id: int, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        # One shared pipeline — Learn params and ROI defect params persist
        self.pipeline = VisionPipeline()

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
        sub_tabs.addTab(
            _wrap(InspectionTab(camera_panel, camera_id, self.pipeline, self.criteria,
                                roi_tabs=[roi1, roi2])),
            "Inspection",
        )

        # ── Remaining tabs ──
        sub_tabs.addTab(_wrap(LearnTab(camera_panel, camera_id, self.pipeline)), "Learn")
        sub_tabs.addTab(_wrap(roi1), "ROI 1")
        sub_tabs.addTab(_wrap(roi2), "ROI 2")
        sub_tabs.addTab(_wrap(self.criteria), "Criteria")

        layout.addWidget(sub_tabs)


# ──────────────────────────────────────────────────────────────────────
# Dual-camera inspection tab
# ──────────────────────────────────────────────────────────────────────

class DualInspectionTab(QWidget):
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

    def _run_inspect_all(self):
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
            result_img, report, abs_rois = pipeline.inspect(
                img, cam_panel.rois, criteria_tab.get_enabled_checks()
            )
            if result_img is not None:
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
        self.status_label.setText("\n".join(reports))

    def on_reset_all(self):
        for cam_panel, _, _ in self._cams:
            cam_panel.reset_overlay()
        self.status_label.setText("Both cameras reset.")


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

        cam1_tab = CameraTab(camera1_panel, camera_id=1)
        cam2_tab = CameraTab(camera2_panel, camera_id=2)

        dual = DualInspectionTab(
            camera1_panel, cam1_tab.pipeline, cam1_tab.criteria,
            camera2_panel, cam2_tab.pipeline, cam2_tab.criteria,
        )

        tabs = QTabWidget()
        tabs.addTab(_scroll(dual), "Inspection")
        tabs.addTab(cam1_tab, "Camera 1")
        tabs.addTab(cam2_tab, "Camera 2")
        tabs.addTab(_RecipePlaceholder(), "Recipe")

        layout.addWidget(tabs)
