import cv2
import numpy as np
from PyQt5.QtWidgets import QWidget
from PyQt5.QtCore import Qt, QRect, QPoint, pyqtSignal
from PyQt5.QtGui import QPainter, QPen, QColor, QFont, QPixmap, QImage, QBrush


PROC_W    = 640    # internal processing resolution (pipeline always sees 640×480)
PROC_H    = 480
DISPLAY_W = 640    # display widget size (matches PROC, 4:3, fits two panels in 1080p)
DISPLAY_H = 480

ROI_COLORS = [
    QColor("#cccccc"),   # ROI 1 — light gray
    QColor("#777777"),   # ROI 2 — mid gray
]
ROI_LABELS = ["ROI 1", "ROI 2"]


class ReceivedImagePanel(QWidget):
    """Small canvas that always displays the latest raw received frame."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(200, 150)
        self._pixmap = None

    def set_frame(self, frame_bgr: np.ndarray):
        if frame_bgr is None:
            return
        frame = cv2.resize(frame_bgr, (200, 150), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        qimg = QImage(
            rgb.data, 200, 150, rgb.strides[0], QImage.Format_RGB888
        )
        self._pixmap = QPixmap.fromImage(qimg.copy())
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        if self._pixmap is not None:
            painter.drawPixmap(0, 0, self._pixmap)
        else:
            painter.fillRect(self.rect(), QColor("#121212"))
            painter.setPen(QPen(QColor("#444444"), 1, Qt.DashLine))
            painter.drawRect(self.rect().adjusted(1, 1, -2, -2))
            painter.setPen(QColor("#777777"))
            painter.drawText(self.rect(), Qt.AlignCenter, "Waiting for image")


class CameraPanel(QWidget):
    """
    Displays a camera image (640x480).
    Supports drag-and-drop image loading and interactive ROI drawing.
    """

    image_loaded = pyqtSignal(int)              # camera_id
    roi_drawn = pyqtSignal(int, int, QRect)     # camera_id, roi_index, rect

    def __init__(self, camera_id: int, parent=None):
        super().__init__(parent)
        self.camera_id = camera_id

        self.setFixedSize(DISPLAY_W, DISPLAY_H)
        self.setAcceptDrops(True)
        self.setMouseTracking(True)

        # Image state
        self.original_image: np.ndarray = None   # original BGR
        self._display_pixmap: QPixmap = None      # what is currently rendered
        self._trigger_preview_mode = False
        self._live_preview_pixmap: QPixmap = None
        self._hardware_enabled = False
        self._source_status = "Drop Image Here"

        # FPS state
        self._last_frame_time = None
        self._fps = 0.0
        self._frame_count = 0
        self._last_pip_frame_time = None
        self._pip_fps = 0.0
        self._show_fps = True   # set False during auto-inspect to hide counter

        # ROI state
        self.rois = [None, None]        # confirmed QRect[2]
        self.roi_angles = [0.0, 0.0]    # rotation angle per ROI (degrees)
        self._roi_mode: int = -1        # -1 = inactive, 0/1 = drawing ROI index
        self._roi_start: QPoint = None
        self._roi_live: QRect = None    # rectangle being drawn

    # ------------------------------------------------------------------
    # Drag-and-drop
    # ------------------------------------------------------------------

    def dragEnterEvent(self, event):
        if self._hardware_enabled:
            event.ignore()
            return
        if event.mimeData().hasUrls():
            valid_exts = (".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif")
            if any(
                url.toLocalFile().lower().endswith(valid_exts)
                for url in event.mimeData().urls()
            ):
                event.acceptProposedAction()

    def dropEvent(self, event):
        if self._hardware_enabled:
            event.ignore()
            return
        valid_exts = (".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif")
        for url in event.mimeData().urls():
            path = url.toLocalFile()
            if path.lower().endswith(valid_exts):
                self._load_image(path)
                break

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def _load_image(self, path: str):
        img = cv2.imread(path)
        if img is None:
            self._source_status = f"Could not load: {path.split('/')[-1]}"
            self.update()
            return
        self.set_frame(img, reset_rois=True, emit_signal=True)

    def set_hardware_enabled(self, enabled: bool):
        self._hardware_enabled = enabled
        if enabled:
            self._source_status = "Waiting for hardware frame"
        elif self.original_image is None:
            self._source_status = "Drop Image Here"
        self.update()

    def set_source_status(self, text: str):
        self._source_status = text
        self.update()

    def set_frame(self, frame_bgr: np.ndarray, reset_rois: bool = False, emit_signal: bool = False):
        if frame_bgr is None:
            return
        import time
        now = time.perf_counter()
        if self._last_frame_time is not None:
            dt = now - self._last_frame_time
            if dt > 0:
                self._fps = 0.9 * self._fps + 0.1 * (1.0 / dt) if self._fps > 0 else 1.0 / dt
        self._last_frame_time = now
        self._frame_count += 1
        frame_bgr = cv2.resize(frame_bgr, (PROC_W, PROC_H), interpolation=cv2.INTER_AREA)
        self.original_image = frame_bgr
        if self._trigger_preview_mode:
            self._live_preview_pixmap = self._to_pixmap(frame_bgr)
        if reset_rois:
            self.rois = [None, None]
            self.roi_angles = [0.0, 0.0]
        if (not self._trigger_preview_mode) or self._display_pixmap is None:
            self._display_pixmap = self._to_pixmap(frame_bgr)
        self.update()
        if emit_signal:
            self.image_loaded.emit(self.camera_id)

    def set_trigger_preview_mode(self, enabled: bool):
        self._trigger_preview_mode = bool(enabled)
        if not enabled:
            self._live_preview_pixmap = None
            if self.original_image is not None:
                self._display_pixmap = self._to_pixmap(self.original_image)
        else:
            if self.original_image is not None:
                self._live_preview_pixmap = self._to_pixmap(self.original_image)
                if self._display_pixmap is None:
                    self._display_pixmap = self._live_preview_pixmap
        self.update()

    def set_trigger_live_preview(self, frame_bgr: np.ndarray):
        if frame_bgr is None:
            return
        import time
        now = time.perf_counter()
        if self._last_pip_frame_time is not None:
            dt = now - self._last_pip_frame_time
            if dt > 0:
                self._pip_fps = 0.9 * self._pip_fps + 0.1 * (1.0 / dt) if self._pip_fps > 0 else 1.0 / dt
        self._last_pip_frame_time = now
        frame_bgr = cv2.resize(frame_bgr, (PROC_W, PROC_H), interpolation=cv2.INTER_AREA)
        self._live_preview_pixmap = self._to_pixmap(frame_bgr)
        self.update()

    def set_overlay(self, overlay_bgr: np.ndarray):
        """Replace displayed image with a pipeline result overlay."""
        if overlay_bgr is None:
            return
        self._display_pixmap = self._to_pixmap(overlay_bgr)
        self.update()

    def reset_overlay(self):
        """Restore the original image and clear all ROI boxes and overlays."""
        self.rois = [None, None]
        self.roi_angles = [0.0, 0.0]
        if self.original_image is not None:
            self._display_pixmap = self._to_pixmap(self.original_image)
        self.update()

    def set_fps_visible(self, visible: bool) -> None:
        """Show or hide the FPS counter overlay (e.g. hide during auto-inspect)."""
        self._show_fps = visible
        self.update()

    def start_roi_drawing(self, roi_index: int):
        self._roi_mode = roi_index
        self.setCursor(Qt.CrossCursor)

    def get_roi_crop(self, roi_index: int) -> np.ndarray:
        """Return a copy of the original image cropped to the given ROI, accounting for rotation."""
        if self.original_image is None or self.rois[roi_index] is None:
            return None
        r = self.rois[roi_index]
        angle = self.roi_angles[roi_index]
        cx = r.x() + r.width() / 2.0
        cy = r.y() + r.height() / 2.0
        w = r.width()
        h = r.height()
        if abs(angle) < 0.5:
            x  = max(0, r.x())
            y  = max(0, r.y())
            x2 = min(PROC_W, r.x() + w)
            y2 = min(PROC_H, r.y() + h)
            return self.original_image[y:y2, x:x2].copy()
        # Rotated crop: rotate full image so the ROI becomes axis-aligned, then slice
        M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
        rotated = cv2.warpAffine(
            self.original_image, M, (PROC_W, PROC_H),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
        )
        x1 = max(0, int(cx - w / 2))
        y1 = max(0, int(cy - h / 2))
        x2 = min(PROC_W, int(cx + w / 2))
        y2 = min(PROC_H, int(cy + h / 2))
        if x2 <= x1 or y2 <= y1:
            return None
        return rotated[y1:y2, x1:x2].copy()

    # ------------------------------------------------------------------
    # Mouse events for ROI drawing
    # ------------------------------------------------------------------

    def mousePressEvent(self, event):
        if self._roi_mode >= 0 and event.button() == Qt.LeftButton:
            self._roi_start = event.pos()          # display space — for live drawing
            self._roi_live = QRect(self._roi_start, self._roi_start)
            self.update()

    def mouseMoveEvent(self, event):
        if self._roi_mode >= 0 and self._roi_start is not None:
            self._roi_live = QRect(self._roi_start, event.pos()).normalized()
            self.update()

    def mouseReleaseEvent(self, event):
        if self._roi_mode >= 0 and event.button() == Qt.LeftButton:
            if self._roi_start is not None:
                display_rect = QRect(self._roi_start, event.pos()).normalized()
                if display_rect.width() > 8 and display_rect.height() > 8:
                    # Convert display coords → proc coords for storage/pipeline
                    sx, sy = PROC_W / DISPLAY_W, PROC_H / DISPLAY_H
                    proc_rect = QRect(
                        int(display_rect.x()      * sx),
                        int(display_rect.y()      * sy),
                        int(display_rect.width()  * sx),
                        int(display_rect.height() * sy),
                    )
                    self.rois[self._roi_mode] = proc_rect
                    self.roi_drawn.emit(self.camera_id, self._roi_mode, proc_rect)
            self._roi_mode = -1
            self._roi_start = None
            self._roi_live = None
            self.setCursor(Qt.ArrowCursor)
            self.update()

    # ------------------------------------------------------------------
    # Painting
    # ------------------------------------------------------------------

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        if self._display_pixmap:
            painter.drawPixmap(0, 0, self._display_pixmap)
            # Draw received-frame counter overlay (main preview) — hidden during auto-inspect
            if self._show_fps:
                count_text = f"Frames: {self._frame_count}"
                painter.setPen(QColor("#aaaaaa"))
                painter.setFont(QFont("Helvetica Neue", 10, QFont.Bold))
                painter.drawText(10, 24, count_text)
        else:
            # Placeholder
            painter.fillRect(self.rect(), QColor("#121212"))
            pen = QPen(QColor("#444"), 2, Qt.DashLine)
            painter.setPen(pen)
            painter.drawRect(self.rect().adjusted(4, 4, -4, -4))
            painter.setPen(QColor("#555"))
            painter.setFont(QFont("Helvetica Neue", 11))
            painter.drawText(
                self.rect(),
                Qt.AlignCenter,
                    f"Camera {self.camera_id}\n\n{self._source_status}\n(640 x 480 processed)",
            )

        # Draw confirmed ROIs (stored in PROC space → scale up to DISPLAY)
        sx, sy = DISPLAY_W / PROC_W, DISPLAY_H / PROC_H
        for idx, roi in enumerate(self.rois):
            if roi is not None:
                dc_x = roi.x()      * sx
                dc_y = roi.y()      * sy
                dc_w = roi.width()  * sx
                dc_h = roi.height() * sy
                dc_cx = dc_x + dc_w / 2.0
                dc_cy = dc_y + dc_h / 2.0
                angle = self.roi_angles[idx]
                color = ROI_COLORS[idx]
                pen = QPen(color, 2, Qt.SolidLine)
                painter.setPen(pen)
                painter.setBrush(Qt.NoBrush)
                painter.setFont(QFont("Helvetica Neue", 8, QFont.Bold))
                if abs(angle) > 0.5:
                    painter.save()
                    painter.translate(dc_cx, dc_cy)
                    painter.rotate(angle)
                    painter.drawRect(int(-dc_w / 2), int(-dc_h / 2), int(dc_w), int(dc_h))
                    tag_rect = QRect(int(-dc_w / 2), int(-dc_h / 2), 36, 16)
                    painter.fillRect(tag_rect, QBrush(color))
                    painter.setPen(QColor("#111111"))
                    painter.drawText(tag_rect, Qt.AlignCenter, ROI_LABELS[idx])
                    painter.restore()
                else:
                    dr = QRect(int(dc_x), int(dc_y), int(dc_w), int(dc_h))
                    painter.drawRect(dr)
                    tag_rect = QRect(dr.x(), dr.y(), 36, 16)
                    painter.fillRect(tag_rect, QBrush(color))
                    painter.setPen(QColor("#111111"))
                    painter.drawText(tag_rect, Qt.AlignCenter, ROI_LABELS[idx])

        # Draw live ROI being drawn (already in display space)
        if self._roi_live is not None and self._roi_mode >= 0:
            color = ROI_COLORS[self._roi_mode]
            pen = QPen(color, 2, Qt.DashLine)
            painter.setPen(pen)
            fill = QColor(color.red(), color.green(), color.blue(), 30)
            painter.setBrush(QBrush(fill))
            painter.drawRect(self._roi_live)

        if self._trigger_preview_mode and self._live_preview_pixmap is not None:
            pip_w = 200
            pip_h = 150
            pip_x = 8
            pip_y = 8
            painter.setPen(QPen(QColor("#888888"), 2, Qt.SolidLine))
            painter.setBrush(Qt.NoBrush)
            painter.drawRect(pip_x - 2, pip_y - 2, pip_w + 4, pip_h + 4)
            painter.drawPixmap(
                pip_x,
                pip_y,
                self._live_preview_pixmap.scaled(
                    pip_w, pip_h, Qt.KeepAspectRatio, Qt.SmoothTransformation
                ),
            )
            # Draw FPS overlay for PiP
            pip_fps_text = f"FPS: {self._pip_fps:.1f}" if self._pip_fps > 0 else "FPS: --"
            painter.setPen(QColor("#aaaaaa"))
            painter.setFont(QFont("Helvetica Neue", 9, QFont.Bold))
            painter.drawText(pip_x + 8, pip_y + pip_h - 10, pip_fps_text)
            painter.setFont(QFont("Helvetica Neue", 8, QFont.Bold))
            painter.drawText(pip_x + 6, pip_y + 14, "LIVE")

        painter.end()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _to_pixmap(bgr: np.ndarray) -> QPixmap:
        """Convert a BGR ndarray (any size) to a QPixmap scaled to DISPLAY_W×DISPLAY_H."""
        h, w = bgr.shape[:2]
        if w != DISPLAY_W or h != DISPLAY_H:
            bgr = cv2.resize(bgr, (DISPLAY_W, DISPLAY_H), interpolation=cv2.INTER_LINEAR)
        if len(bgr.shape) == 2:
            qimg = QImage(bgr.data, DISPLAY_W, DISPLAY_H, DISPLAY_W, QImage.Format_Grayscale8)
        else:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            qimg = QImage(rgb.data, DISPLAY_W, DISPLAY_H, DISPLAY_W * 3, QImage.Format_RGB888)
        return QPixmap.fromImage(qimg.copy())
