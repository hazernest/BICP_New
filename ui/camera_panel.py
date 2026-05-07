import cv2
import numpy as np
from PyQt5.QtWidgets import QWidget
from PyQt5.QtCore import Qt, QRect, QPoint, pyqtSignal
from PyQt5.QtGui import QPainter, QPen, QColor, QFont, QPixmap, QImage, QBrush


PROC_W    = 640    # internal processing resolution (pipeline always sees 640×360)
PROC_H    = 360
DISPLAY_W = 800    # display widget size (larger for 1080p layout)
DISPLAY_H = 450

ROI_COLORS = [
    QColor("#00ff88"),   # ROI 1 — green
    QColor("#ff8c00"),   # ROI 2 — orange
]
ROI_LABELS = ["ROI 1", "ROI 2"]


class CameraPanel(QWidget):
    """
    Displays a camera image (640x360).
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

        # ROI state
        self.rois = [None, None]        # confirmed QRect[2]
        self._roi_mode: int = -1        # -1 = inactive, 0/1 = drawing ROI index
        self._roi_start: QPoint = None
        self._roi_live: QRect = None    # rectangle being drawn

    # ------------------------------------------------------------------
    # Drag-and-drop
    # ------------------------------------------------------------------

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            valid_exts = (".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif")
            if any(
                url.toLocalFile().lower().endswith(valid_exts)
                for url in event.mimeData().urls()
            ):
                event.acceptProposedAction()

    def dropEvent(self, event):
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
            return
        # Keep original at PROC size — pipeline always works at 640×360
        img = cv2.resize(img, (PROC_W, PROC_H), interpolation=cv2.INTER_AREA)
        self.original_image = img
        self._display_pixmap = self._to_pixmap(img)
        self.update()
        self.image_loaded.emit(self.camera_id)

    def set_overlay(self, overlay_bgr: np.ndarray):
        """Replace displayed image with a pipeline result overlay."""
        if overlay_bgr is None:
            return
        self._display_pixmap = self._to_pixmap(overlay_bgr)
        self.update()

    def reset_overlay(self):
        """Restore the original image and clear all ROI boxes and overlays."""
        self.rois = [None, None]
        if self.original_image is not None:
            self._display_pixmap = self._to_pixmap(self.original_image)
        self.update()

    def start_roi_drawing(self, roi_index: int):
        self._roi_mode = roi_index
        self.setCursor(Qt.CrossCursor)

    def get_roi_crop(self, roi_index: int) -> np.ndarray:
        """Return a copy of the original image (PROC space) cropped to the given ROI."""
        if self.original_image is None or self.rois[roi_index] is None:
            return None
        r = self.rois[roi_index]
        x  = max(0, r.x())
        y  = max(0, r.y())
        x2 = min(PROC_W, r.x() + r.width())
        y2 = min(PROC_H, r.y() + r.height())
        return self.original_image[y:y2, x:x2].copy()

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
        else:
            # Placeholder
            painter.fillRect(self.rect(), QColor("#12121f"))
            pen = QPen(QColor("#444"), 2, Qt.DashLine)
            painter.setPen(pen)
            painter.drawRect(self.rect().adjusted(4, 4, -4, -4))
            painter.setPen(QColor("#555"))
            painter.setFont(QFont("Helvetica Neue", 11))
            painter.drawText(
                self.rect(),
                Qt.AlignCenter,
                f"Camera {self.camera_id}\n\nDrop Image Here\n(640 x 360 processed)",
            )

        # Draw confirmed ROIs (stored in PROC space → scale up to DISPLAY)
        sx, sy = DISPLAY_W / PROC_W, DISPLAY_H / PROC_H
        for idx, roi in enumerate(self.rois):
            if roi is not None:
                dr = QRect(
                    int(roi.x()      * sx), int(roi.y()      * sy),
                    int(roi.width()  * sx), int(roi.height() * sy),
                )
                color = ROI_COLORS[idx]
                pen = QPen(color, 2, Qt.SolidLine)
                painter.setPen(pen)
                painter.setBrush(Qt.NoBrush)
                painter.drawRect(dr)
                # Label tag
                painter.setFont(QFont("Helvetica Neue", 8, QFont.Bold))
                tag_rect = QRect(dr.x(), dr.y(), 36, 16)
                painter.fillRect(tag_rect, QBrush(color))
                painter.setPen(QColor("#1e1e2e"))
                painter.drawText(tag_rect, Qt.AlignCenter, ROI_LABELS[idx])

        # Draw live ROI being drawn (already in display space)
        if self._roi_live is not None and self._roi_mode >= 0:
            color = ROI_COLORS[self._roi_mode]
            pen = QPen(color, 2, Qt.DashLine)
            painter.setPen(pen)
            fill = QColor(color.red(), color.green(), color.blue(), 30)
            painter.setBrush(QBrush(fill))
            painter.drawRect(self._roi_live)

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
