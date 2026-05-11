from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QHBoxLayout, QVBoxLayout,
    QSplitter, QLabel, QFrame, QGroupBox, QSlider, QSpinBox,
    QScrollArea,
)
from PyQt5.QtCore import Qt

from ui.camera_panel import CameraPanel
from ui.settings_panel import SettingsPanel


def _make_camera_settings_panel(camera_id: int) -> QWidget:
    """Placeholder panel for hardware camera controls (not yet connected)."""
    panel = QWidget()
    layout = QVBoxLayout(panel)
    layout.setContentsMargins(6, 6, 6, 6)
    layout.setSpacing(10)

    header = QLabel(f"Camera {camera_id} — Hardware")
    header.setObjectName("camera_title")
    layout.addWidget(header)

    sep = QFrame()
    sep.setFrameShape(QFrame.HLine)
    sep.setFrameShadow(QFrame.Sunken)
    sep.setStyleSheet("color: #333333;")
    layout.addWidget(sep)

    notice = QLabel("Camera not connected.\nSliders are placeholders.")
    notice.setStyleSheet("color: #555555; font-size: 10px;")
    notice.setWordWrap(True)
    layout.addWidget(notice)

    def _slider_row(label: str, lo: int, hi: int, default: int, unit: str = "") -> QWidget:
        grp = QGroupBox(label)
        inner = QVBoxLayout(grp)
        inner.setContentsMargins(8, 8, 8, 8)
        inner.setSpacing(4)

        row = QHBoxLayout()
        slider = QSlider(Qt.Horizontal)
        slider.setMinimum(lo)
        slider.setMaximum(hi)
        slider.setValue(default)
        slider.setEnabled(False)
        slider.setStyleSheet("""
            QSlider::groove:horizontal { height: 4px; background: #2a2a2a; }
            QSlider::handle:horizontal {
                background: #444444; width: 12px; height: 12px; margin: -4px 0;
            }
            QSlider::sub-page:horizontal { background: #3a3a3a; }
        """)

        spin = QSpinBox()
        spin.setMinimum(lo)
        spin.setMaximum(hi)
        spin.setValue(default)
        spin.setSuffix(f" {unit}" if unit else "")
        spin.setEnabled(False)
        spin.setFixedWidth(72)
        spin.setStyleSheet(
            "QSpinBox { background: #1a1a1a; color: #555555; border: 1px solid #2a2a2a; padding: 2px; }"
        )

        slider.valueChanged.connect(spin.setValue)
        spin.valueChanged.connect(slider.setValue)

        row.addWidget(slider)
        row.addWidget(spin)
        inner.addLayout(row)
        return grp

    layout.addWidget(_slider_row("Exposure",      1,   500,  33,  "ms"))
    layout.addWidget(_slider_row("Gain",          0,   100,  10,  "dB"))
    layout.addWidget(_slider_row("Brightness",    0,   255, 128      ))
    layout.addWidget(_slider_row("Contrast",      0,   255, 128      ))
    layout.addWidget(_slider_row("Sharpness",     0,   100,  50,  "%"))
    layout.addWidget(_slider_row("White Balance", 2800, 7500, 5000, "K"))

    layout.addStretch()
    return panel


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Wire Terminal Vision System")
        self.setMinimumSize(1400, 860)
        self.resize(1920, 1080)

        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(0)

        splitter = QSplitter(Qt.Horizontal)
        splitter.setHandleWidth(4)

        # ── Far-left: camera hardware settings (placeholder) ──
        cam_settings_widget = QWidget()
        cs_layout = QVBoxLayout(cam_settings_widget)
        cs_layout.setContentsMargins(0, 0, 4, 0)
        cs_layout.setSpacing(12)
        cs_layout.addWidget(_make_camera_settings_panel(1))
        cs_layout.addWidget(_make_camera_settings_panel(2))
        cs_layout.addStretch()

        # ── Centre: two camera panels stacked vertically, always centred ──
        centre_widget = QWidget()
        centre_outer = QVBoxLayout(centre_widget)
        centre_outer.setContentsMargins(0, 0, 0, 0)
        centre_outer.setSpacing(0)

        # Inner widget holds the cameras; it is centred inside centre_widget
        cameras_widget = QWidget()
        left_layout = QVBoxLayout(cameras_widget)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(10)

        self.camera1 = CameraPanel(camera_id=1)
        self.camera2 = CameraPanel(camera_id=2)

        for cam_id, cam in [(1, self.camera1), (2, self.camera2)]:
            container = QWidget()
            v = QVBoxLayout(container)
            v.setContentsMargins(0, 0, 0, 0)
            v.setSpacing(3)

            title = QLabel(f"Camera {cam_id}")
            title.setObjectName("camera_title")
            title.setAlignment(Qt.AlignLeft)

            separator = QFrame()
            separator.setFrameShape(QFrame.HLine)
            separator.setFrameShadow(QFrame.Sunken)
            separator.setStyleSheet("color: #333333;")

            v.addWidget(title)
            v.addWidget(separator)
            v.addWidget(cam)
            left_layout.addWidget(container)

        left_layout.addStretch()

        # Wrap cameras_widget in a scroll area so both panels are always reachable
        scroll = QScrollArea()
        scroll.setWidget(cameras_widget)
        scroll.setWidgetResizable(False)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll.setAlignment(Qt.AlignHCenter | Qt.AlignTop)
        centre_outer.addWidget(scroll)

        # ── Right: vision settings panel ──
        self.settings = SettingsPanel(self.camera1, self.camera2)

        splitter.addWidget(cam_settings_widget)
        splitter.addWidget(centre_widget)
        splitter.addWidget(self.settings)
        splitter.setSizes([220, 1070, 630])
        splitter.setCollapsible(0, False)
        splitter.setCollapsible(1, False)
        splitter.setCollapsible(2, False)

        root.addWidget(splitter)
