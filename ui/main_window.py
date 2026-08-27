import sys
import os

# Ensure project root is on the path when run directly
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
from datetime import datetime
from pathlib import Path
from vision.app_paths import get_base_dir

from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QHBoxLayout, QVBoxLayout,
    QSplitter, QLabel, QFrame, QGroupBox, QScrollArea,
    QCheckBox, QComboBox, QPushButton, QTabWidget, QSlider, QSpinBox,
)
from PyQt5.QtCore import Qt, QTimer, QThread, pyqtSignal
import numpy as np

from ui.camera_panel import CameraPanel, ReceivedImagePanel
from ui.settings_panel import SettingsPanel
from vision.china_vision_sdk import (
    ChinaVisionCamera,
    ChinaVisionError,
    ChinaVisionUnavailableError,
    enumerate_gige_cameras,
)


class _FrameGrabWorker(QThread):
    """Background thread that continuously calls read_frame() on the hardware camera.

    In hardware trigger mode read_frame() blocks until a frame arrives (or times out
    after 200 ms). Running this off the main thread keeps the UI fully responsive.
    """
    frame_ready = pyqtSignal(object)   # emits np.ndarray
    error       = pyqtSignal(str)

    def __init__(self, camera: ChinaVisionCamera, parent=None):
        super().__init__(parent)
        self._camera = camera
        self._stop = False

    def request_stop(self):
        self._stop = True

    def run(self):
        while not self._stop:
            try:
                frame = self._camera.read_frame()
            except ChinaVisionError as exc:
                self.error.emit(str(exc))
                break
            if frame is not None:
                self.frame_ready.emit(frame)


class SimplifiedExposureGainPanel(QGroupBox):
    """Simplified exposure & gain controls for both cameras in one panel."""
    
    settings_changed = pyqtSignal(int, float, int)  # camera_id, exposure_us, gain
    
    def __init__(self, parent=None):
        super().__init__("Exposure & Gain", parent)
        self.setStyleSheet("color: #cccccc;")
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)
        
        # Camera 1 Exposure
        cam1_exp_label = QLabel("Camera 1 - Exposure")
        cam1_exp_label.setStyleSheet("color: #aaaaaa; font-size: 10px; font-weight: bold;")
        layout.addWidget(cam1_exp_label)
        
        cam1_exp_row = QHBoxLayout()
        self.cam1_exposure_slider = QSlider(Qt.Horizontal)
        self.cam1_exposure_slider.setRange(1, 300)
        self.cam1_exposure_slider.setValue(5)
        self.cam1_exposure_spin = QSpinBox()
        self.cam1_exposure_spin.setRange(1, 600000)
        self.cam1_exposure_spin.setValue(5)
        self.cam1_exposure_spin.setSuffix(" us")
        self.cam1_exposure_spin.setMaximumWidth(80)
        cam1_exp_row.addWidget(self.cam1_exposure_slider)
        cam1_exp_row.addWidget(self.cam1_exposure_spin)
        layout.addLayout(cam1_exp_row)
        
        # Camera 1 Gain
        cam1_gain_label = QLabel("Camera 1 - Gain")
        cam1_gain_label.setStyleSheet("color: #aaaaaa; font-size: 10px; font-weight: bold;")
        layout.addWidget(cam1_gain_label)
        
        cam1_gain_row = QHBoxLayout()
        self.cam1_gain_slider = QSlider(Qt.Horizontal)
        self.cam1_gain_slider.setRange(1, 256)
        self.cam1_gain_slider.setValue(64)
        self.cam1_gain_spin = QSpinBox()
        self.cam1_gain_spin.setRange(1, 256)
        self.cam1_gain_spin.setValue(64)
        self.cam1_gain_spin.setMaximumWidth(80)
        cam1_gain_row.addWidget(self.cam1_gain_slider)
        cam1_gain_row.addWidget(self.cam1_gain_spin)
        layout.addLayout(cam1_gain_row)
        
        layout.addSpacing(8)
        
        # Camera 2 Exposure
        cam2_exp_label = QLabel("Camera 2 - Exposure")
        cam2_exp_label.setStyleSheet("color: #aaaaaa; font-size: 10px; font-weight: bold;")
        layout.addWidget(cam2_exp_label)
        
        cam2_exp_row = QHBoxLayout()
        self.cam2_exposure_slider = QSlider(Qt.Horizontal)
        self.cam2_exposure_slider.setRange(1, 300)
        self.cam2_exposure_slider.setValue(5)
        self.cam2_exposure_spin = QSpinBox()
        self.cam2_exposure_spin.setRange(1, 600000)
        self.cam2_exposure_spin.setValue(5)
        self.cam2_exposure_spin.setSuffix(" us")
        self.cam2_exposure_spin.setMaximumWidth(80)
        cam2_exp_row.addWidget(self.cam2_exposure_slider)
        cam2_exp_row.addWidget(self.cam2_exposure_spin)
        layout.addLayout(cam2_exp_row)
        
        # Camera 2 Gain
        cam2_gain_label = QLabel("Camera 2 - Gain")
        cam2_gain_label.setStyleSheet("color: #aaaaaa; font-size: 10px; font-weight: bold;")
        layout.addWidget(cam2_gain_label)
        
        cam2_gain_row = QHBoxLayout()
        self.cam2_gain_slider = QSlider(Qt.Horizontal)
        self.cam2_gain_slider.setRange(1, 256)
        self.cam2_gain_slider.setValue(64)
        self.cam2_gain_spin = QSpinBox()
        self.cam2_gain_spin.setRange(1, 256)
        self.cam2_gain_spin.setValue(64)
        self.cam2_gain_spin.setMaximumWidth(80)
        cam2_gain_row.addWidget(self.cam2_gain_slider)
        cam2_gain_row.addWidget(self.cam2_gain_spin)
        layout.addLayout(cam2_gain_row)
        
        # Connect signals
        self.cam1_exposure_slider.valueChanged.connect(self.cam1_exposure_spin.setValue)
        self.cam1_exposure_spin.valueChanged.connect(self._sync_cam1_exposure_slider)
        self.cam1_gain_slider.valueChanged.connect(self.cam1_gain_spin.setValue)
        self.cam1_gain_spin.valueChanged.connect(self.cam1_gain_slider.setValue)
        
        self.cam2_exposure_slider.valueChanged.connect(self.cam2_exposure_spin.setValue)
        self.cam2_exposure_spin.valueChanged.connect(self._sync_cam2_exposure_slider)
        self.cam2_gain_slider.valueChanged.connect(self.cam2_gain_spin.setValue)
        self.cam2_gain_spin.valueChanged.connect(self.cam2_gain_slider.setValue)
        
        # Emit signal on value changes
        self.cam1_exposure_spin.valueChanged.connect(self._on_cam1_changed)
        self.cam1_gain_spin.valueChanged.connect(self._on_cam1_changed)
        self.cam2_exposure_spin.valueChanged.connect(self._on_cam2_changed)
        self.cam2_gain_spin.valueChanged.connect(self._on_cam2_changed)
    
    def _sync_cam1_exposure_slider(self, value: int):
        """Mirror the exposure spin box onto the slider, clamped to the slider's
        max of 300, without feeding the clamped value back into the spin box."""
        self.cam1_exposure_slider.blockSignals(True)
        self.cam1_exposure_slider.setValue(min(value, self.cam1_exposure_slider.maximum()))
        self.cam1_exposure_slider.blockSignals(False)
    
    def _sync_cam2_exposure_slider(self, value: int):
        """Mirror the exposure spin box onto the slider, clamped to the slider's
        max of 300, without feeding the clamped value back into the spin box."""
        self.cam2_exposure_slider.blockSignals(True)
        self.cam2_exposure_slider.setValue(min(value, self.cam2_exposure_slider.maximum()))
        self.cam2_exposure_slider.blockSignals(False)
    
    def _on_cam1_changed(self):
        self.settings_changed.emit(1, float(self.cam1_exposure_spin.value()), int(self.cam1_gain_spin.value()))
    
    def _on_cam2_changed(self):
        self.settings_changed.emit(2, float(self.cam2_exposure_spin.value()), int(self.cam2_gain_spin.value()))
    
    def set_values(self, camera_id: int, exposure_us: float, gain: int):
        if camera_id == 1:
            self.cam1_exposure_spin.blockSignals(True)
            self.cam1_exposure_slider.blockSignals(True)
            self.cam1_gain_spin.blockSignals(True)
            self.cam1_gain_slider.blockSignals(True)
            
            exp_val = max(1, min(600000, int(round(exposure_us))))
            gain_val = max(1, min(256, int(gain)))
            
            self.cam1_exposure_spin.setValue(exp_val)
            self.cam1_exposure_slider.setValue(min(exp_val, self.cam1_exposure_slider.maximum()))
            self.cam1_gain_spin.setValue(gain_val)
            self.cam1_gain_slider.setValue(gain_val)
            
            self.cam1_exposure_spin.blockSignals(False)
            self.cam1_exposure_slider.blockSignals(False)
            self.cam1_gain_spin.blockSignals(False)
            self.cam1_gain_slider.blockSignals(False)
        elif camera_id == 2:
            self.cam2_exposure_spin.blockSignals(True)
            self.cam2_exposure_slider.blockSignals(True)
            self.cam2_gain_spin.blockSignals(True)
            self.cam2_gain_slider.blockSignals(True)
            
            exp_val = max(1, min(600000, int(round(exposure_us))))
            gain_val = max(1, min(256, int(gain)))
            
            self.cam2_exposure_spin.setValue(exp_val)
            self.cam2_exposure_slider.setValue(min(exp_val, self.cam2_exposure_slider.maximum()))
            self.cam2_gain_spin.setValue(gain_val)
            self.cam2_gain_slider.setValue(gain_val)
            
            self.cam2_exposure_spin.blockSignals(False)
            self.cam2_exposure_slider.blockSignals(False)
            self.cam2_gain_spin.blockSignals(False)
            self.cam2_gain_slider.blockSignals(False)


class CameraHardwarePanel(QGroupBox):
    hardware_toggled = pyqtSignal(int, bool)
    selection_changed = pyqtSignal(int)
    refresh_requested = pyqtSignal()
    capture_requested = pyqtSignal(int, bool)
    record_toggled = pyqtSignal(int, bool)

    def __init__(self, camera_id: int, parent=None):
        super().__init__(f"Camera {camera_id} Hardware", parent)
        self.camera_id = camera_id

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        self.hardware_toggle = QCheckBox("Hardware")

        layout.addWidget(self.hardware_toggle)

        # Trigger settings
        trigger_label = QLabel("Hardware Trigger Settings")
        trigger_label.setStyleSheet("color: #cccccc; font-weight: bold; font-size: 11px;")
        layout.addWidget(trigger_label)

        trigger_delay_row = QHBoxLayout()
        trigger_delay_row.setSpacing(6)
        trigger_delay_label = QLabel("Delay (us):")
        trigger_delay_label.setStyleSheet("color: #aaaaaa; font-size: 10px;")
        trigger_delay_label.setFixedWidth(65)
        self.trigger_delay_spin = QSpinBox()
        self.trigger_delay_spin.setRange(0, 1000000)
        self.trigger_delay_spin.setValue(0)

        trigger_delay_row.addWidget(trigger_delay_label)
        trigger_delay_row.addWidget(self.trigger_delay_spin)
        layout.addLayout(trigger_delay_row)

        trigger_interval_row = QHBoxLayout()
        trigger_interval_row.setSpacing(6)
        trigger_interval_label = QLabel("Interval (us):")
        trigger_interval_label.setStyleSheet("color: #aaaaaa; font-size: 10px;")
        trigger_interval_label.setFixedWidth(65)
        self.trigger_interval_spin = QSpinBox()
        self.trigger_interval_spin.setRange(0, 10000000)
        self.trigger_interval_spin.setValue(0)

        trigger_interval_row.addWidget(trigger_interval_label)
        trigger_interval_row.addWidget(self.trigger_interval_spin)
        layout.addLayout(trigger_interval_row)

        ip_label = QLabel("Camera IP")
        ip_label.setStyleSheet("color: #bbbbbb; font-size: 11px;")
        layout.addWidget(ip_label)

        self.device_combo = QComboBox()
        self.device_combo.setMinimumHeight(28)
        layout.addWidget(self.device_combo)

        self.refresh_btn = QPushButton("Refresh Cameras")
        self.refresh_btn.setMinimumHeight(28)
        layout.addWidget(self.refresh_btn)

        media_row = QHBoxLayout()
        media_row.setSpacing(6)
        self.capture_btn = QPushButton("Capture")
        self.capture_btn.setMinimumHeight(28)
        self.capture_btn.setCheckable(True)
        self.capture_btn.setStyleSheet(
            "QPushButton:checked { background: #ffffff; color: #000000; "
            "font-weight: bold; }"
        )
        self.record_btn = QPushButton("Record")
        self.record_btn.setMinimumHeight(28)
        self.record_btn.setCheckable(True)
        media_row.addWidget(self.capture_btn)
        media_row.addWidget(self.record_btn)
        layout.addLayout(media_row)

        self.host_label = QLabel("Host NIC: -")
        self.host_label.setStyleSheet("color: #888888; font-size: 11px;")
        self.host_label.setWordWrap(True)
        layout.addWidget(self.host_label)

        self.status_label = QLabel("Drag-and-drop mode enabled.")
        self.status_label.setStyleSheet("color: #777777; font-size: 11px;")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)
        layout.addStretch()

        self.hardware_toggle.toggled.connect(self._emit_hardware_toggled)
        self.device_combo.currentIndexChanged.connect(self._emit_selection_changed)
        self.refresh_btn.clicked.connect(self.refresh_requested.emit)
        self.capture_btn.toggled.connect(self._emit_capture_requested)
        self.record_btn.toggled.connect(self._emit_record_toggled)

    def set_devices(self, devices):
        current_ip = self.selected_camera_ip()
        self.device_combo.blockSignals(True)
        self.device_combo.clear()
        for device in devices:
            self.device_combo.addItem(device.display_name, device.camera_ip)
        if self.device_combo.count() == 0:
            self.device_combo.addItem("No GigE camera detected", "")
        idx = max(0, self.device_combo.findData(current_ip))
        self.device_combo.setCurrentIndex(idx)
        self.device_combo.blockSignals(False)
        self._update_host_label(devices)

    def selected_camera_ip(self) -> str:
        return self.device_combo.currentData() or ""

    def is_hardware_enabled(self) -> bool:
        return self.hardware_toggle.isChecked()

    def is_software_trigger_enabled(self) -> bool:
        return self.software_trigger_toggle.isChecked()

    def set_status(self, text: str):
        self.status_label.setText(text)

    def set_hardware_checked(self, checked: bool):
        self.hardware_toggle.blockSignals(True)
        self.hardware_toggle.setChecked(checked)
        self.hardware_toggle.blockSignals(False)

    def set_recording(self, recording: bool):
        self.record_btn.blockSignals(True)
        self.record_btn.setChecked(recording)
        self.record_btn.setText("Stop" if recording else "Record")
        self.record_btn.blockSignals(False)

    def set_capturing(self, capturing: bool):
        self.capture_btn.blockSignals(True)
        self.capture_btn.setChecked(capturing)
        self.capture_btn.blockSignals(False)

    def _emit_capture_requested(self, checked: bool):
        self.capture_requested.emit(self.camera_id, checked)

    def _emit_record_toggled(self, checked: bool):
        self.record_btn.setText("Stop" if checked else "Record")
        self.record_toggled.emit(self.camera_id, checked)

    def _emit_hardware_toggled(self, checked: bool):
        self.hardware_toggled.emit(self.camera_id, checked)

    def _emit_selection_changed(self, _index: int):
        self.selection_changed.emit(self.camera_id)

    def _update_host_label(self, devices):
        current_ip = self.selected_camera_ip()
        selected = next((device for device in devices if device.camera_ip == current_ip), None)
        host_ip = selected.host_ip if selected and selected.host_ip else "-"
        self.host_label.setText(f"Host NIC: {host_ip}")


class CameraSettingsTab(QWidget):
    settings_changed = pyqtSignal(int, float, int)

    def __init__(self, camera_id: int, parent=None):
        super().__init__(parent)
        self.camera_id = camera_id

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        title = QLabel(f"Camera {camera_id} Settings")
        title.setObjectName("camera_title")
        layout.addWidget(title)

        self.connection_label = QLabel("Hardware camera not connected.")
        self.connection_label.setStyleSheet("color: #bbbbbb; font-size: 11px;")
        self.connection_label.setWordWrap(True)
        layout.addWidget(self.connection_label)

        self.ip_label = QLabel("Camera IP: -")
        self.ip_label.setStyleSheet("color: #888888; font-size: 11px;")
        layout.addWidget(self.ip_label)

        self.mode_label = QLabel("Mode: Drag-and-drop")
        self.mode_label.setStyleSheet("color: #888888; font-size: 11px;")
        layout.addWidget(self.mode_label)

        self.note_label = QLabel(
            "This tab is enabled only when Camera {0} is using a connected hardware source.".format(camera_id)
        )
        self.note_label.setStyleSheet("color: #777777; font-size: 11px;")
        self.note_label.setWordWrap(True)
        layout.addWidget(self.note_label)

        exposure_group = QGroupBox("Exposure")
        exposure_layout = QVBoxLayout(exposure_group)
        self.exposure_slider = QSlider(Qt.Horizontal)
        self.exposure_slider.setRange(1, 300)
        self.exposure_slider.setValue(5)
        self.exposure_spin = QSpinBox()
        self.exposure_spin.setRange(1, 300)
        self.exposure_spin.setValue(5)
        self.exposure_spin.setSuffix(" us")
        exposure_row = QHBoxLayout()
        exposure_row.addWidget(self.exposure_slider)
        exposure_row.addWidget(self.exposure_spin)
        exposure_layout.addLayout(exposure_row)
        layout.addWidget(exposure_group)

        gain_group = QGroupBox("Gain")
        gain_layout = QVBoxLayout(gain_group)
        self.gain_slider = QSlider(Qt.Horizontal)
        self.gain_slider.setRange(1, 256)
        self.gain_slider.setValue(64)
        self.gain_spin = QSpinBox()
        self.gain_spin.setRange(1, 256)
        self.gain_spin.setValue(64)
        gain_row = QHBoxLayout()
        gain_row.addWidget(self.gain_slider)
        gain_row.addWidget(self.gain_spin)
        gain_layout.addLayout(gain_row)
        layout.addWidget(gain_group)

        self.value_status = QLabel("Exposure: 500 us | Gain: 64")
        self.value_status.setStyleSheet("color: #8f8f8f; font-size: 10px;")
        layout.addWidget(self.value_status)
        layout.addStretch()

        self.exposure_slider.valueChanged.connect(self.exposure_spin.setValue)
        self.exposure_spin.valueChanged.connect(self.exposure_slider.setValue)
        self.gain_slider.valueChanged.connect(self.gain_spin.setValue)
        self.gain_spin.valueChanged.connect(self.gain_slider.setValue)

        self.exposure_spin.valueChanged.connect(self._emit_settings_changed)
        self.gain_spin.valueChanged.connect(self._emit_settings_changed)

    def set_state(self, connected: bool, device_name: str = "", camera_ip: str = "", continuous: bool = False):
        if connected:
            self.connection_label.setText(f"Connected: {device_name}")
            self.ip_label.setText(f"Camera IP: {camera_ip or '-'}")
            mode = "Continuous hardware stream" if continuous else "Single hardware frame"
            self.mode_label.setText(f"Mode: {mode}")
        else:
            self.connection_label.setText("Hardware camera not connected.")
            self.ip_label.setText("Camera IP: -")
            self.mode_label.setText("Mode: Drag-and-drop")

    def set_values(self, exposure_us: float, gain: int):
        exp_val = max(self.exposure_spin.minimum(), min(self.exposure_spin.maximum(), int(round(exposure_us))))
        gain_val = max(self.gain_spin.minimum(), min(self.gain_spin.maximum(), int(gain)))
        self.exposure_spin.blockSignals(True)
        self.exposure_slider.blockSignals(True)
        self.gain_spin.blockSignals(True)
        self.gain_slider.blockSignals(True)
        self.exposure_spin.setValue(exp_val)
        self.exposure_slider.setValue(exp_val)
        self.gain_spin.setValue(gain_val)
        self.gain_slider.setValue(gain_val)
        self.exposure_spin.blockSignals(False)
        self.exposure_slider.blockSignals(False)
        self.gain_spin.blockSignals(False)
        self.gain_slider.blockSignals(False)
        self.value_status.setText(f"Exposure: {exp_val} us | Gain: {gain_val}")

    def _emit_settings_changed(self):
        exposure_us = float(self.exposure_spin.value())
        gain = int(self.gain_spin.value())
        self.value_status.setText(f"Exposure: {int(exposure_us)} us | Gain: {gain}")
        self.settings_changed.emit(self.camera_id, exposure_us, gain)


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
        self._devices = []
        # Per-camera hardware state — both cameras can be active simultaneously.
        self._active_hardware = {1: None, 2: None}
        self._grab_workers = {1: None, 2: None}
        self._capture_enabled = {1: False, 2: False}
        self._recording_writers = {1: None, 2: None}
        self._recording_paths = {1: None, 2: None}
        project_root = get_base_dir()
        self._capture_dir = project_root / "captures"
        self._recording_dir = project_root / "recordings"
        self._capture_dir.mkdir(parents=True, exist_ok=True)
        self._recording_dir.mkdir(parents=True, exist_ok=True)

        # ── Far-left: camera hardware settings ──
        cam_settings_widget = QWidget()
        cs_layout = QVBoxLayout(cam_settings_widget)
        cs_layout.setContentsMargins(0, 0, 4, 0)
        cs_layout.setSpacing(12)

        # Exit button - top-left of this panel, above camera hardware
        _exit_btn = QPushButton(".")
        _exit_btn.setFixedSize(24, 24)

        _exit_btn.setStyleSheet(
            "QPushButton { background: transparent; color: #888888;"
            " border: none; font-size: 16px; font-weight: bold; }"
            "QPushButton:hover { color: #aaaaaa; }"
            "QPushButton:pressed { color: #555555; }"
        )
        _exit_btn.clicked.connect(self.close)
        _exit_row = QHBoxLayout()
        _exit_row.setContentsMargins(0, 0, 0, 0)
        _exit_row.addWidget(_exit_btn)
        _exit_row.addStretch()
        cs_layout.addLayout(_exit_row)

        self.hardware_panel1 = CameraHardwarePanel(1)
        self.hardware_panel2 = CameraHardwarePanel(2)
        cs_layout.addWidget(self.hardware_panel1)
        cs_layout.addWidget(self.hardware_panel2)

        # Simplified exposure/gain control for both cameras
        self.simplified_exposure_gain = SimplifiedExposureGainPanel()
        cs_layout.addWidget(self.simplified_exposure_gain)

        # Keep the tabs available but hidden (for potential future use or settings detail)
        self.cam_settings_tabs = QTabWidget()
        self.cam_settings_tabs.setDocumentMode(True)
        self.cam_settings_tabs.setTabPosition(QTabWidget.North)
        self.cam_settings_tab1 = CameraSettingsTab(1)
        self.cam_settings_tab2 = CameraSettingsTab(2)
        self.cam_settings_tabs.addTab(self.cam_settings_tab1, "Cam Settings 1")
        self.cam_settings_tabs.addTab(self.cam_settings_tab2, "Cam Settings 2")
        # Don't add tabs to left panel - use simplified panel instead
        self.cam_settings_tabs.hide()
        
        cs_layout.addStretch()
        
        # Connect simplified panel to settings tabs for unified control
        self.simplified_exposure_gain.settings_changed.connect(self._on_exposure_gain_changed)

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
        self.received1 = ReceivedImagePanel()
        self.received2 = ReceivedImagePanel()
        self._camera_panels = {
            1: self.camera1,
            2: self.camera2,
        }
        self._received_panels = {
            1: self.received1,
            2: self.received2,
        }
        self._hardware_panels = {
            1: self.hardware_panel1,
            2: self.hardware_panel2,
        }
        self._cam_settings_tabs = {
            1: self.cam_settings_tab1,
            2: self.cam_settings_tab2,
        }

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
            image_row = QHBoxLayout()
            image_row.setContentsMargins(0, 0, 0, 0)
            image_row.setSpacing(8)
            received_column = QVBoxLayout()
            received_title = QLabel("Received Image")
            received_title.setAlignment(Qt.AlignCenter)
            received_title.setStyleSheet("color: #aaaaaa; font-size: 11px;")
            received_column.addWidget(received_title)
            received_column.addWidget(self._received_panels[cam_id])
            received_column.addStretch()
            image_row.addLayout(received_column)
            image_row.addWidget(cam)
            v.addLayout(image_row)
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
        self.settings = SettingsPanel(
            self.camera1, self.camera2,
            camera_settings=self._get_recipe_camera_settings,
        )

        splitter.addWidget(cam_settings_widget)
        splitter.addWidget(centre_widget)
        splitter.addWidget(self.settings)
        splitter.setSizes([220, 1070, 630])
        splitter.setCollapsible(0, False)
        splitter.setCollapsible(1, False)
        splitter.setCollapsible(2, False)

        root.addWidget(splitter)

        for panel in self._hardware_panels.values():
            panel.hardware_toggled.connect(self._on_hardware_toggled)
            panel.selection_changed.connect(self._on_device_selection_changed)
            panel.refresh_requested.connect(self.refresh_camera_devices)
            panel.capture_requested.connect(self._on_capture_requested)
            panel.record_toggled.connect(self._on_record_toggled)
            # Connect trigger parameter changes
            panel.trigger_delay_spin.valueChanged.connect(
                lambda value, cid=panel.camera_id: self._apply_trigger_parameters(cid)
            )
            panel.trigger_interval_spin.valueChanged.connect(
                lambda value, cid=panel.camera_id: self._apply_trigger_parameters(cid)
            )

        for tab in self._cam_settings_tabs.values():
            tab.settings_changed.connect(self._on_basic_settings_changed)

        self.refresh_camera_devices()
        self._update_cam_settings_tabs()

    def _get_recipe_camera_settings(self, values=None, apply=False):
        if apply:
            for camera_id, state in values.items():
                camera_id = int(camera_id)
                panel = self._hardware_panels[camera_id]
                panel.trigger_delay_spin.setValue(int(state.get("trigger_delay", 0)))
                panel.trigger_interval_spin.setValue(int(state.get("trigger_interval", 0)))
                self.simplified_exposure_gain.set_values(
                    camera_id, state.get("exposure_us", 5), state.get("gain", 64)
                )
                ip = state.get("camera_ip")
                if ip:
                    index = panel.device_combo.findData(ip)
                    if index >= 0:
                        panel.device_combo.setCurrentIndex(index)
            return
        return {
            str(camera_id): {
                "camera_ip": panel.selected_camera_ip(),
                "exposure_us": self.simplified_exposure_gain.cam1_exposure_spin.value()
                    if camera_id == 1 else self.simplified_exposure_gain.cam2_exposure_spin.value(),
                "gain": self.simplified_exposure_gain.cam1_gain_spin.value()
                    if camera_id == 1 else self.simplified_exposure_gain.cam2_gain_spin.value(),
                "trigger_delay": panel.trigger_delay_spin.value(),
                "trigger_interval": panel.trigger_interval_spin.value(),
            }
            for camera_id, panel in self._hardware_panels.items()
        }

    def closeEvent(self, event):
        self.settings.shutdown()
        self._stop_recording(1)
        self._stop_recording(2)
        self._stop_all_cameras()
        super().closeEvent(event)

    def refresh_camera_devices(self):
        import datetime
        log_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "camera_debug.log")
        def _log(msg):
            line = f"{datetime.datetime.now().isoformat()} {msg}"
            print(line)
            try:
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
            except Exception:
                pass

        _log("refresh_camera_devices() called")
        try:
            self._devices = enumerate_gige_cameras()
            _log(f"enumerate_gige_cameras() returned {len(self._devices)} device(s): "
                 f"{[d.camera_ip for d in self._devices]}")
            if not self._devices:
                status = "No MV-34GC-GE GigE camera detected. Drag-and-drop remains available."
                for panel in self._hardware_panels.values():
                    panel.set_status(status)
            for panel in self._hardware_panels.values():
                panel.set_devices(self._devices)
        except ChinaVisionUnavailableError as exc:
            _log(f"ChinaVisionUnavailableError: {exc}")
            self._devices = []
            for panel in self._hardware_panels.values():
                panel.set_devices([])
                panel.set_status(str(exc))
        except Exception as exc:
            import traceback
            _log("Exception during enumeration:\n" + traceback.format_exc())
            self._devices = []
            for panel in self._hardware_panels.values():
                panel.set_devices([])
                panel.set_status(f"Camera enumeration failed: {exc}")
        self._update_cam_settings_tabs()

    def _on_hardware_toggled(self, camera_id: int, enabled: bool):
        if enabled:
            # Both cameras can be active simultaneously - no longer mutually exclusive.
            self._activate_hardware_camera(camera_id)
        else:
            self._stop_recording(camera_id)
            self._camera_panels[camera_id].set_hardware_enabled(False)
            self._hardware_panels[camera_id].set_status("Drag-and-drop mode enabled.")
            self._stop_camera(camera_id)
        self._update_cam_settings_tabs()

    def _on_device_selection_changed(self, camera_id: int):
        self._hardware_panels[camera_id]._update_host_label(self._devices)
        if self._active_hardware.get(camera_id) is not None:
            self._activate_hardware_camera(camera_id)
        self._update_cam_settings_tabs()

    def _on_basic_settings_changed(self, camera_id: int, exposure_us: float, gain: int):
        camera = self._active_hardware.get(camera_id)
        if camera is None:
            return
        try:
            camera.set_setting("ExposureTime", exposure_us)
            camera.set_setting("AnalogGain", gain)
        except ChinaVisionError as exc:
            self._hardware_panels[camera_id].set_status(str(exc))

    def _on_exposure_gain_changed(self, camera_id: int, exposure_us: float, gain: int):
        """Handle exposure/gain changes from simplified panel."""
        self._on_basic_settings_changed(camera_id, exposure_us, gain)
        # Also update the corresponding settings tab if it's the active camera
        if camera_id in self._cam_settings_tabs:
            self._cam_settings_tabs[camera_id].set_values(exposure_us, gain)

    def _activate_hardware_camera(self, camera_id: int):
        self._stop_camera(camera_id)
        device = self._selected_device(camera_id)
        if device is None:
            self._hardware_panels[camera_id].set_status("Select a detected MV-34GC-GE camera IP first.")
            self._camera_panels[camera_id].set_hardware_enabled(True)
            self._camera_panels[camera_id].set_source_status("No hardware camera selected")
            self._update_cam_settings_tabs()
            return
        try:
            camera = ChinaVisionCamera(device)
            camera.open()
        except ChinaVisionError as exc:
            self._active_hardware[camera_id] = None
            self._hardware_panels[camera_id].set_status(str(exc))
            self._camera_panels[camera_id].set_hardware_enabled(True)
            self._camera_panels[camera_id].set_source_status("Hardware open failed")
            self._update_cam_settings_tabs()
            return

        self._active_hardware[camera_id] = camera
        self._camera_panels[camera_id].set_hardware_enabled(True)
        
        # Apply trigger parameters from the left panel controls
        panel = self._hardware_panels[camera_id]
        try:
            delay = panel.trigger_delay_spin.value()
            interval = panel.trigger_interval_spin.value()
            camera.set_trigger_delay(delay)
            camera.set_trigger_interval(interval)
        except ChinaVisionError as exc:
            panel.set_status(f"Trigger parameter update failed: {exc}")
        
        self._hardware_panels[camera_id].set_status(
            f"Connected to {device.display_name} via {device.host_ip or 'unknown host NIC'}."
        )

        # Start background grab worker - read_frame() blocks until hardware trigger fires.
        worker = _FrameGrabWorker(camera, parent=self)
        worker.frame_ready.connect(lambda frame, cid=camera_id: self._on_frame_ready(cid, frame))
        worker.error.connect(
            lambda msg, cid=camera_id: self._hardware_panels[cid].set_status(msg)
        )
        self._grab_workers[camera_id] = worker
        worker.start()
        self._camera_panels[camera_id].set_source_status("Waiting for hardware trigger")
        self._sync_tab_settings_from_camera(camera_id)
        self._update_cam_settings_tabs()

    def _on_capture_requested(self, camera_id: int, enabled: bool):
        panel = self._hardware_panels[camera_id]
        if enabled and self._active_hardware.get(camera_id) is None:
            self._capture_enabled[camera_id] = False
            panel.set_capturing(False)
            panel.set_status("Capture unavailable. Enable hardware for this camera first.")
            return
        self._capture_enabled[camera_id] = enabled
        if enabled:
            panel.set_status("Capture active. Waiting for hardware-triggered images...")
        else:
            panel.set_status("Capture stopped.")

    def _on_record_toggled(self, camera_id: int, enabled: bool):
        if enabled:
            self._start_recording(camera_id)
        else:
            self._stop_recording(camera_id)

    def _apply_trigger_parameters(self, camera_id: int) -> None:
        """Apply trigger delay and interval settings from the left panel to the active camera."""
        camera = self._active_hardware.get(camera_id)
        if camera is None:
            return
        panel = self._hardware_panels[camera_id]
        try:
            delay = panel.trigger_delay_spin.value()
            interval = panel.trigger_interval_spin.value()
            camera.set_trigger_delay(delay)
            camera.set_trigger_interval(interval)
            print(f"[DEBUG] Camera {camera_id}: Updated trigger delay={delay}us, interval={interval}us")
        except ChinaVisionError as exc:
            print(f"[DEBUG] Camera {camera_id}: Failed to update trigger parameters - {exc}")
            panel.set_status(f"Trigger parameter update failed: {exc}")

    def _save_capture_frame(self, camera_id: int, frame):
        now = datetime.now()
        date_text = now.strftime("%Y-%m-%d")
        timestamp = now.strftime("%Y-%m-%d_%H-%M-%S_%f")[:-3]
        camera_dir = self._capture_dir / date_text / f"camera_{camera_id}"
        camera_dir.mkdir(parents=True, exist_ok=True)
        image_path = camera_dir / f"{timestamp}.png"
        ok = cv2.imwrite(str(image_path), frame)
        return image_path if ok else None

    def _start_recording(self, camera_id: int):
        panel = self._hardware_panels[camera_id]
        camera = self._active_hardware.get(camera_id)
        if camera is None:
            panel.set_recording(False)
            panel.set_status("Record unavailable. Enable hardware for this camera first.")
            return

        if self._recording_writers[camera_id] is not None:
            panel.set_recording(True)
            return

        frame = self._camera_panels[camera_id].original_image
        if frame is None:
            try:
                frame = camera.read_frame()
            except ChinaVisionError as exc:
                panel.set_recording(False)
                panel.set_status(str(exc))
                return
            if frame is None:
                panel.set_recording(False)
                panel.set_status("Record failed. No frame available from hardware.")
                return
            self._camera_panels[camera_id].set_frame(frame, emit_signal=True)

        height, width = frame.shape[:2]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        camera_dir = self._recording_dir / f"camera_{camera_id}"
        camera_dir.mkdir(parents=True, exist_ok=True)
        video_path = camera_dir / f"cam{camera_id}_{timestamp}.mp4"

        writer = cv2.VideoWriter(
            str(video_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            16.0,
            (width, height),
        )
        if not writer.isOpened():
            panel.set_recording(False)
            panel.set_status("Record failed. Could not open video writer.")
            return

        self._recording_writers[camera_id] = writer
        self._recording_paths[camera_id] = video_path
        panel.set_recording(True)
        panel.set_status(f"Recording raw stream: {video_path.name}")

    def _stop_recording(self, camera_id: int):
        writer = self._recording_writers[camera_id]
        if writer is not None:
            writer.release()
        self._recording_writers[camera_id] = None
        path = self._recording_paths[camera_id]
        self._recording_paths[camera_id] = None
        panel = self._hardware_panels.get(camera_id)
        if panel is not None:
            panel.set_recording(False)
            if path is not None:
                panel.set_status(f"Recording saved: {path.name}")

    def _selected_device(self, camera_id: int):
        selected_ip = self._hardware_panels[camera_id].selected_camera_ip()
        return next((device for device in self._devices if device.camera_ip == selected_ip), None)

    def _on_frame_ready(self, camera_id, frame):
        """Called on the main thread when a grab worker receives a triggered frame."""
        if self._active_hardware.get(camera_id) is None:
            return
        self._received_panels[camera_id].set_frame(frame)
        if self._capture_enabled[camera_id]:
            saved_path = self._save_capture_frame(camera_id, frame)
            panel = self._hardware_panels[camera_id]
            if saved_path is None:
                panel.set_status("Capture failed. Could not save image file.")
            else:
                panel.set_status(f"Captured: {saved_path.name}")
        writer = self._recording_writers.get(camera_id)
        if writer is not None:
            writer.write(frame)
        accepted, aligned = self.settings.filter_received_frame(camera_id, frame)
        if accepted and aligned is not None:
            self._camera_panels[camera_id].set_frame(aligned, emit_signal=True)
        else:
            self._camera_panels[camera_id].set_source_status(
                "Rejected - object does not match learned template"
            )

    def _stop_camera(self, camera_id: int):
        """Stop and release the hardware camera for a single camera slot."""
        worker = self._grab_workers.get(camera_id)
        if worker is not None:
            worker.request_stop()
            worker.wait(600)
            self._grab_workers[camera_id] = None
        self._capture_enabled[camera_id] = False
        self._hardware_panels[camera_id].set_capturing(False)
        self._stop_recording(camera_id)
        camera = self._active_hardware.get(camera_id)
        if camera is not None:
            camera.close()
            self._active_hardware[camera_id] = None
        self._update_cam_settings_tabs()

    def _stop_all_cameras(self):
        for camera_id in list(self._active_hardware.keys()):
            self._stop_camera(camera_id)

    def _update_cam_settings_tabs(self):
        for camera_id, tab in self._cam_settings_tabs.items():
            connected = self._active_hardware.get(camera_id) is not None
            self.cam_settings_tabs.setTabEnabled(camera_id - 1, connected)
            if connected:
                device = self._selected_device(camera_id)
                tab.set_state(
                    connected=True,
                    device_name=device.display_name if device is not None else f"Camera {camera_id}",
                    camera_ip=device.camera_ip if device is not None else "",
                    continuous=True,
                )
            else:
                tab.set_state(connected=False)

        current_index = self.cam_settings_tabs.currentIndex()
        if current_index < 0 or not self.cam_settings_tabs.isTabEnabled(current_index):
            for idx in range(self.cam_settings_tabs.count()):
                if self.cam_settings_tabs.isTabEnabled(idx):
                    self.cam_settings_tabs.setCurrentIndex(idx)
                    break

    def _sync_tab_settings_from_camera(self, camera_id: int):
        camera = self._active_hardware.get(camera_id)
        if camera is None:
            return
        exposure_us = 500.0
        gain = 64
        try:
            exposure_us = float(camera.get_setting("ExposureTime"))
        except Exception:
            pass
        try:
            gain = int(camera.get_setting("AnalogGain"))
        except Exception:
            pass
        self._cam_settings_tabs[camera_id].set_values(exposure_us, gain)
        # Also update simplified panel
        self.simplified_exposure_gain.set_values(camera_id, exposure_us, gain)
