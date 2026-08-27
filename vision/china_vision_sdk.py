from __future__ import annotations

import os
import inspect
import platform
import socket
import sys
from dataclasses import dataclass
from pathlib import Path
from vision.app_paths import get_base_dir
from typing import List, Optional

import cv2
import numpy as np

SDK_ROOT = Path(r"C:\Program Files (x86)\ChinaVision")
SDK_DLL_DIRS = [
    SDK_ROOT / "SDK" / "X64",
    SDK_ROOT / "SDK",
    SDK_ROOT / "ChinaVision",
]
SDK_PYTHON_DEMO_ZIP = SDK_ROOT / "Demo" / "Python" / "python_demo.zip"

_mvsdk = None
_setting_defs = None


@dataclass(frozen=True)
class CameraDevice:
    index: int
    name: str
    product_name: str
    serial_number: str
    port_type: str
    camera_ip: str
    subnet_mask: str
    gateway: str
    host_ip: str
    host_mask: str
    host_gateway: str
    _dev_info: object

    @property
    def display_name(self) -> str:
        ip = self.camera_ip or "No IP"
        return f"{self.name} [{ip}]"


class ChinaVisionError(RuntimeError):
    pass


class ChinaVisionUnavailableError(ChinaVisionError):
    pass


class ChinaVisionCamera:
    def __init__(self, device: CameraDevice):
        self.device = device
        self._mvsdk = _load_mvsdk()
        self._handle = 0
        self._capability = None
        self._frame_buffer = 0
        self._mono_camera = False

    # Default config path — can be overridden per-instance.
    # Resolved relative to the repo root so it works on any machine
    # (previously hardcoded to a dev-only path, which silently failed to
    # load and caused the camera to fall back to continuous free-run mode).
    DEFAULT_CONFIG_PATH: str = str(get_base_dir() / "cam.config")

    def open(self, config_path: str = None) -> None:
        if self._handle:
            return
        try:
            self._handle = self._mvsdk.CameraInit(self.device._dev_info, -1, -1)
        except self._mvsdk.CameraException as exc:
            raise ChinaVisionError(
                f"CameraInit failed for {self.device.display_name}: {exc.message}"
            ) from exc

        self._capability = self._mvsdk.CameraGetCapability(self._handle)
        self._mono_camera = bool(self._capability.sIspCapacity.bMonoSensor)
        pixel_format = (
            self._mvsdk.CAMERA_MEDIA_TYPE_MONO8
            if self._mono_camera
            else self._mvsdk.CAMERA_MEDIA_TYPE_BGR8
        )
        self._mvsdk.CameraSetIspOutFormat(self._handle, pixel_format)

        # Load all camera parameters from config file if available.
        # This applies the exact same settings used in ChinaVision software
        # (exposure, gain, resolution, trigger mode, etc.).
        cfg = config_path or self.DEFAULT_CONFIG_PATH
        config_loaded = False
        if cfg:
            try:
                self._mvsdk.CameraReadParameterFromFile(self._handle, cfg)
                config_loaded = True
            except Exception:
                pass  # Fall back to manual defaults below

        if not config_loaded:
            # Fallback: continuous (free-run) mode, sensible defaults
            self._mvsdk.CameraSetTriggerMode(self._handle, 0)
            self._mvsdk.CameraSetAeState(self._handle, 0)
            self._mvsdk.CameraSetExposureTime(self._handle, 200)

        resolution = self._capability.sResolutionRange
        frame_bytes = resolution.iWidthMax * resolution.iHeightMax * (1 if self._mono_camera else 3)
        self._frame_buffer = self._mvsdk.CameraAlignMalloc(frame_bytes, 16)
        self._mvsdk.CameraPlay(self._handle)

    def close(self) -> None:
        if self._handle:
            self._mvsdk.CameraUnInit(self._handle)
            self._handle = 0
        if self._frame_buffer:
            self._mvsdk.CameraAlignFree(self._frame_buffer)
            self._frame_buffer = 0

    def read_frame(self) -> Optional[np.ndarray]:
        if not self._handle:
            raise ChinaVisionError("Camera is not open.")
        try:
            raw_data, frame_head = self._mvsdk.CameraGetImageBuffer(self._handle, 200)
            self._mvsdk.CameraImageProcess(self._handle, raw_data, self._frame_buffer, frame_head)
            self._mvsdk.CameraReleaseImageBuffer(self._handle, raw_data)
            if platform.system() == "Windows":
                self._mvsdk.CameraFlipFrameBuffer(self._frame_buffer, frame_head, 1)
            frame_data = (self._mvsdk.c_ubyte * frame_head.uBytes).from_address(self._frame_buffer)
            frame = np.frombuffer(frame_data, dtype=np.uint8)
            channels = 1 if frame_head.uiMediaType == self._mvsdk.CAMERA_MEDIA_TYPE_MONO8 else 3
            frame = frame.reshape((frame_head.iHeight, frame_head.iWidth, channels))
            if channels == 1:
                frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            return frame
        except self._mvsdk.CameraException as exc:
            if exc.error_code == self._mvsdk.CAMERA_STATUS_TIME_OUT:
                return None
            raise ChinaVisionError(
                f"CameraGetImageBuffer failed for {self.device.display_name}: {exc.message}"
            ) from exc

    def get_setting(self, suffix: str, *args):
        if not self._handle:
            raise ChinaVisionError("Camera is not open.")
        getter = getattr(self._mvsdk, f"CameraGet{suffix}", None)
        if getter is None:
            raise ChinaVisionError(f"CameraGet{suffix} is not available in SDK.")
        try:
            return getter(self._handle, *args)
        except self._mvsdk.CameraException as exc:
            raise ChinaVisionError(f"CameraGet{suffix} failed: {exc.message}") from exc

    def set_setting(self, suffix: str, *args):
        if not self._handle:
            raise ChinaVisionError("Camera is not open.")
        setter = getattr(self._mvsdk, f"CameraSet{suffix}", None)
        if setter is None:
            raise ChinaVisionError(f"CameraSet{suffix} is not available in SDK.")
        try:
            return setter(self._handle, *args)
        except self._mvsdk.CameraException as exc:
            raise ChinaVisionError(f"CameraSet{suffix} failed: {exc.message}") from exc

    def set_trigger_delay(self, delay_us: int) -> None:
        """Set hardware trigger delay in microseconds."""
        if not self._handle:
            raise ChinaVisionError("Camera is not open.")
        try:
            self._mvsdk.CameraSetExtTrigDelayTime(self._handle, delay_us)
        except self._mvsdk.CameraException as exc:
            raise ChinaVisionError(f"Failed to set trigger delay: {exc.message}") from exc

    def get_trigger_delay(self) -> int:
        """Get hardware trigger delay in microseconds."""
        if not self._handle:
            raise ChinaVisionError("Camera is not open.")
        try:
            return self._mvsdk.CameraGetExtTrigDelayTime(self._handle)
        except self._mvsdk.CameraException as exc:
            raise ChinaVisionError(f"Failed to get trigger delay: {exc.message}") from exc

    def set_trigger_interval(self, interval_us: int) -> None:
        """Set minimum interval between triggers in microseconds."""
        if not self._handle:
            raise ChinaVisionError("Camera is not open.")
        try:
            self._mvsdk.CameraSetExtTrigIntervalTime(self._handle, interval_us)
        except self._mvsdk.CameraException as exc:
            raise ChinaVisionError(f"Failed to set trigger interval: {exc.message}") from exc

    def get_trigger_interval(self) -> int:
        """Get minimum interval between triggers in microseconds."""
        if not self._handle:
            raise ChinaVisionError("Camera is not open.")
        try:
            return self._mvsdk.CameraGetExtTrigIntervalTime(self._handle)
        except self._mvsdk.CameraException as exc:
            raise ChinaVisionError(f"Failed to get trigger interval: {exc.message}") from exc


def enumerate_gige_cameras() -> List[CameraDevice]:
    mvsdk = _load_mvsdk()
    devices = []
    for index, dev_info in enumerate(mvsdk.CameraEnumerateDevice()):
        camera_ip = ""
        subnet_mask = ""
        gateway = ""
        host_ip = ""
        host_mask = ""
        host_gateway = ""
        try:
            camera_ip, subnet_mask, gateway, host_ip, host_mask, host_gateway = mvsdk.CameraGigeGetIp(dev_info)
        except Exception:
            pass
        devices.append(
            CameraDevice(
                index=index,
                name=dev_info.GetFriendlyName() or f"Camera {index + 1}",
                product_name=dev_info.GetProductName(),
                serial_number=dev_info.GetSn(),
                port_type=dev_info.GetPortType(),
                camera_ip=camera_ip,
                subnet_mask=subnet_mask,
                gateway=gateway,
                host_ip=host_ip,
                host_mask=host_mask,
                host_gateway=host_gateway,
                _dev_info=dev_info,
            )
        )
    return devices


def available_host_ipv4_addresses() -> List[str]:
    host_ips = {"127.0.0.1"}
    try:
        hostname = socket.gethostname()
        for info in socket.getaddrinfo(hostname, None, family=socket.AF_INET):
            host_ips.add(info[4][0])
    except socket.gaierror:
        pass
    return sorted(host_ips)


def sdk_setting_definitions() -> List[dict]:
    global _setting_defs
    if _setting_defs is not None:
        return _setting_defs

    mvsdk = _load_mvsdk()
    definitions = []
    for name in dir(mvsdk):
        if not name.startswith("CameraSet"):
            continue
        suffix = name[len("CameraSet"):]
        getter_name = f"CameraGet{suffix}"
        if not hasattr(mvsdk, getter_name):
            continue

        setter = getattr(mvsdk, name)
        getter = getattr(mvsdk, getter_name)
        try:
            set_sig = inspect.signature(setter)
            get_sig = inspect.signature(getter)
        except Exception:
            continue

        set_params = [param.name for param in set_sig.parameters.values() if param.name != "hCamera"]
        get_params = [param.name for param in get_sig.parameters.values() if param.name != "hCamera"]

        definitions.append(
            {
                "suffix": suffix,
                "setter": name,
                "getter": getter_name,
                "set_params": set_params,
                "get_params": get_params,
            }
        )

    definitions.sort(key=lambda item: item["suffix"].lower())
    _setting_defs = definitions
    return _setting_defs


def _load_mvsdk():
    global _mvsdk
    if _mvsdk is not None:
        return _mvsdk
    if not SDK_PYTHON_DEMO_ZIP.exists():
        raise ChinaVisionUnavailableError(
            f"ChinaVision Python demo not found at {SDK_PYTHON_DEMO_ZIP}."
        )
    for dll_dir in SDK_DLL_DIRS:
        if dll_dir.exists() and hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(dll_dir))
    if str(SDK_PYTHON_DEMO_ZIP) not in sys.path:
        sys.path.insert(0, str(SDK_PYTHON_DEMO_ZIP))
    try:
        import mvsdk  # type: ignore
    except Exception as exc:
        raise ChinaVisionUnavailableError(f"Failed to import ChinaVision SDK binding: {exc}") from exc
    _mvsdk = mvsdk
    return _mvsdk
