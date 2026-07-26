"""Centralized path resolution for source-run vs. frozen (PyInstaller) exe.

Two distinct roots are exposed:

External root  - user-facing, editable, persistent data: recipes, captured
                 images, recordings, camera config. This ALWAYS lives next
                 to the .exe (or the project root in dev mode), never inside
                 a temp bundle, so operators can find/back up their data and
                 it survives across app updates.

Internal root  - bundled, read-only resources that should stay hidden from
                 casual users (the security rolling-codes table). In a
                 frozen build this resolves inside PyInstaller's extracted
                 bundle directory (sys._MEIPASS for --onefile, or the
                 app's internal/_internal folder for --onedir) instead of
                 sitting next to the exe as a plain editable file.

Import this module instead of hardcoding `Path(__file__).resolve().parents[N]`
anywhere persistent/user data or bundled resources are located.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def is_frozen() -> bool:
    """True when running as a PyInstaller-built executable."""
    return bool(getattr(sys, "frozen", False))


def external_root() -> Path:
    """Directory for user-facing, editable, persistent data.

    Frozen exe -> folder containing the .exe.
    Source run -> project root (this file's directory).
    """
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def internal_root() -> Path:
    """Directory for bundled, read-only resources hidden inside the package.

    Frozen exe -> PyInstaller's bundle resource dir (sys._MEIPASS for
                  --onefile builds, or the exe's own folder for --onedir
                  builds where data was added alongside the internals).
    Source run -> project root (same as external_root in dev mode).
    """
    if is_frozen():
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
    return Path(__file__).resolve().parent


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def recipes_dir() -> Path:
    return _ensure_dir(external_root() / "files" / "recipes")


def captures_dir() -> Path:
    return _ensure_dir(external_root() / "captures")


def recordings_dir() -> Path:
    return _ensure_dir(external_root() / "recordings")


def models_dir(*parts: str) -> Path:
    p = external_root() / "models"
    for part in parts:
        p = p / part
    return _ensure_dir(p)


def cam_config_path() -> Path:
    """Operator-tunable camera parameters — external and editable."""
    return external_root() / "cam.config"


def codes_csv_path() -> Path:
    """Rolling security-login codes — bundled inside the app, not a plain
    file an end user can browse to and open next to the exe."""
    return internal_root() / "codes.csv"


def protected_package_path() -> Path:
    """Encrypted package containing protected assets shipped with the app."""
    return internal_root() / "protected_assets" / "protected_bundle.bin"


def protected_output_dir() -> Path:
    """Local app-data directory for decrypted protected assets."""
    local_app_data = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    return _ensure_dir(Path(local_app_data) / "BICP_new" / "protected_assets")
