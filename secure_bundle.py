from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
from typing import Dict, Union

HEADER = b"BICP1"
DEFAULT_UNLOCK_CODE = "CLIENT-123"


def _derive_key(unlock_code: str) -> bytes:
    return hashlib.sha256(unlock_code.encode("utf-8")).digest()


def _xor_bytes(data: bytes, key: bytes) -> bytes:
    return bytes(byte ^ key[index % len(key)] for index, byte in enumerate(data))


def create_encrypted_package(source_dir: Union[str, os.PathLike[str]], package_path: Union[str, os.PathLike[str]], unlock_code: str) -> Path:
    source_dir = Path(source_dir)
    package_path = Path(package_path)

    if not source_dir.exists() or not source_dir.is_dir():
        raise ValueError("source_dir must be an existing directory")

    manifest: Dict[str, str] = {}
    for item in sorted(source_dir.rglob("*")):
        if not item.is_file():
            continue
        rel_path = item.relative_to(source_dir).as_posix()
        manifest[rel_path] = base64.b64encode(item.read_bytes()).decode("ascii")

    payload = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    encrypted = _xor_bytes(payload, _derive_key(unlock_code))

    package_path.parent.mkdir(parents=True, exist_ok=True)
    package_path.write_bytes(HEADER + b"|" + base64.b85encode(encrypted))
    return package_path


def unlock_package(package_path: Union[str, os.PathLike[str]], unlock_code: str) -> Dict[str, Union[str, bytes]]:
    package_path = Path(package_path)
    if not package_path.exists():
        raise FileNotFoundError(package_path)

    raw = package_path.read_bytes()
    if not raw.startswith(HEADER + b"|"):
        raise ValueError("Unsupported package format")

    encrypted = base64.b85decode(raw[len(HEADER) + 1 :])
    payload = _xor_bytes(encrypted, _derive_key(unlock_code))

    try:
        manifest = json.loads(payload.decode("utf-8"))
    except Exception as exc:
        raise ValueError("Wrong unlock code or damaged package") from exc

    if not isinstance(manifest, dict):
        raise ValueError("Malformed package")

    result: Dict[str, Union[str, bytes]] = {}
    for rel_path, encoded in manifest.items():
        if not isinstance(rel_path, str) or not isinstance(encoded, str):
            continue
        try:
            data = base64.b64decode(encoded.encode("ascii"))
            result[rel_path] = data.decode("utf-8")
        except UnicodeDecodeError:
            result[rel_path] = data
        except Exception as exc:
            raise ValueError("Malformed package payload") from exc
    return result


def extract_package(package_path: Union[str, os.PathLike[str]], unlock_code: str, destination_dir: Union[str, os.PathLike[str]]) -> Path:
    extracted = unlock_package(package_path, unlock_code)
    destination_dir = Path(destination_dir)
    destination_dir.mkdir(parents=True, exist_ok=True)

    for rel_path, contents in extracted.items():
        target_path = destination_dir / rel_path
        target_path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(contents, str):
            target_path.write_text(contents, encoding="utf-8")
        else:
            target_path.write_bytes(contents)
    return destination_dir


def get_default_package_path() -> Path:
    return Path(__file__).resolve().parent / "protected_assets" / "protected_bundle.bin"


def get_default_output_dir() -> Path:
    local_app_data = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    return Path(local_app_data) / "BICP_new" / "protected_assets"


def ensure_default_package(package_path: Union[str, os.PathLike[str]] = None) -> Path:
    package_path = Path(package_path or get_default_package_path())
    if package_path.exists():
        return package_path

    sample_dir = Path(__file__).resolve().parent / "files" / "secure_sample"
    if not sample_dir.exists():
        sample_dir.mkdir(parents=True, exist_ok=True)
        (sample_dir / "recipe.txt").write_text("Customer-only recipe payload", encoding="utf-8")
        (sample_dir / "notes.txt").write_text("Protected assets are decrypted locally after unlock.", encoding="utf-8")

    create_encrypted_package(sample_dir, package_path, DEFAULT_UNLOCK_CODE)
    return package_path
