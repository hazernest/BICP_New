from pathlib import Path

import pytest

from secure_bundle import create_encrypted_package, unlock_package


def test_unlock_package_round_trip(tmp_path: Path) -> None:
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    (source_dir / "recipe.txt").write_text("secret recipe", encoding="utf-8")

    package_path = tmp_path / "protected.bin"
    create_encrypted_package(source_dir, package_path, "CLIENT-123")

    payload = unlock_package(package_path, "CLIENT-123")

    assert payload["recipe.txt"] == "secret recipe"


def test_unlock_package_rejects_wrong_code(tmp_path: Path) -> None:
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    (source_dir / "model.bin").write_bytes(b"abc")

    package_path = tmp_path / "protected.bin"
    create_encrypted_package(source_dir, package_path, "CLIENT-123")

    with pytest.raises(ValueError):
        unlock_package(package_path, "WRONG-CODE")
