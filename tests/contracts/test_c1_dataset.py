"""Contract C1 checks for the prepared detection dataset.

The data is intentionally optional in a fresh checkout. Once the balanced
dataset is present, these checks validate its required paths, class mapping,
and any published SHA-256 manifest.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[2]
BALANCED = ROOT / "data" / "balanced"


def _load_classes(path: Path) -> dict[int, str]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(raw, dict), f"Expected class mapping in {path}"
    return {int(class_id): str(name) for class_id, name in raw.items()}


def test_c1_balanced_layout_and_class_ids() -> None:
    classes_file = ROOT / "data" / "classes.yaml"
    if not BALANCED.exists() or not classes_file.exists():
        pytest.skip("C1 balanced dataset or data/classes.yaml is not prepared")

    classes = _load_classes(classes_file)
    assert classes, "The class mapping must not be empty"
    assert sorted(classes) == list(range(len(classes))), "Class IDs must be contiguous from zero"

    for split in ("train", "val", "test"):
        images = BALANCED / "images" / split
        labels = BALANCED / "labels" / split
        assert images.is_dir(), f"Missing image directory: {images}"
        assert labels.is_dir(), f"Missing label directory: {labels}"

    data_yaml = yaml.safe_load((BALANCED / "data.yaml").read_text(encoding="utf-8"))
    assert isinstance(data_yaml, dict)
    names = data_yaml.get("names")
    if isinstance(names, list):
        names = dict(enumerate(names))
    assert {int(k): str(v) for k, v in names.items()} == classes


def test_c1_manifest_hashes() -> None:
    manifest = ROOT / "data" / "manifest.sha256"
    if not manifest.is_file():
        pytest.skip("C1 data/manifest.sha256 is not prepared")

    entries = 0
    for line_number, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            expected, relative = line.split(maxsplit=1)
        except ValueError as exc:
            raise AssertionError(f"Malformed manifest line {line_number}") from exc
        relative = relative.lstrip(" *")
        path = (ROOT / relative).resolve()
        assert path.is_relative_to(ROOT.resolve()), f"Manifest path escapes repository: {relative}"
        assert path.is_file(), f"Manifest file is missing: {relative}"
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        assert actual == expected, f"SHA-256 mismatch: {relative}"
        entries += 1

    assert entries, "The SHA-256 manifest must contain at least one file"
