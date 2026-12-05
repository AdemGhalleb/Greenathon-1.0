"""Shared, read-only utilities for SmallTrash-Net dataset analysis."""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_PATH = Path(
    r"C:\Users\adgha\Downloads\detect underwater.v1i.yolov11"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports" / "dataset_analysis"
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


@dataclass(frozen=True)
class Annotation:
    class_id: int
    format: str
    bbox: tuple[float, float, float, float]
    polygon: tuple[tuple[float, float], ...] | None = None


@dataclass(frozen=True)
class SplitInfo:
    name: str
    image_dir: Path
    label_dir: Path
    images: tuple[Path, ...]


@dataclass(frozen=True)
class DatasetInfo:
    yaml_path: Path
    root: Path
    class_names: tuple[str, ...]
    splits: dict[str, SplitInfo]
    raw_config: dict[str, Any]


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path(os.environ.get("SMALLTRASH_DATASET", str(DEFAULT_DATASET_PATH))),
        help="Dataset directory containing data.yaml (or the data.yaml file itself).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for generated reports and plots.",
    )


def load_dataset(dataset_path: Path | str) -> DatasetInfo:
    """Load split paths and class names from the dataset's data.yaml."""
    supplied_path = Path(dataset_path).expanduser()
    yaml_path = supplied_path if supplied_path.is_file() else supplied_path / "data.yaml"
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Dataset configuration not found: {yaml_path}")

    try:
        with yaml_path.open("r", encoding="utf-8-sig") as file:
            config = yaml.safe_load(file)
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"Could not read dataset configuration {yaml_path}: {exc}") from exc
    if not isinstance(config, dict):
        raise ValueError(f"Expected a YAML mapping in {yaml_path}")

    raw_names = config.get("names", [])
    if isinstance(raw_names, dict):
        try:
            class_names = tuple(str(raw_names[key]) for key in sorted(raw_names, key=lambda x: int(x)))
        except (TypeError, ValueError):
            raise ValueError("Class names mapping keys in data.yaml must be integer IDs.") from None
    elif isinstance(raw_names, list):
        class_names = tuple(str(name) for name in raw_names)
    else:
        raise ValueError("The 'names' field in data.yaml must be a list or mapping.")

    declared_count = config.get("nc")
    if declared_count is not None and int(declared_count) != len(class_names):
        raise ValueError(
            f"data.yaml declares nc={declared_count}, but provides {len(class_names)} class names."
        )

    root = yaml_path.parent.resolve()
    split_values: dict[str, Any] = {}
    for key, name in (("train", "train"), ("val", "valid"), ("valid", "valid"), ("test", "test")):
        if key in config and name not in split_values:
            split_values[name] = config[key]

    splits: dict[str, SplitInfo] = {}
    for split_name, configured_path in split_values.items():
        if not isinstance(configured_path, str) or not configured_path.strip():
            raise ValueError(f"Invalid {split_name} split path in {yaml_path}: {configured_path!r}")
        image_dir = _resolve_image_directory(configured_path, root, split_name)
        label_dir = image_dir.parent / "labels" if image_dir.name.lower() == "images" else image_dir.parent / "labels"
        images = tuple(
            sorted(
                (
                    path
                    for path in image_dir.rglob("*")
                    if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
                ),
                key=lambda path: str(path).lower(),
            )
        ) if image_dir.is_dir() else ()
        splits[split_name] = SplitInfo(split_name, image_dir, label_dir, images)

    return DatasetInfo(yaml_path.resolve(), root, class_names, splits, config)


def _resolve_image_directory(configured_path: str, root: Path, split_name: str) -> Path:
    raw_path = Path(configured_path)
    candidates: list[Path] = []
    if raw_path.is_absolute():
        candidates.append(raw_path)
    else:
        candidates.append((root / raw_path).resolve())
        # Roboflow exports can contain ../train/images while the images are
        # physically in the export root's train/images directory.
        remaining_parts = [part for part in raw_path.parts if part not in ("..", ".", "")]
        if remaining_parts:
            candidates.append((root.joinpath(*remaining_parts)).resolve())
        candidates.append((root / split_name / "images").resolve())
        if split_name == "valid":
            candidates.append((root / "val" / "images").resolve())
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return candidates[0]


def label_path_for_image(image_path: Path, split: SplitInfo) -> Path:
    """Map an image to its corresponding YOLO label file."""
    try:
        relative = image_path.relative_to(split.image_dir)
    except ValueError:
        relative = Path(image_path.name)
    return split.label_dir / relative.with_suffix(".txt")


def parse_annotation_line(line: str) -> tuple[Annotation | None, str | None]:
    """Parse YOLO detection (xywh) or segmentation (polygon) annotation rows."""
    parts = line.split()
    if not parts:
        return None, "blank annotation line"
    try:
        class_value = float(parts[0])
    except ValueError:
        return None, "class ID is not numeric"
    if not class_value.is_integer():
        return None, "class ID is not an integer"
    class_id = int(class_value)

    try:
        values = [float(value) for value in parts[1:]]
    except ValueError:
        return None, "coordinate is not numeric"
    if not all(value == value and abs(value) != float("inf") for value in values):
        return None, "coordinates must be finite numbers"

    if len(values) == 4:
        center_x, center_y, width, height = values
        return Annotation(
            class_id,
            "detection",
            (center_x - width / 2, center_y - height / 2, width, height),
        ), None

    if len(values) >= 6 and len(values) % 2 == 0:
        points = tuple(zip(values[::2], values[1::2]))
        xs = [point[0] for point in points]
        ys = [point[1] for point in points]
        left, top = min(xs), min(ys)
        return Annotation(
            class_id,
            "segmentation",
            (left, top, max(xs) - left, max(ys) - top),
            points,
        ), None

    return None, (
        "expected class + 4 detection coordinates or class + an even number "
        "of at least 6 polygon coordinates"
    )


def read_annotation_file(path: Path) -> tuple[list[tuple[int, Annotation]], list[dict[str, Any]], bool]:
    """Return parsed rows, row errors, and whether the file is empty."""
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError) as exc:
        return [], [{"line": None, "reason": f"could not read annotation: {exc}"}], False
    if not text.strip():
        return [], [], True

    annotations: list[tuple[int, Annotation]] = []
    errors: list[dict[str, Any]] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        annotation, error = parse_annotation_line(line)
        if error:
            errors.append({"line": line_number, "content": line, "reason": error})
        elif annotation is not None:
            annotations.append((line_number, annotation))
    return annotations, errors, False
