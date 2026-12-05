"""Create a separate YOLO detection copy from YOLO segmentation annotations."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import yaml

from analysis_utils import (
    DEFAULT_DATASET_PATH,
    IMAGE_EXTENSIONS,
    PROJECT_ROOT,
    DatasetInfo,
    SplitInfo,
    label_path_for_image,
    load_dataset,
    parse_annotation_line,
    read_annotation_file,
)


DEFAULT_CONVERTED_DIR = PROJECT_ROOT / "data" / "processed" / "detection"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "reports" / "dataset_analysis" / "detection_conversion_report.json"
DEFAULT_SAMPLE_DIR = PROJECT_ROOT / "reports" / "dataset_analysis" / "detection_conversion_samples"


def _validate_polygon(annotation: Any, class_count: int, location: str) -> None:
    if not 0 <= annotation.class_id < class_count:
        raise ValueError(f"{location}: class ID {annotation.class_id} is outside 0..{class_count - 1}.")
    if annotation.format == "segmentation":
        coordinates = [value for point in annotation.polygon or () for value in point]
        if any(value < 0.0 or value > 1.0 for value in coordinates):
            raise ValueError(f"{location}: polygon coordinates must be normalized to [0, 1].")
    x_min, y_min, width, height = annotation.bbox
    x_max, y_max = x_min + width, y_min + height
    if (
        width <= 0.0
        or height <= 0.0
        or x_min < 0.0
        or y_min < 0.0
        or x_max > 1.0
        or y_max > 1.0
    ):
        raise ValueError(f"{location}: derived bounding box is degenerate or outside [0, 1].")


def _detection_line(class_id: int, bbox: tuple[float, float, float, float]) -> str:
    x_min, y_min, width, height = bbox
    center_x = x_min + width / 2.0
    center_y = y_min + height / 2.0
    values = (center_x, center_y, width, height)
    if any(not 0.0 <= value <= 1.0 for value in values) or width <= 0 or height <= 0:
        raise ValueError(f"Converted YOLO coordinates are invalid: {values}")
    return f"{class_id} " + " ".join(f"{value:.10g}" for value in values)


def _prepare_split(
    split: SplitInfo,
    dataset: DatasetInfo,
) -> tuple[list[dict[str, Any]], Counter[int], Counter[str], int]:
    records: list[dict[str, Any]] = []
    classes: Counter[int] = Counter()
    formats: Counter[str] = Counter()
    empty_label_count = 0
    matched_labels: set[Path] = set()

    for image_path in split.images:
        source_label = label_path_for_image(image_path, split)
        if not source_label.is_file():
            raise FileNotFoundError(
                f"Cannot convert {image_path}: corresponding annotation is missing ({source_label})."
            )
        matched_labels.add(source_label.resolve())
        annotations, errors, is_empty = read_annotation_file(source_label)
        if errors:
            raise ValueError(f"Invalid annotation in {source_label}: {errors[0]}")
        if is_empty:
            empty_label_count += 1

        output_lines: list[str] = []
        segmentation_polygon_count = 0
        for line_number, annotation in annotations:
            location = f"{source_label}:{line_number}"
            _validate_polygon(annotation, len(dataset.class_names), location)
            formats[annotation.format] += 1
            segmentation_polygon_count += annotation.format == "segmentation"
            output_lines.append(_detection_line(annotation.class_id, annotation.bbox))
            classes[annotation.class_id] += 1
        records.append(
            {
                "image_path": image_path,
                "source_label": source_label,
                "relative_image": image_path.relative_to(split.image_dir),
                "output_label_text": "\n".join(output_lines),
                "source_annotation_count": len(output_lines),
                "source_segmentation_polygon_count": segmentation_polygon_count,
                "empty_source_label": is_empty,
            }
        )

    orphan_labels = (
        [
            path
            for path in split.label_dir.rglob("*.txt")
            if path.resolve() not in matched_labels
        ]
        if split.label_dir.is_dir()
        else []
    )
    if orphan_labels:
        raise ValueError(
            f"Found {len(orphan_labels)} annotation file(s) without corresponding images "
            f"in split {split.name}: {orphan_labels[0]}"
        )
    return records, classes, formats, empty_label_count


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_converted_label(
    path: Path,
    class_count: int,
) -> tuple[int, Counter[int]]:
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"Could not read converted label {path}: {exc}") from exc
    if not text.strip():
        return 0, Counter()

    row_count = 0
    classes: Counter[int] = Counter()
    for line_number, line in enumerate(text.splitlines(), start=1):
        fields = line.split()
        location = f"{path}:{line_number}"
        if len(fields) != 5:
            raise ValueError(f"{location}: detection rows must have exactly five fields.")
        try:
            class_value = float(fields[0])
            coordinates = [float(value) for value in fields[1:]]
        except ValueError as exc:
            raise ValueError(f"{location}: class and coordinates must be numeric.") from exc
        if not class_value.is_integer():
            raise ValueError(f"{location}: class ID must be an integer.")
        class_id = int(class_value)
        if not 0 <= class_id < class_count:
            raise ValueError(f"{location}: class ID {class_id} is outside the configured range.")
        center_x, center_y, width, height = coordinates
        if any(not 0.0 <= value <= 1.0 for value in coordinates):
            raise ValueError(f"{location}: normalized detection coordinates must be in [0, 1].")
        if (
            width <= 0.0
            or height <= 0.0
            or center_x - width / 2.0 < -1e-9
            or center_y - height / 2.0 < -1e-9
            or center_x + width / 2.0 > 1.0 + 1e-9
            or center_y + height / 2.0 > 1.0 + 1e-9
        ):
            raise ValueError(f"{location}: detection box is degenerate or outside the image.")
        classes[class_id] += 1
        row_count += 1
    return row_count, classes


def _write_yaml(dataset: DatasetInfo, output_dir: Path) -> None:
    config: dict[str, Any] = {
        "path": ".",
        "nc": len(dataset.class_names),
        "names": list(dataset.class_names),
    }
    for source_name, yolo_name in (("train", "train"), ("valid", "val"), ("test", "test")):
        if source_name in dataset.splits:
            config[yolo_name] = f"{source_name}/images"
    yaml_path = output_dir / "data.yaml"
    yaml_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


def _create_visual_samples(
    output_dir: Path,
    dataset: DatasetInfo,
    sample_dir: Path,
    sample_count: int,
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    candidates: list[tuple[str, Path, Path]] = []
    for split_name, split in dataset.splits.items():
        output_images = output_dir / split_name / "images"
        output_labels = output_dir / split_name / "labels"
        for image_path in split.images:
            relative = image_path.relative_to(split.image_dir)
            label_path = output_labels / relative.with_suffix(".txt")
            if label_path.is_file() and label_path.stat().st_size:
                candidates.append((split_name, output_images / relative, label_path))
    selected = rng.sample(candidates, min(sample_count, len(candidates)))
    sample_dir.mkdir(parents=True, exist_ok=True)
    index: list[dict[str, Any]] = []
    for sample_index, (split_name, image_path, label_path) in enumerate(selected, start=1):
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Converted image cannot be decoded: {image_path}")
        height, width = image.shape[:2]
        for line in label_path.read_text(encoding="utf-8").splitlines():
            class_text, x_text, y_text, w_text, h_text = line.split()
            class_id = int(class_text)
            center_x, center_y, box_width, box_height = map(
                float, (x_text, y_text, w_text, h_text)
            )
            x1 = round((center_x - box_width / 2.0) * width)
            y1 = round((center_y - box_height / 2.0) * height)
            x2 = round((center_x + box_width / 2.0) * width)
            y2 = round((center_y + box_height / 2.0) * height)
            color = (
                (37 * class_id + 70) % 220 + 35,
                (97 * class_id + 80) % 220 + 35,
                (157 * class_id + 90) % 220 + 35,
            )
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 3)
            label = f"{dataset.class_names[class_id]} ({class_id})"
            cv2.putText(
                image,
                label,
                (max(0, x1), max(22, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2,
                cv2.LINE_AA,
            )
        target = sample_dir / f"converted_{sample_index:03d}.jpg"
        if not cv2.imwrite(str(target), image):
            raise OSError(f"Could not write converted-annotation preview: {target}")
        index.append(
            {
                "sample_index": sample_index,
                "split": split_name,
                "image": str(image_path.relative_to(output_dir)),
                "label": str(label_path.relative_to(output_dir)),
                "preview": str(target),
            }
        )
    import csv

    index_path = sample_dir / "index.csv"
    with index_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["sample_index", "split", "image", "label", "preview"])
        writer.writeheader()
        writer.writerows(index)
    return index


def convert_dataset(
    dataset_path: Path | str = DEFAULT_DATASET_PATH,
    output_dir: Path | str = DEFAULT_CONVERTED_DIR,
    report_path: Path | str = DEFAULT_REPORT_PATH,
    sample_dir: Path | str = DEFAULT_SAMPLE_DIR,
    sample_count: int = 24,
    seed: int = 42,
) -> dict[str, Any]:
    if sample_count < 1:
        raise ValueError("sample_count must be at least 1.")
    dataset = load_dataset(dataset_path)
    output_dir = Path(output_dir).expanduser().resolve()
    report_path = Path(report_path).expanduser().resolve()
    sample_dir = Path(sample_dir).expanduser().resolve()
    if output_dir == dataset.root or dataset.root in output_dir.parents:
        raise ValueError("Converted output must not be inside or overwrite the original dataset.")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite non-empty converted dataset directory: {output_dir}"
        )

    prepared: dict[str, tuple[list[dict[str, Any]], Counter[int], Counter[str], int]] = {}
    for split_name, split in dataset.splits.items():
        if not split.image_dir.is_dir():
            raise FileNotFoundError(f"Configured image directory is missing: {split.image_dir}")
        prepared[split_name] = _prepare_split(split, dataset)

    output_dir.mkdir(parents=True, exist_ok=True)
    split_reports: dict[str, Any] = {}
    for split_name, (records, source_classes, formats, empty_count) in prepared.items():
        image_output_dir = output_dir / split_name / "images"
        label_output_dir = output_dir / split_name / "labels"
        image_output_dir.mkdir(parents=True, exist_ok=True)
        label_output_dir.mkdir(parents=True, exist_ok=True)
        generated_rows = 0
        generated_classes: Counter[int] = Counter()
        image_copy_mismatches = 0
        for record in records:
            relative = record["relative_image"]
            output_image = image_output_dir / relative
            output_image.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(record["image_path"], output_image)
            if _sha256(record["image_path"]) != _sha256(output_image):
                image_copy_mismatches += 1
            output_label = label_output_dir / relative.with_suffix(".txt")
            output_label.parent.mkdir(parents=True, exist_ok=True)
            output_label.write_text(record["output_label_text"], encoding="utf-8")
            rows, label_classes = _validate_converted_label(output_label, len(dataset.class_names))
            if rows != record["source_annotation_count"]:
                raise ValueError(f"Polygon/box count mismatch for {output_label}.")
            generated_rows += rows
            generated_classes.update(label_classes)

        output_images = [
            path for path in image_output_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ]
        output_labels = list(label_output_dir.rglob("*.txt"))
        if len(output_images) != len(records) or len(output_labels) != len(records):
            raise ValueError(
                f"Image-label correspondence failed for split {split_name}: "
                f"{len(output_images)} images, {len(output_labels)} labels, {len(records)} source images."
            )
        if generated_rows != sum(source_classes.values()):
            raise ValueError(f"Source annotation count differs from converted box count in {split_name}.")
        if generated_classes != source_classes:
            raise ValueError(f"Source and converted class counts differ in split {split_name}.")
        if image_copy_mismatches:
            raise ValueError(
                f"{image_copy_mismatches} copied image(s) failed SHA-256 verification in split {split_name}."
            )
        split_reports[split_name] = {
            "source_image_count": len(records),
            "converted_image_count": len(output_images),
            "source_label_count": len(records),
            "converted_label_count": len(output_labels),
            "source_annotation_count": sum(source_classes.values()),
            "source_segmentation_polygon_count": sum(
                record["source_segmentation_polygon_count"] for record in records
            ),
            "converted_box_count": generated_rows,
            "empty_annotation_count_preserved": empty_count,
            "annotation_formats": dict(sorted(formats.items())),
            "class_instance_counts": {
                dataset.class_names[class_id]: count
                for class_id, count in sorted(generated_classes.items())
            },
            "invalid_converted_box_count": 0,
            "image_label_correspondence_valid": True,
            "copied_image_sha256_mismatches": image_copy_mismatches,
            "class_counts_match": True,
        }

    _write_yaml(dataset, output_dir)
    converted_dataset = load_dataset(output_dir)
    if converted_dataset.class_names != dataset.class_names:
        raise ValueError("Converted data.yaml class names do not match the source.")
    for split_name, split_report in split_reports.items():
        converted_split = converted_dataset.splits.get(split_name)
        if converted_split is None or len(converted_split.images) != split_report["converted_image_count"]:
            raise ValueError(
                f"Converted data.yaml does not resolve all {split_name} images correctly."
            )
    previews = _create_visual_samples(output_dir, dataset, sample_dir, sample_count, seed)
    report = {
        "source_dataset_yaml": str(dataset.yaml_path),
        "converted_dataset_yaml": str(output_dir / "data.yaml"),
        "source_dataset_modified": False,
        "classes": [
            {"class_id": class_id, "class_name": name}
            for class_id, name in enumerate(dataset.class_names)
        ],
        "splits": split_reports,
        "totals": {
            "source_images": sum(item["source_image_count"] for item in split_reports.values()),
            "converted_images": sum(item["converted_image_count"] for item in split_reports.values()),
            "source_annotations": sum(item["source_annotation_count"] for item in split_reports.values()),
            "source_segmentation_polygons": sum(
                item["source_segmentation_polygon_count"] for item in split_reports.values()
            ),
            "converted_boxes": sum(item["converted_box_count"] for item in split_reports.values()),
            "empty_annotations_preserved": sum(
                item["empty_annotation_count_preserved"] for item in split_reports.values()
            ),
        },
        "visual_samples": {
            "seed": seed,
            "requested": sample_count,
            "written": len(previews),
            "index_csv": str(sample_dir / "index.csv"),
        },
        "conversion": (
            "Each polygon was converted to its normalized axis-aligned enclosing "
            "YOLO box: class_id x_center y_center width height. Empty label files "
            "were preserved as empty files. Source images were copied, not linked."
        ),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output_dir / "conversion_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_CONVERTED_DIR)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--sample-dir", type=Path, default=DEFAULT_SAMPLE_DIR)
    parser.add_argument("--sample-count", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = convert_dataset(
        args.dataset,
        args.output_dir,
        args.report,
        args.sample_dir,
        args.sample_count,
        args.seed,
    )
    print(f"Converted dataset: {result['converted_dataset_yaml']}")
    print(
        f"Images: {result['totals']['converted_images']}; "
        f"polygons/boxes: {result['totals']['source_segmentation_polygons']}/"
        f"{result['totals']['converted_boxes']}; "
        f"empty labels preserved: {result['totals']['empty_annotations_preserved']}"
    )
    print(f"Conversion report: {args.report}")


if __name__ == "__main__":
    main()
