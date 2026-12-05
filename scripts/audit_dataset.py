"""Audit dataset files and YOLO annotations without modifying source data."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

from analysis_utils import (
    add_common_arguments,
    label_path_for_image,
    load_dataset,
    read_annotation_file,
)


def audit_dataset(dataset_path: Path | str) -> dict[str, Any]:
    dataset = load_dataset(dataset_path)
    split_reports: dict[str, Any] = {}

    for split_name, split in dataset.splits.items():
        image_formats: Counter[str] = Counter()
        dimensions: Counter[str] = Counter()
        annotation_formats: Counter[str] = Counter()
        missing_annotations: list[str] = []
        empty_annotations: list[str] = []
        invalid_lines: list[dict[str, Any]] = []
        invalid_class_ids: list[dict[str, Any]] = []
        out_of_range: list[dict[str, Any]] = []
        invalid_bbox_dimensions: list[dict[str, Any]] = []
        unreadable_images: list[dict[str, str]] = []

        annotation_files = (
            tuple(sorted(split.label_dir.rglob("*.txt")))
            if split.label_dir.is_dir()
            else ()
        )
        matched_label_paths: set[Path] = set()

        for image_path in split.images:
            try:
                with Image.open(image_path) as image:
                    image.load()
                    image_formats[(image.format or image_path.suffix.lstrip(".")).upper()] += 1
                    dimensions[f"{image.width}x{image.height}"] += 1
            except (OSError, ValueError, UnidentifiedImageError) as exc:
                unreadable_images.append({"image": str(image_path), "reason": str(exc)})

            label_path = label_path_for_image(image_path, split)
            if not label_path.is_file():
                missing_annotations.append(str(image_path))
                continue
            matched_label_paths.add(label_path.resolve())
            annotations, row_errors, is_empty = read_annotation_file(label_path)
            if is_empty:
                empty_annotations.append(str(label_path))
            for row_error in row_errors:
                invalid_lines.append(
                    {"file": str(label_path), **row_error}
                )
            for line_number, annotation in annotations:
                annotation_formats[annotation.format] += 1
                if annotation.class_id < 0 or annotation.class_id >= len(dataset.class_names):
                    invalid_class_ids.append(
                        {
                            "file": str(label_path),
                            "line": line_number,
                            "class_id": annotation.class_id,
                        }
                    )

                coordinates = (
                    annotation.polygon
                    if annotation.polygon is not None
                    else ((annotation.bbox[0], annotation.bbox[1]),
                          (annotation.bbox[0] + annotation.bbox[2],
                           annotation.bbox[1] + annotation.bbox[3]))
                )
                flat_coordinates = [value for point in coordinates for value in point]
                if any(value < 0 or value > 1 for value in flat_coordinates):
                    out_of_range.append(
                        {
                            "file": str(label_path),
                            "line": line_number,
                            "format": annotation.format,
                            "bbox_xywh": list(annotation.bbox),
                            "coordinates": flat_coordinates,
                        }
                    )
                if annotation.bbox[2] <= 0 or annotation.bbox[3] <= 0:
                    invalid_bbox_dimensions.append(
                        {
                            "file": str(label_path),
                            "line": line_number,
                            "bbox_xywh": list(annotation.bbox),
                        }
                    )

        orphan_annotations = [
            str(path)
            for path in annotation_files
            if path.resolve() not in matched_label_paths
        ]
        split_reports[split_name] = {
            "image_directory": str(split.image_dir),
            "label_directory": str(split.label_dir),
            "directory_exists": split.image_dir.is_dir(),
            "image_count": len(split.images),
            "annotation_file_count": len(annotation_files),
            "missing_annotation_count": len(missing_annotations),
            "missing_annotations": missing_annotations,
            "empty_annotation_count": len(empty_annotations),
            "empty_annotations": empty_annotations,
            "invalid_annotation_line_count": len(invalid_lines),
            "invalid_annotation_lines": invalid_lines,
            "invalid_class_id_count": len(invalid_class_ids),
            "invalid_class_ids": invalid_class_ids,
            "out_of_range_coordinate_count": len(out_of_range),
            "out_of_range_coordinates": out_of_range,
            "zero_or_negative_bbox_dimension_count": len(invalid_bbox_dimensions),
            "zero_or_negative_bbox_dimensions": invalid_bbox_dimensions,
            "unreadable_image_count": len(unreadable_images),
            "unreadable_images": unreadable_images,
            "orphan_annotation_file_count": len(orphan_annotations),
            "orphan_annotation_files": orphan_annotations,
            "image_formats": dict(sorted(image_formats.items())),
            "image_dimensions": dict(sorted(dimensions.items())),
            "annotation_formats": dict(sorted(annotation_formats.items())),
        }

    return {
        "dataset_yaml": str(dataset.yaml_path),
        "dataset_root": str(dataset.root),
        "classes": [
            {"class_id": class_id, "class_name": name}
            for class_id, name in enumerate(dataset.class_names)
        ],
        "splits": split_reports,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    args = parser.parse_args()
    report = audit_dataset(args.dataset)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / "dataset_audit.json"
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Dataset audit written to {output_path}")
    for split_name, summary in report["splits"].items():
        print(
            f"{split_name}: {summary['image_count']} images, "
            f"{summary['annotation_file_count']} labels, "
            f"{summary['missing_annotation_count']} missing labels, "
            f"{summary['unreadable_image_count']} unreadable images"
        )


if __name__ == "__main__":
    main()
