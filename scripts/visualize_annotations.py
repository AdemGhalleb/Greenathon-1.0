"""Export labeled visual samples without modifying the source images."""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from analysis_utils import (
    add_common_arguments,
    label_path_for_image,
    load_dataset,
    read_annotation_file,
)
from analyze_bboxes import SMALL_AREA_THRESHOLD


def _draw_annotations(
    image_path: Path,
    annotations: list[tuple[int, Any]],
    class_names: tuple[str, ...],
    caption: str,
) -> Any | None:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        return None
    image_height, image_width = image.shape[:2]
    for _, annotation in annotations:
        class_id = annotation.class_id
        if not 0 <= class_id < len(class_names):
            continue
        color = (
            int((37 * class_id + 70) % 220 + 35),
            int((97 * class_id + 80) % 220 + 35),
            int((157 * class_id + 90) % 220 + 35),
        )
        x, y, width, height = annotation.bbox
        x1 = max(0, min(image_width - 1, round(x * image_width)))
        y1 = max(0, min(image_height - 1, round(y * image_height)))
        x2 = max(0, min(image_width - 1, round((x + width) * image_width)))
        y2 = max(0, min(image_height - 1, round((y + height) * image_height)))
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        if annotation.polygon is not None:
            points = [
                (
                    max(0, min(image_width - 1, round(point_x * image_width))),
                    max(0, min(image_height - 1, round(point_y * image_height))),
                )
                for point_x, point_y in annotation.polygon
            ]
            if len(points) >= 3:
                cv2.polylines(
                    image,
                    [np.asarray(points, dtype="int32")],
                    isClosed=True,
                    color=color,
                    thickness=1,
                )
        label = f"{class_names[class_id]} ({class_id})"
        (text_width, text_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1
        )
        text_y = max(text_height + 4, y1)
        cv2.rectangle(
            image,
            (x1, text_y - text_height - 4),
            (min(image_width - 1, x1 + text_width + 4), text_y + baseline),
            color,
            -1,
        )
        cv2.putText(
            image,
            label,
            (x1 + 2, text_y - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    if caption:
        cv2.putText(
            image,
            caption[:100],
            (8, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            image,
            caption[:100],
            (8, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return image


def create_visualizations(
    dataset_path: Path | str,
    output_dir: Path | str,
    seed: int = 42,
    samples_per_group: int = 3,
) -> pd.DataFrame:
    if samples_per_group < 1:
        raise ValueError("samples_per_group must be at least 1.")
    dataset = load_dataset(dataset_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    entries: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []

    for split_name, split in dataset.splits.items():
        for image_path in split.images:
            label_path = label_path_for_image(image_path, split)
            annotations, _, is_empty = (
                read_annotation_file(label_path)
                if label_path.is_file()
                else ([], [], False)
            )
            valid_annotations = [
                (line_number, annotation)
                for line_number, annotation in annotations
                if 0 <= annotation.class_id < len(dataset.class_names)
            ]
            row = {
                "split": split_name,
                "image_path": image_path,
                "label_path": label_path,
                "annotations": valid_annotations,
                "is_empty": is_empty,
            }
            records.append(row)

    def select(group: str, candidates: list[dict[str, Any]], limit: int, class_name: str = "") -> None:
        for index, record in enumerate(candidates[:limit], start=1):
            entries.append(
                {
                    "group": group,
                    "sample_index": index,
                    "split": record["split"],
                    "image": str(record["image_path"].relative_to(dataset.root)),
                    "class_name": class_name,
                    "object_count": len(record["annotations"]),
                    "status": "pending",
                    "output_image": "",
                }
            )

    annotated = [record for record in records if record["annotations"]]
    rng.shuffle(annotated)
    select("random", annotated, samples_per_group)

    for class_id, class_name in enumerate(dataset.class_names):
        candidates = [
            record
            for record in records
            if any(annotation.class_id == class_id for _, annotation in record["annotations"])
        ]
        rng.shuffle(candidates)
        select(f"class_{class_id:02d}", candidates, samples_per_group, class_name)

    multi_object = [record for record in records if len(record["annotations"]) > 1]
    rng.shuffle(multi_object)
    select("multiple_objects", multi_object, samples_per_group)

    empty = [record for record in records if record["is_empty"]]
    rng.shuffle(empty)
    select("empty_annotations", empty, samples_per_group)

    small_objects = [
        record
        for record in records
        if any(
            annotation.bbox[2] * annotation.bbox[3] < SMALL_AREA_THRESHOLD
            for _, annotation in record["annotations"]
        )
    ]
    rng.shuffle(small_objects)
    select("small_objects", small_objects, samples_per_group)

    for entry in entries:
        matching = next(
            record for record in records
            if str(record["image_path"].relative_to(dataset.root)) == entry["image"]
            and record["split"] == entry["split"]
        )
        filename = f"{entry['group']}_{entry['sample_index']:02d}.jpg"
        output_path = output_dir / filename
        caption = (
            "EMPTY ANNOTATION"
            if entry["group"] == "empty_annotations"
            else f"{entry['split']} | {entry['group']} | {entry['object_count']} objects"
        )
        image = _draw_annotations(
            matching["image_path"],
            matching["annotations"],
            dataset.class_names,
            caption,
        )
        if image is None:
            entry["status"] = "unreadable"
            continue
        if not cv2.imwrite(str(output_path), image):
            entry["status"] = "write_failed"
            continue
        entry["status"] = "written"
        entry["output_image"] = str(output_path)

    index = pd.DataFrame(entries)
    index_path = output_dir / "annotation_visualization_index.csv"
    index.to_csv(index_path, index=False)
    return index


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument("--seed", type=int, default=42, help="Random sampling seed.")
    parser.add_argument(
        "--samples-per-group",
        type=int,
        default=3,
        help="Number of images exported for each sample group (default: 3).",
    )
    args = parser.parse_args()
    sample_dir = args.output_dir / "annotated_samples"
    index = create_visualizations(
        args.dataset,
        sample_dir,
        seed=args.seed,
        samples_per_group=args.samples_per_group,
    )
    written = int((index["status"] == "written").sum()) if not index.empty else 0
    print(f"Annotated samples saved to {sample_dir} ({written} images)")


if __name__ == "__main__":
    main()
