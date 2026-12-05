"""Summarize normalized axis-aligned boxes, including boxes derived from polygons."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from analysis_utils import (
    add_common_arguments,
    label_path_for_image,
    load_dataset,
    read_annotation_file,
)


SMALL_AREA_THRESHOLD = 0.01
LARGE_AREA_THRESHOLD = 0.10


def categorize_object_size(area: float) -> str:
    """Use explicitly heuristic normalized box-area categories, not a standard."""
    if area < SMALL_AREA_THRESHOLD:
        return "small"
    if area < LARGE_AREA_THRESHOLD:
        return "medium"
    return "large"


def build_bbox_statistics(dataset_path: Path | str) -> pd.DataFrame:
    dataset = load_dataset(dataset_path)
    rows: list[dict[str, object]] = []
    for split_name, split in dataset.splits.items():
        for image_path in split.images:
            label_path = label_path_for_image(image_path, split)
            if not label_path.is_file():
                continue
            annotations, _, _ = read_annotation_file(label_path)
            object_index = 0
            for _, annotation in annotations:
                if not 0 <= annotation.class_id < len(dataset.class_names):
                    continue
                x, y, width, height = annotation.bbox
                if width <= 0 or height <= 0:
                    continue
                area = width * height
                rows.append(
                    {
                        "split": split_name,
                        "image": str(image_path.relative_to(dataset.root)),
                        "object_index": object_index,
                        "class_id": annotation.class_id,
                        "class_name": dataset.class_names[annotation.class_id],
                        "annotation_format": annotation.format,
                        "bbox_x": x,
                        "bbox_y": y,
                        "bbox_width": width,
                        "bbox_height": height,
                        "bbox_area": area,
                        "aspect_ratio": width / height,
                        "size_category": categorize_object_size(area),
                    }
                )
                object_index += 1
    columns = [
        "split", "image", "object_index", "class_id", "class_name",
        "annotation_format", "bbox_x", "bbox_y", "bbox_width",
        "bbox_height", "bbox_area", "aspect_ratio", "size_category",
    ]
    return pd.DataFrame(rows, columns=columns)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame = build_bbox_statistics(args.dataset)
    csv_path = args.output_dir / "bbox_statistics.csv"
    frame.to_csv(csv_path, index=False)

    sns.set_theme(style="whitegrid")
    figure, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    for column, title, axis in (
        ("bbox_width", "Normalized box width", axes[0, 0]),
        ("bbox_height", "Normalized box height", axes[0, 1]),
        ("bbox_area", "Normalized box area", axes[1, 0]),
        ("aspect_ratio", "Box aspect ratio (width / height)", axes[1, 1]),
    ):
        values = pd.to_numeric(frame[column], errors="coerce")
        values = values[values.map(lambda value: pd.notna(value) and value > 0)]
        if not values.empty:
            sns.histplot(values, bins=40, ax=axis)
        axis.set_title(title)
        axis.set_xlabel(column.replace("_", " "))
    figure.savefig(args.output_dir / "bbox_distributions.png", dpi=160)
    plt.close(figure)

    size_counts = (
        frame.groupby(["split", "size_category"]).size().rename("object_count").reset_index()
    )
    categories = ["small", "medium", "large"]
    if not size_counts.empty:
        size_counts["size_category"] = pd.Categorical(
            size_counts["size_category"], categories=categories, ordered=True
        )
        figure, axis = plt.subplots(figsize=(8, 5), constrained_layout=True)
        sns.barplot(
            data=size_counts,
            x="size_category",
            y="object_count",
            hue="split",
            order=categories,
            ax=axis,
        )
        axis.set_title("Object counts by heuristic normalized box area")
        axis.set_xlabel(
            "Small < 1%; medium 1%-<10%; large >= 10% of image area"
        )
        axis.set_ylabel("Object instances")
        figure.savefig(args.output_dir / "object_size_categories.png", dpi=160)
        plt.close(figure)

    print(f"Bounding-box statistics saved to {csv_path}")
    print(
        f"Size thresholds are exploratory: small area < {SMALL_AREA_THRESHOLD:.0%}; "
        f"medium area < {LARGE_AREA_THRESHOLD:.0%}; otherwise large."
    )


if __name__ == "__main__":
    main()
