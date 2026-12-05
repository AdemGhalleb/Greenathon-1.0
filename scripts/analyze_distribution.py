"""Analyze image-level class presence and annotated object counts."""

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


def build_distribution(dataset_path: Path | str) -> pd.DataFrame:
    dataset = load_dataset(dataset_path)
    rows: list[dict[str, object]] = []

    for split_name, split in dataset.splits.items():
        image_counts = [0] * len(dataset.class_names)
        object_counts = [0] * len(dataset.class_names)
        for image_path in split.images:
            label_path = label_path_for_image(image_path, split)
            if not label_path.is_file():
                continue
            annotations, _, _ = read_annotation_file(label_path)
            classes_in_image: set[int] = set()
            for _, annotation in annotations:
                if 0 <= annotation.class_id < len(dataset.class_names):
                    object_counts[annotation.class_id] += 1
                    classes_in_image.add(annotation.class_id)
            for class_id in classes_in_image:
                image_counts[class_id] += 1

        total_objects = sum(object_counts)
        for class_id, class_name in enumerate(dataset.class_names):
            image_count = image_counts[class_id]
            object_count = object_counts[class_id]
            rows.append(
                {
                    "split": split_name,
                    "class_id": class_id,
                    "class_name": class_name,
                    "image_count": image_count,
                    "image_percentage": (
                        100 * image_count / len(split.images) if split.images else 0.0
                    ),
                    "object_count": object_count,
                    "object_percentage": (
                        100 * object_count / total_objects if total_objects else 0.0
                    ),
                    "split_image_count": len(split.images),
                    "split_object_count": total_objects,
                }
            )

    frame = pd.DataFrame(rows)
    if not frame.empty:
        overall = (
            frame.groupby(["class_id", "class_name"], as_index=False)
            .agg(
                image_count=("image_count", "sum"),
                object_count=("object_count", "sum"),
                split_image_count=("split_image_count", "sum"),
                split_object_count=("split_object_count", "sum"),
            )
        )
        all_images = sum(len(split.images) for split in dataset.splits.values())
        total_objects = int(overall["object_count"].sum())
        overall["split"] = "all"
        overall["image_percentage"] = (
            overall["image_count"] * 100 / all_images if all_images else 0.0
        )
        overall["object_percentage"] = (
            overall["object_count"] * 100 / total_objects if total_objects else 0.0
        )
        frame = pd.concat([frame, overall[frame.columns]], ignore_index=True)
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame = build_distribution(args.dataset)
    csv_path = args.output_dir / "class_distribution.csv"
    frame.to_csv(csv_path, index=False)

    plot_data = frame[frame["split"] != "all"]
    sns.set_theme(style="whitegrid")
    figure, axes = plt.subplots(1, 2, figsize=(18, 7), constrained_layout=True)
    sns.barplot(
        data=plot_data,
        x="class_name",
        y="image_count",
        hue="split",
        ax=axes[0],
    )
    axes[0].set_title("Images containing each class")
    axes[0].set_xlabel("Class")
    axes[0].set_ylabel("Images (each image counted once per class)")
    axes[0].tick_params(axis="x", rotation=55)
    sns.barplot(
        data=plot_data,
        x="class_name",
        y="object_count",
        hue="split",
        ax=axes[1],
    )
    axes[1].set_title("Annotated object instances by class")
    axes[1].set_xlabel("Class")
    axes[1].set_ylabel("Object instances (annotation rows)")
    axes[1].tick_params(axis="x", rotation=55)
    figure.savefig(args.output_dir / "class_distribution.png", dpi=160)
    plt.close(figure)

    overall = frame[frame["split"] == "all"].sort_values("object_count")
    positive_images = overall.loc[overall["image_count"] > 0, "image_count"]
    positive_objects = overall.loc[overall["object_count"] > 0, "object_count"]
    image_imbalance = (
        float(positive_images.max() / positive_images.min())
        if not positive_images.empty
        else float("nan")
    )
    object_imbalance = (
        float(positive_objects.max() / positive_objects.min())
        if not positive_objects.empty
        else float("nan")
    )
    print(f"Class distribution saved to {csv_path}")
    print(f"Overall annotated objects: {int(overall['object_count'].sum())}")
    print(f"Image-presence ratio per class, max/min nonzero: {image_imbalance:.2f}")
    print(f"Object-instance ratio per class, max/min nonzero: {object_imbalance:.2f}")


if __name__ == "__main__":
    main()
