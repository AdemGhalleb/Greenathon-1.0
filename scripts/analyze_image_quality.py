"""Compute heuristic image resolution, illumination, contrast, and blur metrics."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from analysis_utils import add_common_arguments, load_dataset


LOW_BRIGHTNESS_THRESHOLD = 60.0
LOW_CONTRAST_THRESHOLD = 30.0


def build_image_quality(dataset_path: Path | str) -> pd.DataFrame:
    dataset = load_dataset(dataset_path)
    rows: list[dict[str, object]] = []
    for split_name, split in dataset.splits.items():
        for image_path in split.images:
            row: dict[str, object] = {
                "split": split_name,
                "image": str(image_path.relative_to(dataset.root)),
                "width": None,
                "height": None,
                "resolution_pixels": None,
                "format": image_path.suffix.lower().lstrip("."),
                "brightness_mean_gray": None,
                "contrast_std_gray": None,
                "laplacian_variance": None,
                "low_illumination_heuristic": None,
                "low_contrast_heuristic": None,
                "read_error": None,
            }
            try:
                image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError("OpenCV could not decode the image.")
                height, width = image.shape[:2]
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                brightness = float(gray.mean())
                contrast = float(gray.std())
                blur_variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                row.update(
                    {
                        "width": width,
                        "height": height,
                        "resolution_pixels": width * height,
                        "format": image_path.suffix.lower().lstrip("."),
                        "brightness_mean_gray": brightness,
                        "contrast_std_gray": contrast,
                        "laplacian_variance": blur_variance,
                        "low_illumination_heuristic": brightness < LOW_BRIGHTNESS_THRESHOLD,
                        "low_contrast_heuristic": contrast < LOW_CONTRAST_THRESHOLD,
                    }
                )
            except (OSError, ValueError, cv2.error) as exc:
                row["read_error"] = str(exc)
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame = build_image_quality(args.dataset)
    csv_path = args.output_dir / "image_quality.csv"
    frame.to_csv(csv_path, index=False)

    sns.set_theme(style="whitegrid")
    valid = frame.dropna(subset=["width", "height"])
    if not valid.empty:
        dimensions = (
            valid.groupby(["width", "height"]).size().rename("image_count")
            .reset_index().sort_values("image_count", ascending=False)
        )
        dimensions["dimension"] = (
            dimensions["width"].astype(int).astype(str)
            + "x"
            + dimensions["height"].astype(int).astype(str)
        )
        figure, axis = plt.subplots(figsize=(11, 6), constrained_layout=True)
        sns.barplot(
            data=dimensions.head(20),
            x="dimension",
            y="image_count",
            color="#2878B5",
            ax=axis,
        )
        axis.set_title("Most common image dimensions (top 20)")
        axis.set_xlabel("Width x height (pixels)")
        axis.set_ylabel("Images")
        axis.tick_params(axis="x", rotation=55)
        figure.savefig(args.output_dir / "image_resolution_distribution.png", dpi=160)
        plt.close(figure)

    metrics = [
        ("brightness_mean_gray", "Mean grayscale intensity (0-255)"),
        ("contrast_std_gray", "Grayscale standard deviation"),
        ("laplacian_variance", "Laplacian variance (sharpness heuristic)"),
    ]
    figure, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
    for column, title, axis in zip(
        [metric[0] for metric in metrics],
        [metric[1] for metric in metrics],
        axes,
    ):
        values = pd.to_numeric(frame[column], errors="coerce").dropna()
        if not values.empty:
            sns.histplot(values, bins=40, ax=axis)
        axis.set_title(title)
        axis.set_xlabel(column.replace("_", " "))
    figure.savefig(args.output_dir / "image_quality_metrics.png", dpi=160)
    plt.close(figure)

    usable = frame.dropna(subset=["brightness_mean_gray"])
    print(f"Image quality metrics saved to {csv_path}")
    print(f"Usable images: {len(usable)} / {len(frame)}")
    if not usable.empty:
        print(
            "Heuristic flags (not quality labels): "
            f"low illumination < {LOW_BRIGHTNESS_THRESHOLD:.0f}: "
            f"{int(usable['low_illumination_heuristic'].sum())}; "
            f"low contrast < {LOW_CONTRAST_THRESHOLD:.0f}: "
            f"{int(usable['low_contrast_heuristic'].sum())}"
        )


if __name__ == "__main__":
    main()
