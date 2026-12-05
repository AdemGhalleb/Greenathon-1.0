"""Find exact duplicates and optional perceptual near-duplicates across splits."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from analysis_utils import add_common_arguments, load_dataset


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _perceptual_hash(path: Path) -> int | None:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None
    resized = cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    coefficients = cv2.dct(resized)[:8, :8].flatten()
    median = float(np.median(coefficients[1:]))
    bits = coefficients > median
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def _relative_record(path: Path, split_name: str, root: Path) -> dict[str, str]:
    return {"split": split_name, "image": str(path.relative_to(root))}


def find_duplicates(
    dataset_path: Path | str,
    include_perceptual: bool = False,
    perceptual_threshold: int = 6,
) -> dict[str, Any]:
    dataset = load_dataset(dataset_path)
    files = [
        (split_name, image_path)
        for split_name, split in dataset.splits.items()
        for image_path in split.images
    ]

    by_digest: dict[str, list[dict[str, str]]] = defaultdict(list)
    errors: list[dict[str, str]] = []
    file_records: list[tuple[str, Path, str]] = []
    for split_name, image_path in files:
        try:
            digest = _sha256(image_path)
            record = _relative_record(image_path, split_name, dataset.root)
            by_digest[digest].append(record)
            file_records.append((split_name, image_path, digest))
        except OSError as exc:
            errors.append(
                {"image": str(image_path.relative_to(dataset.root)), "reason": str(exc)}
            )

    exact_groups = []
    for digest, records in sorted(by_digest.items()):
        if len(records) > 1:
            splits = sorted({record["split"] for record in records})
            exact_groups.append(
                {
                    "sha256": digest,
                    "files": records,
                    "cross_split": len(splits) > 1,
                    "splits": splits,
                }
            )

    near_groups: list[dict[str, Any]] = []
    perceptual_errors: list[dict[str, str]] = []
    if include_perceptual:
        hashes: list[int] = []
        hash_records: list[tuple[str, Path, str]] = []
        for split_name, image_path, digest in file_records:
            perceptual = _perceptual_hash(image_path)
            if perceptual is None:
                perceptual_errors.append(
                    {
                        "image": str(image_path.relative_to(dataset.root)),
                        "reason": "OpenCV could not decode the image for perceptual hashing.",
                    }
                )
                continue
            hashes.append(perceptual)
            hash_records.append((split_name, image_path, digest))

        values = np.asarray(hashes, dtype=np.uint64)
        lookup = np.asarray([value.bit_count() for value in range(256)], dtype=np.uint8)
        pairs: list[tuple[int, int, int]] = []
        block_size = 128
        for start in range(0, len(values), block_size):
            stop = min(start + block_size, len(values))
            xor = np.bitwise_xor(values[start:stop, None], values[None, :])
            byte_values = xor.view(np.uint8).reshape(stop - start, len(values), 8)
            distances = lookup[byte_values].sum(axis=2)
            for local_index in range(stop - start):
                left_index = start + local_index
                candidates = np.flatnonzero(
                    (distances[local_index] <= perceptual_threshold)
                    & (np.arange(len(values)) > left_index)
                )
                for right_index in candidates:
                    right = int(right_index)
                    if hash_records[left_index][2] != hash_records[right][2]:
                        pairs.append((left_index, right, int(distances[local_index, right])))

        for left_index, right_index, distance in pairs:
            left = hash_records[left_index]
            right = hash_records[right_index]
            near_groups.append(
                {
                    "hamming_distance": distance,
                    "cross_split": left[0] != right[0],
                    "files": [
                        _relative_record(left[1], left[0], dataset.root),
                        _relative_record(right[1], right[0], dataset.root),
                    ],
                }
            )

    exact_cross_split = sum(group["cross_split"] for group in exact_groups)
    near_cross_split = sum(group["cross_split"] for group in near_groups)
    return {
        "dataset_yaml": str(dataset.yaml_path),
        "image_count": len(files),
        "sha256_files_checked": len(file_records),
        "exact_duplicate_groups": exact_groups,
        "exact_duplicate_group_count": len(exact_groups),
        "exact_cross_split_group_count": exact_cross_split,
        "exact_duplicate_image_count": sum(
            len(group["files"]) for group in exact_groups
        ),
        "sha256_read_errors": errors,
        "perceptual_analysis_enabled": include_perceptual,
        "perceptual_hash": {
            "method": "64-bit DCT perceptual hash (8x8 low-frequency coefficients)",
            "maximum_hamming_distance": perceptual_threshold,
            "candidate_pairs": near_groups,
            "candidate_pair_count": len(near_groups),
            "cross_split_candidate_pair_count": near_cross_split,
            "read_errors": perceptual_errors,
            "warning": (
                "Perceptual matches are candidates for visual review, not proof "
                "of duplicate content or leakage."
            ),
        } if include_perceptual else None,
        "leakage_warning": (
            "Exact duplicates spanning splits indicate potential leakage. "
            "Perceptual matches require manual inspection."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument(
        "--perceptual",
        action="store_true",
        help="Also search for near-duplicates with a DCT perceptual hash.",
    )
    parser.add_argument(
        "--perceptual-threshold",
        type=int,
        default=6,
        help="Maximum 64-bit hash Hamming distance to report (default: 6).",
    )
    args = parser.parse_args()
    if not 0 <= args.perceptual_threshold <= 64:
        parser.error("--perceptual-threshold must be between 0 and 64.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = find_duplicates(
        args.dataset,
        include_perceptual=args.perceptual,
        perceptual_threshold=args.perceptual_threshold,
    )
    output_path = args.output_dir / "duplicate_report.json"
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Duplicate report written to {output_path}")
    print(
        f"Exact duplicate groups: {report['exact_duplicate_group_count']}; "
        f"cross-split groups: {report['exact_cross_split_group_count']}"
    )
    if args.perceptual:
        perceptual = report["perceptual_hash"]
        print(
            f"Perceptual candidate pairs: {perceptual['candidate_pair_count']}; "
            f"cross-split: {perceptual['cross_split_candidate_pair_count']}"
        )


if __name__ == "__main__":
    main()
