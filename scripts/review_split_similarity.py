"""Cluster, score, and create contact sheets for cross-split pHash candidates."""

from __future__ import annotations

import argparse
import csv
import json
import math
import textwrap
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from analysis_utils import DEFAULT_DATASET_PATH, PROJECT_ROOT, load_dataset


DEFAULT_CANDIDATE_REPORT = PROJECT_ROOT / "reports" / "dataset_analysis" / "duplicate_report.json"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports" / "dataset_analysis" / "split_leakage"
THUMBNAIL_SIZE = (120, 68)
PAIRS_PER_SHEET = 40
SHEET_COLUMNS = 8
SHEET_ROWS = PAIRS_PER_SHEET // SHEET_COLUMNS
PAIR_CARD_SIZE = (252, 100)


class DisjointSet:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, value: str) -> str:
        if value not in self.parent:
            self.parent[value] = value
        if self.parent[value] != value:
            self.parent[value] = self.find(self.parent[value])
        return self.parent[value]

    def union(self, first: str, second: str) -> None:
        first_root = self.find(first)
        second_root = self.find(second)
        if first_root != second_root:
            self.parent[max(first_root, second_root)] = min(first_root, second_root)


def _image_similarity(
    first_path: Path,
    second_path: Path,
    thumbnail_cache: dict[Path, np.ndarray],
) -> tuple[float, float, float]:
    arrays: list[np.ndarray] = []
    for path in (first_path, second_path):
        if path not in thumbnail_cache:
            image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise ValueError(f"Could not decode candidate image: {path}")
            thumbnail_cache[path] = cv2.resize(
                image, (256, 144), interpolation=cv2.INTER_AREA
            )
        arrays.append(thumbnail_cache[path])

    first = arrays[0].astype(np.float32)
    second = arrays[1].astype(np.float32)
    mae = float(np.mean(np.abs(first - second)))
    mse = float(np.mean(np.square(first - second)))
    first_std = float(first.std())
    second_std = float(second.std())
    if first_std == 0.0 or second_std == 0.0:
        correlation = 1.0 if np.array_equal(first, second) else 0.0
    else:
        correlation = float(np.corrcoef(first.ravel(), second.ravel())[0, 1])
        if not math.isfinite(correlation):
            correlation = 0.0
    return mae, mse, correlation


def _similarity_category(distance: int, mae: float, correlation: float) -> str:
    if distance <= 6 and mae <= 3.0 and correlation >= 0.97:
        return "likely_near_identical_frame"
    if distance <= 6 and mae <= 7.0 and correlation >= 0.90:
        return "likely_same_scene_or_adjacent_frame"
    return "visually_similar_candidate_review"


def _cluster_candidates(candidates: list[dict[str, Any]]) -> dict[str, str]:
    sets = DisjointSet()
    for candidate in candidates:
        first, second = candidate["files"]
        sets.union(first["image"], second["image"])
    nodes_by_root: dict[str, list[str]] = defaultdict(list)
    for node in sets.parent:
        nodes_by_root[sets.find(node)].append(node)
    sorted_clusters = sorted(
        nodes_by_root.values(),
        key=lambda members: min(members).casefold(),
    )
    cluster_by_node: dict[str, str] = {}
    for cluster_number, members in enumerate(sorted_clusters, start=1):
        cluster_id = f"C{cluster_number:04d}"
        for node in members:
            cluster_by_node[node] = cluster_id
    return cluster_by_node


def _contact_sheet(
    records: list[dict[str, Any]],
    dataset_root: Path,
    output_path: Path,
    thumbnail_cache: dict[Path, np.ndarray],
    pairs_per_sheet: int = PAIRS_PER_SHEET,
) -> None:
    columns = SHEET_COLUMNS
    rows = math.ceil(pairs_per_sheet / columns)
    sheet = Image.new(
        "RGB",
        (columns * PAIR_CARD_SIZE[0], rows * PAIR_CARD_SIZE[1]),
        (245, 245, 245),
    )
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()

    for index, record in enumerate(records):
        row, column = divmod(index, columns)
        x = column * PAIR_CARD_SIZE[0]
        y = row * PAIR_CARD_SIZE[1]
        left_path = dataset_root / Path(record["image_a"])
        right_path = dataset_root / Path(record["image_b"])
        for offset, path in ((0, left_path), (THUMBNAIL_SIZE[0] + 8, right_path)):
            if path not in thumbnail_cache:
                image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                if image is None:
                    raise ValueError(f"Could not decode image for contact sheet: {path}")
                thumbnail_cache[path] = cv2.resize(
                    image, (256, 144), interpolation=cv2.INTER_AREA
                )
            thumb = Image.fromarray(thumbnail_cache[path]).resize(THUMBNAIL_SIZE)
            sheet.paste(thumb, (x + offset, y + 20))
        title = (
            f"{record['pair_id']} {record['cluster_id']} d={record['hash_distance']} "
            f"{record['split_a']}-{record['split_b']}"
        )
        draw.text((x + 2, y + 3), title[:42], fill=(0, 0, 0), font=font)
        for label_index, name in enumerate((Path(record["image_a"]).stem, Path(record["image_b"]).stem)):
            label = textwrap.shorten(name, width=25, placeholder="...")
            draw.text(
                (x + label_index * (THUMBNAIL_SIZE[0] + 8), y + 89),
                label,
                fill=(0, 0, 0),
                font=font,
            )

    sheet.save(output_path, quality=88, optimize=True)


def analyze_cross_split_candidates(
    dataset_path: Path | str = DEFAULT_DATASET_PATH,
    candidate_report: Path | str = DEFAULT_CANDIDATE_REPORT,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    pairs_per_sheet: int = PAIRS_PER_SHEET,
) -> dict[str, Any]:
    if pairs_per_sheet < 1 or pairs_per_sheet % SHEET_COLUMNS:
        raise ValueError(
            f"pairs_per_sheet must be a positive multiple of {SHEET_COLUMNS}."
        )
    dataset = load_dataset(dataset_path)
    candidate_report = Path(candidate_report)
    output_dir = Path(output_dir)
    if not candidate_report.is_file():
        raise FileNotFoundError(f"Candidate report not found: {candidate_report}")
    raw_report = json.loads(candidate_report.read_text(encoding="utf-8"))
    perceptual = raw_report.get("perceptual_hash")
    if not isinstance(perceptual, dict):
        raise ValueError("Candidate report has no perceptual_hash result; rerun check_duplicates.py --perceptual.")
    candidates = [
        pair for pair in perceptual.get("candidate_pairs", [])
        if pair.get("cross_split") is True
    ]
    expected_count = perceptual.get("cross_split_candidate_pair_count")
    if expected_count is not None and len(candidates) != expected_count:
        raise ValueError(
            f"Candidate report count mismatch: {len(candidates)} cross-split pairs "
            f"but metadata declares {expected_count}."
        )
    if not candidates:
        raise ValueError("No cross-split perceptual candidates were found to review.")

    cluster_by_node = _cluster_candidates(candidates)
    thumbnail_cache: dict[Path, np.ndarray] = {}
    output_dir.mkdir(parents=True, exist_ok=True)
    contact_dir = output_dir / "contact_sheets"
    contact_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for pair_number, pair in enumerate(
        sorted(
            candidates,
            key=lambda item: (
                item["hamming_distance"],
                min(record["image"] for record in item["files"]).casefold(),
                max(record["image"] for record in item["files"]).casefold(),
            ),
        ),
        start=1,
    ):
        first, second = pair["files"]
        first_path = dataset.root / Path(first["image"])
        second_path = dataset.root / Path(second["image"])
        if not first_path.is_file() or not second_path.is_file():
            raise FileNotFoundError(f"Candidate image is missing: {first_path} or {second_path}")
        mae, mse, correlation = _image_similarity(
            first_path, second_path, thumbnail_cache
        )
        distance = int(pair["hamming_distance"])
        records.append(
            {
                "pair_id": f"P{pair_number:05d}",
                "cluster_id": cluster_by_node[first["image"]],
                "image_a": first["image"],
                "split_a": first["split"],
                "image_b": second["image"],
                "split_b": second["split"],
                "hash_distance": distance,
                "mean_absolute_gray_difference_256x144": round(mae, 6),
                "mean_squared_gray_difference_256x144": round(mse, 6),
                "gray_pixel_correlation_256x144": round(correlation, 8),
                "automated_similarity_category": _similarity_category(
                    distance, mae, correlation
                ),
                "manual_review_status": "pending",
                "manual_review_notes": "",
                "contact_sheet": "",
            }
        )

    sheets: list[dict[str, Any]] = []
    for start in range(0, len(records), pairs_per_sheet):
        page_records = records[start : start + pairs_per_sheet]
        page_number = start // pairs_per_sheet + 1
        filename = f"contact_sheet_{page_number:04d}.jpg"
        sheet_path = contact_dir / filename
        _contact_sheet(
            page_records,
            dataset.root,
            sheet_path,
            thumbnail_cache,
            pairs_per_sheet,
        )
        relative_sheet = str(sheet_path.relative_to(output_dir))
        for record in page_records:
            record["contact_sheet"] = relative_sheet
        sheets.append(
            {
                "contact_sheet": relative_sheet,
                "first_pair_id": page_records[0]["pair_id"],
                "last_pair_id": page_records[-1]["pair_id"],
                "pair_count": len(page_records),
            }
        )

    csv_path = output_dir / "cross_split_similarity.csv"
    cluster_members: dict[str, set[str]] = defaultdict(set)
    cluster_splits: dict[str, set[str]] = defaultdict(set)
    cluster_edges: Counter[str] = Counter()
    for record in records:
        cluster_id = record["cluster_id"]
        cluster_members[cluster_id].update((record["image_a"], record["image_b"]))
        cluster_splits[cluster_id].update((record["split_a"], record["split_b"]))
        cluster_edges[cluster_id] += 1

    representative_records: list[dict[str, Any]] = []
    for cluster_id in sorted(cluster_members):
        cluster_candidates = [record for record in records if record["cluster_id"] == cluster_id]
        representative = min(
            cluster_candidates,
            key=lambda record: (
                record["hash_distance"],
                record["mean_absolute_gray_difference_256x144"],
                -record["gray_pixel_correlation_256x144"],
            ),
        )
        representative_records.append(representative)

    manual_decisions_path = output_dir / "manual_review_decisions.csv"
    manual_decisions: dict[str, dict[str, str]] = {}
    if manual_decisions_path.is_file():
        with manual_decisions_path.open("r", newline="", encoding="utf-8-sig") as file:
            for decision in csv.DictReader(file):
                cluster_id = decision.get("cluster_id", "")
                status = decision.get("manual_review_status", "").strip()
                if cluster_id not in cluster_members:
                    raise ValueError(f"Manual review references unknown cluster {cluster_id!r}.")
                if status not in {
                    "reviewed_near_identical_or_adjacent_frames",
                    "reviewed_similar_scene_not_same_frame",
                    "reviewed_not_visually_related",
                    "reviewed_inconclusive",
                }:
                    raise ValueError(
                        f"Unsupported manual review status {status!r} for {cluster_id}."
                    )
                manual_decisions[cluster_id] = decision

    representative_ids = {
        record["cluster_id"]: record["pair_id"] for record in representative_records
    }
    for record in records:
        decision = manual_decisions.get(record["cluster_id"])
        if decision:
            record["cluster_manual_review_status"] = decision["manual_review_status"]
            record["cluster_manual_review_notes"] = decision.get("review_notes", "")
            if record["pair_id"] == representative_ids[record["cluster_id"]]:
                record["manual_review_status"] = decision["manual_review_status"]
                record["manual_review_notes"] = decision.get("review_notes", "")
            else:
                record["manual_review_status"] = "cluster_representative_reviewed_pair_not_individually_reviewed"
                record["manual_review_notes"] = (
                    "Only the selected cluster representative was visually reviewed; "
                    "this edge was not individually reviewed."
                )
        else:
            record["cluster_manual_review_status"] = "pending"
            record["cluster_manual_review_notes"] = ""

    fieldnames = list(records[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    cluster_csv = output_dir / "similarity_clusters.csv"
    with cluster_csv.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "cluster_id",
                "candidate_pair_count",
                "image_count",
                "splits",
                "manual_review_status",
                "review_notes",
                "representative_pair_id",
                "image_paths",
            ],
        )
        writer.writeheader()
        for cluster_id in sorted(cluster_members):
            decision = manual_decisions.get(cluster_id, {})
            writer.writerow(
                {
                    "cluster_id": cluster_id,
                    "candidate_pair_count": cluster_edges[cluster_id],
                    "image_count": len(cluster_members[cluster_id]),
                    "splits": "|".join(sorted(cluster_splits[cluster_id])),
                    "manual_review_status": decision.get("manual_review_status", "pending"),
                    "review_notes": decision.get("review_notes", ""),
                    "representative_pair_id": representative_ids[cluster_id],
                    "image_paths": "|".join(sorted(cluster_members[cluster_id])),
                }
            )

    representative_dir = output_dir / "cluster_review_sheets"
    representative_dir.mkdir(parents=True, exist_ok=True)
    representatives_csv = output_dir / "cluster_representatives.csv"
    representative_fields = [
        "cluster_id",
        "representative_pair_id",
        "hash_distance",
        "automated_similarity_category",
        "image_a",
        "split_a",
        "image_b",
        "split_b",
        "manual_review_status",
        "manual_review_notes",
        "contact_sheet",
    ]
    representative_rows: list[dict[str, Any]] = []
    for representative in representative_records:
        sheet_number = representative_records.index(representative) // PAIRS_PER_SHEET + 1
        representative_rows.append(
            {
                "cluster_id": representative["cluster_id"],
                "representative_pair_id": representative["pair_id"],
                "hash_distance": representative["hash_distance"],
                "automated_similarity_category": representative["automated_similarity_category"],
                "image_a": representative["image_a"],
                "split_a": representative["split_a"],
                "image_b": representative["image_b"],
                "split_b": representative["split_b"],
                "manual_review_status": manual_decisions.get(
                    representative["cluster_id"], {}
                ).get("manual_review_status", "pending"),
                "manual_review_notes": manual_decisions.get(
                    representative["cluster_id"], {}
                ).get("review_notes", ""),
                "contact_sheet": str(
                    Path("cluster_review_sheets")
                    / f"cluster_review_sheet_{sheet_number:04d}.jpg"
                ),
            }
        )
    with representatives_csv.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=representative_fields)
        writer.writeheader()
        writer.writerows(representative_rows)
    representative_sheets: list[str] = []
    for start in range(0, len(representative_records), PAIRS_PER_SHEET):
        page = start // PAIRS_PER_SHEET + 1
        name = f"cluster_review_sheet_{page:04d}.jpg"
        _contact_sheet(
            representative_records[start : start + PAIRS_PER_SHEET],
            dataset.root,
            representative_dir / name,
            thumbnail_cache,
            PAIRS_PER_SHEET,
        )
        representative_sheets.append(str(Path("cluster_review_sheets") / name))

    category_counts = Counter(
        record["automated_similarity_category"] for record in records
    )
    distance_counts = Counter(record["hash_distance"] for record in records)
    clusters_by_threshold: dict[str, int] = {}
    for threshold in (0, 2, 4, 6):
        sets = DisjointSet()
        for pair in candidates:
            if int(pair["hamming_distance"]) <= threshold:
                first, second = pair["files"]
                sets.union(first["image"], second["image"])
        clusters_by_threshold[str(threshold)] = len({sets.find(node) for node in sets.parent})

    report = {
        "dataset_yaml": str(dataset.yaml_path),
        "source_candidate_report": str(candidate_report.resolve()),
        "cross_split_candidate_pair_count": len(records),
        "exact_sha256_duplicate_groups": raw_report.get("exact_cross_split_group_count", 0),
        "candidate_hash_distance_counts": {
            str(distance): count for distance, count in sorted(distance_counts.items())
        },
        "automated_similarity_category_counts": dict(sorted(category_counts.items())),
        "connected_component_counts_by_hash_distance_threshold": clusters_by_threshold,
        "cluster_count_at_candidate_threshold": len(cluster_members),
        "largest_cluster_image_count": max(map(len, cluster_members.values())),
        "manually_reviewed_cluster_count": len(manual_decisions),
        "cluster_method": (
            "Undirected connected components over all cross-split candidate edges "
            "at the report's pHash threshold. Components can chain through different "
            "pairs; cluster membership does not assert that every member pair is near-identical."
        ),
        "pixel_metric_method": (
            "Grayscale images resized to 256x144; mean absolute and squared pixel "
            "differences and Pearson correlation are heuristic screening metrics."
        ),
        "automated_similarity_categories": {
            "likely_near_identical_frame": "pHash distance <=6, mean absolute gray difference <=3, and correlation >=0.97.",
            "likely_same_scene_or_adjacent_frame": "pHash distance <=6, mean absolute gray difference <=7, and correlation >=0.90, after the stricter category.",
            "visually_similar_candidate_review": "Candidate not meeting either heuristic; manual inspection required.",
        },
        "manual_review_scope": (
            "All candidate edges are scored and included in pair contact sheets. "
            "One strongest edge per connected component is also rendered in the smaller "
            "cluster representative sheets. Only clusters with an entry in "
            "manual_review_decisions.csv are manually reviewed; non-representative "
            "edges in those clusters are marked not individually reviewed, and other "
            "candidate edges remain pending."
        ),
        "csv": str(csv_path),
        "cluster_csv": str(cluster_csv),
        "representatives_csv": str(representatives_csv),
        "manual_decisions_csv": str(manual_decisions_path),
        "contact_sheet_directory": str(contact_dir),
        "contact_sheets": sheets,
        "cluster_review_sheets": representative_sheets,
    }
    (output_dir / "cross_split_similarity_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--candidate-report", type=Path, default=DEFAULT_CANDIDATE_REPORT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--pairs-per-sheet", type=int, default=PAIRS_PER_SHEET)
    args = parser.parse_args()
    report = analyze_cross_split_candidates(
        args.dataset,
        args.candidate_report,
        args.output_dir,
        args.pairs_per_sheet,
    )
    print(
        f"Processed {report['cross_split_candidate_pair_count']} cross-split pairs "
        f"into {report['cluster_count_at_candidate_threshold']} candidate clusters."
    )
    print(
        f"Contact sheets: {len(report['contact_sheets'])}; "
        f"largest connected component: {report['largest_cluster_image_count']} images."
    )
    print(f"Pair CSV: {report['csv']}")


if __name__ == "__main__":
    main()
