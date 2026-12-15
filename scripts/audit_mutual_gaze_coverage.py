#!/usr/bin/env python3
"""Offline audit of Mutual Gaze sample rows vs unique images vs SQLite status.

Run from repository root:
    python scripts/audit_mutual_gaze_coverage.py

No downloads or SQLite modifications. Reports all 26,410 annotation rows,
distinct ImageIDs, successful/failed/unseen IDs, and origin of local photos.
"""
from __future__ import annotations

import argparse
import csv
import json
import sqlite3
from collections import Counter
from pathlib import Path


def source_type(source_ref: str) -> str:
    if source_ref.startswith("local-openimages://"):
        return "reused_local_openimages"
    if "open-images-dataset.s3.amazonaws.com/" in source_ref:
        return "downloaded_cvdf"
    if "staticflickr.com/" in source_ref or "flickr.com/" in source_ref:
        return "downloaded_flickr"
    if source_ref.startswith("manual://"):
        return "manual"
    return "other_or_legacy"


def audit(download_dir: Path, csv_path: Path) -> dict:
    state_path = download_dir / "download_state.sqlite3"
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Missing Mutual Gaze CSV: {csv_path}. Download/cache it first."
        )
    if not state_path.is_file():
        raise FileNotFoundError(f"Missing SQLite state: {state_path}")

    counts = Counter()
    with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not any(
            name.lower() == "imageid" for name in reader.fieldnames
        ):
            raise ValueError(f"{csv_path}: missing ImageID column")
        for record in reader:
            image_id = next(
                (str(value).strip() for key, value in record.items()
                 if key.lower() == "imageid" and value is not None),
                "",
            )
            if image_id:
                counts[image_id] += 1
    unique_ids = set(counts)
    if not unique_ids:
        raise ValueError(f"{csv_path}: no valid ImageID values")

    successes, failures, origins = set(), set(), Counter()
    errors = Counter()
    missing_files = []
    with sqlite3.connect(f"file:{state_path.resolve()}?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute(
            "SELECT image_id, status, local_path, source_ref, last_error "
            "FROM downloads WHERE dataset='mutual_gaze'"
        )
        for row in rows:
            image_id = str(row["image_id"])
            if row["status"] == "done":
                successes.add(image_id)
                origins[source_type(str(row["source_ref"] or ""))] += 1
                path = Path(str(row["local_path"] or ""))
                if not path.is_file():
                    missing_files.append({"image_id": image_id, "path": str(path)})
            elif row["status"] == "failed":
                failures.add(image_id)
                error = str(row["last_error"] or "")
                if "all image locations 404/410" in error:
                    errors["all_cvdf_urls_404_or_410"] += 1
                elif "HTTP 429" in error:
                    errors["rate_limited_429"] += 1
                elif "HTTP 404" in error or "HTTP 410" in error:
                    errors["other_404_or_410"] += 1
                else:
                    errors["other"] += 1
        high_water = db.execute(
            "SELECT value FROM metadata WHERE key='mutual_gaze.next_offset'"
        ).fetchone()

    done_csv = successes & unique_ids
    failed_csv = failures & unique_ids
    unseen_csv = unique_ids - successes - failures
    unique_missing = unique_ids - done_csv
    result = {
        "csv_path": str(csv_path),
        "database": str(state_path),
        "annotation_rows": sum(counts.values()),
        "unique_image_ids_in_csv": len(unique_ids),
        "duplicate_annotation_rows": sum(counts.values()) - len(unique_ids),
        "image_ids_with_multiple_annotations": sum(v > 1 for v in counts.values()),
        "unique_images_in_csv_available": len(done_csv),
        "annotation_rows_covered_by_available_images": sum(
            counts[image_id] for image_id in done_csv
        ),
        "unique_images_in_csv_failed": len(failed_csv),
        "unique_images_in_csv_unseen": len(unseen_csv),
        "unique_images_in_csv_missing_total": len(unique_missing),
        "registered_done_outside_csv": len(successes - unique_ids),
        "registered_failed_outside_csv": len(failures - unique_ids),
        "total_downloaded_mutual_gaze_images": len(successes),
        "total_failed_mutual_gaze_ids": len(failures),
        "saved_csv_offset": int(high_water[0]) if high_water else 0,
        "success_origins_all_downloaded": dict(sorted(origins.items())),
        "historical_failure_reasons": dict(sorted(errors.items())),
        "missing_files_in_done_rows": len(missing_files),
        "missing_file_examples": missing_files[:10],
    }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--download-dir", type=Path, default=Path("downloaded_images_v2")
    )
    parser.add_argument(
        "--csv", type=Path, default=None,
        help="default: <download-dir>/_cache/mutual_gaze_train.csv",
    )
    parser.add_argument("--json", action="store_true", help="print JSON summary")
    args = parser.parse_args()
    root = args.download_dir.expanduser()
    source_csv = (
        args.csv.expanduser()
        if args.csv else root / "_cache" / "mutual_gaze_train.csv"
    )
    result = audit(root, source_csv)
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    labels = [
        ("Аннотированных строк CSV", "annotation_rows"),
        ("Уникальных ImageID", "unique_image_ids_in_csv"),
        ("Повторных строк (с другими парами лиц)", "duplicate_annotation_rows"),
        ("ImageID с несколькими аннотациями", "image_ids_with_multiple_annotations"),
        ("Успешных уникальных ImageID из CSV", "unique_images_in_csv_available"),
        ("Аннотированных строк с доступным фото", "annotation_rows_covered_by_available_images"),
        ("Уникальных ImageID из CSV со статусом failed", "unique_images_in_csv_failed"),
        ("Уникальных ImageID из CSV без записи в SQLite", "unique_images_in_csv_unseen"),
        ("Всего отсутствующих уникальных ImageID", "unique_images_in_csv_missing_total"),
        ("Успешных Mutual Gaze вне текущего CSV", "registered_done_outside_csv"),
        ("Всего успешно зарегистрированных Mutual Gaze", "total_downloaded_mutual_gaze_images"),
        ("Сохранённая позиция CSV", "saved_csv_offset"),
        ("Отсутствующих файлов у записей done", "missing_files_in_done_rows"),
    ]
    print("Mutual Gaze — офлайн-аудит CSV и SQLite (без скачивания)")
    for title, field in labels:
        print(f"{title}: {result[field]}")
    print("Источники успешно загруженных изображений:")
    for key, count in result["success_origins_all_downloaded"].items():
        print(f"  {key}: {count}")
    print("Исторические ошибки SQLite:")
    for key, count in result["historical_failure_reasons"].items():
        print(f"  {key}: {count}")
    if result["missing_file_examples"]:
        print("Примеры отсутствующих файлов:")
        for value in result["missing_file_examples"]:
            print(f"  {value['image_id']}: {value['path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
