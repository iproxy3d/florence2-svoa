#!/usr/bin/env python3
"""Read-only forensic check of unmatched teacher labels and inconsistent labels.

Run after: python scripts/build_unique_svoa_manifest.py
    python scripts/audit_unmatched_vlm_photos.py

This never changes downloaded images, VLM SQLite, or the unique manifest.
It checks whether historically paid labels outside the current download
manifest still have recoverable byte-identical originals in source_image
or cache/original, and shows every conflicting teacher label for a shared
photo. Candidate files are *not* automatically added to training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

FIELDS = ("subject", "action", "object", "adjuncts")
SHA256 = re.compile(r"^[0-9a-f]{64}$")


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def read_groups(manifest: Path) -> tuple[dict[str, str], dict[str, str]]:
    by_id: dict[str, str] = {}
    by_sha: dict[str, str] = {}
    with manifest.open(encoding="utf-8") as file:
        for line_num, line in enumerate(file, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            key = f"{row['dataset']}:{row['image_id']}"
            keys = [key] + list(row.get("duplicate_aliases") or [])
            hashes = row.get("dedup_group_sha256") or [row.get("dedup_sha256")]
            for identifier in keys:
                if identifier in by_id and by_id[identifier] != key:
                    raise ValueError(f"{manifest}:{line_num}: alias ID collision")
                by_id[identifier] = key
            for digest in hashes:
                if not isinstance(digest, str) or not SHA256.fullmatch(digest):
                    raise ValueError(
                        f"{manifest}:{line_num}: run latest "
                        "scripts/build_unique_svoa_manifest.py first"
                    )
                if digest in by_sha and by_sha[digest] != key:
                    raise ValueError(
                        f"{manifest}:{line_num}: original SHA256 collision "
                        "between canonical groups"
                    )
                by_sha[digest] = key
    return by_id, by_sha


def file_check(value: Any, expected_digest: str) -> dict[str, Any]:
    """Filesystem check, only for previously unmatched VLM rows."""
    path = Path(str(value)) if value else None
    if path is None or not path.is_file():
        return {"exists": False, "sha256_matches": False}
    return {
        "exists": True,
        "sha256_matches": bool(
            expected_digest and SHA256.fullmatch(expected_digest)
            and sha256_file(path) == expected_digest
        ),
    }


def audit(manifest: Path, state_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if not manifest.is_file():
        raise FileNotFoundError(manifest)
    if not state_path.is_file():
        raise FileNotFoundError(state_path)
    by_id, by_sha = read_groups(manifest)
    counts = Counter()
    unmatched_by_dataset = Counter()
    unmatched_by_profile = Counter()
    recoverable_by_dataset = Counter()
    historical_sha = Counter()
    rows_by_group: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    unmatched_examples = []
    recovery_candidates = []

    with sqlite3.connect(f"file:{state_path.resolve()}?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute(
            "SELECT item_key, dataset, image_id, source_image, "
            "original_path, normalized_path, "
            "source_sha256, normalized_sha256, teacher_model, prompt_version, "
            "subject, action, object, adjuncts "
            "FROM items WHERE status='done'"
        )
        for row in rows:
            counts["done"] += 1
            key = str(row["item_key"])
            dataset = str(row["dataset"])
            original_sha = str(row["source_sha256"] or "").lower()
            model_prompt = (
                f"{row['teacher_model'] or '<unknown>'} | "
                f"{row['prompt_version'] or '<unknown>'}"
            )
            matched_id = by_id.get(key)
            matched_sha = by_sha.get(original_sha)
            if matched_id and matched_sha and matched_id != matched_sha:
                counts["conflicting_key_vs_sha"] += 1
                continue
            canonical = matched_sha or matched_id
            labels = {field: str(row[field] or "") for field in FIELDS}
            if canonical:
                counts["matched_done"] += 1
                if all(labels.values()):
                    rows_by_group[(canonical, model_prompt)].append({
                        "historic_item_key": key, "labels": labels,
                    })
                continue

            counts["unmatched_done"] += 1
            unmatched_by_dataset[dataset] += 1
            unmatched_by_profile[model_prompt] += 1
            if SHA256.fullmatch(original_sha):
                historical_sha[original_sha] += 1

            source = file_check(row["source_image"], original_sha)
            original = file_check(row["original_path"], original_sha)
            normalized = file_check(row["normalized_path"], str(row["normalized_sha256"] or "").lower())
            if source["exists"]:
                counts["unmatched_source_image_path_exists"] += 1
            if original["exists"]:
                counts["unmatched_original_cache_path_exists"] += 1
            if normalized["exists"]:
                counts["unmatched_normalized_cache_path_exists"] += 1
            if original["sha256_matches"]:
                counts["unmatched_original_cache_matches_old_sha256"] += 1
            if source["sha256_matches"]:
                counts["unmatched_source_image_matches_old_sha256"] += 1
            if normalized["sha256_matches"]:
                counts["unmatched_normalized_matches_old_sha256"] += 1
            if original["sha256_matches"] or source["sha256_matches"]:
                counts["unmatched_verified_original_available"] += 1
                recoverable_by_dataset[dataset] += 1
                recovered_path = (
                    str(row["original_path"]) if original["sha256_matches"]
                    else str(row["source_image"])
                )
                recovery_candidates.append({
                    "historic_item_key": key,
                    "dataset": dataset,
                    "original_sha256": original_sha,
                    "verified_original_path": recovered_path,
                    "normalized_path": str(row["normalized_path"] or ""),
                    "teacher_model": str(row["teacher_model"] or ""),
                    "prompt_version": str(row["prompt_version"] or ""),
                })

            if len(unmatched_examples) < 15:
                unmatched_examples.append({
                    "historic_item_key": key,
                    "dataset": dataset,
                    "source_image_path_exists": source["exists"],
                    "source_image_sha256_verified": source["sha256_matches"],
                    "original_cache_path_exists": original["exists"],
                    "original_cache_sha256_verified": original["sha256_matches"],
                    "normalized_path_exists": normalized["exists"],
                    "normalized_sha256_verified": normalized["sha256_matches"],
                })

    conflicts = []
    distinct_groups = set()
    for (canonical, profile), entries in rows_by_group.items():
        distinct_groups.add(canonical)
        label_variants = {
            tuple(entry["labels"][field] for field in FIELDS)
            for entry in entries
        }
        if len(label_variants) > 1:
            conflicts.append({
                "canonical_key": canonical,
                "teacher_model_prompt": profile,
                "historic_labels": entries,
            })

    report = {
        "current_unique_manifest": str(manifest.resolve()),
        "historic_teacher_state": str(state_path.resolve()),
        "done_records": counts["done"],
        "matched_done_records": counts["matched_done"],
        "distinct_matched_canonical_photos": len(distinct_groups),
        "unmatched_done_records": counts["unmatched_done"],
        "unique_unmatched_original_sha256": len(historical_sha),
        "unmatched_by_dataset": dict(sorted(unmatched_by_dataset.items())),
        "unmatched_by_model_prompt": dict(sorted(unmatched_by_profile.items())),
        "unmatched_original_recovery_by_dataset": dict(
            sorted(recoverable_by_dataset.items())
        ),
        "original_recovery_candidates": len(recovery_candidates),
        "source_and_cache_file_checks": dict(sorted(counts.items())),
        "unmatched_examples": unmatched_examples,
        "conflicting_teacher_label_groups": len(conflicts),
        "conflicting_teacher_label_details": conflicts,
        "warning": "A verified missing original is not automatically part of the "
                   "current downloaded manifest. The recovery candidates file "
                   "is for review; do not merge it into training before "
                   "confirming source identity, format, licenses and intended "
                   "annotation correction.",
    }
    return report, recovery_candidates


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=Path("svoa_work_v2"))
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--candidates", type=Path)
    args = parser.parse_args()
    work = args.work_dir.expanduser()
    report, candidates = audit(
        args.manifest or work / "unique_manifest.jsonl",
        args.state or work / "state.sqlite3",
    )
    report_path = args.report or work / "unmatched_vlm_forensics.json"
    candidates_path = args.candidates or work / "unmatched_vlm_recovery_candidates.jsonl"
    for path in (report_path, candidates_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    with candidates_path.open("w", encoding="utf-8") as file:
        for candidate in candidates:
            file.write(json.dumps(candidate, ensure_ascii=False) + "\n")
    print(f"Previously paid teacher labels: {report['done_records']}")
    print(f"Matched existing photos:      {report['matched_done_records']}")
    print(f"Unmatched paid labels:        {report['unmatched_done_records']}")
    print(f"  Unique missing photo SHA:  {report['unique_unmatched_original_sha256']}")
    print(f"  Exact originals recovered: {report['original_recovery_candidates']}")
    print("Unmatched labels by dataset:")
    for dataset, count in report["unmatched_by_dataset"].items():
        print(f"  {dataset}: {count}")
    print(f"Groups with disagreeing prior SVOA labels: "
          f"{report['conflicting_teacher_label_groups']}")
    print(f"Detailed report: {report_path}")
    print(f"Verified original candidates (review only): {candidates_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
