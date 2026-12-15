#!/usr/bin/env python3
"""Read-only proof of legacy VLM teacher-label reuse after image ID migration.

The user retains 22k 'done' teacher rows but the old item keys may not
match today's download manifest. This compares current canonical and alias
IDs and verified original-byte SHA-256, without changing either SQLite.

First regenerate the offline manifest with the updated code:
    python scripts/build_unique_svoa_manifest.py

Then:
    python scripts/audit_legacy_vlm_reuse.py
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

FIELDS = ("subject", "action", "object", "adjuncts")
SHA256 = re.compile(r"^[0-9a-f]{64}$")


def audit(unique_manifest: Path, state_path: Path) -> dict[str, Any]:
    if not unique_manifest.is_file():
        raise FileNotFoundError(unique_manifest)
    if not state_path.is_file():
        raise FileNotFoundError(state_path)

    id_to_canonical: dict[str, str] = {}
    sha_to_canonical: dict[str, str] = {}
    canonical_count = 0
    with unique_manifest.open(encoding="utf-8") as file:
        for index, line in enumerate(file, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            canonical = f"{row['dataset']}:{row['image_id']}"
            raw_hashes = row.get("dedup_group_sha256") or [row.get("dedup_sha256")]
            if not any(raw_hashes):
                raise ValueError(
                    "The unique manifest has no SHA256 metadata; regenerate "
                    "it using 'python scripts/build_unique_svoa_manifest.py'"
                )
            canonical_count += 1
            id_to_canonical[canonical] = canonical
            for alias in row.get("duplicate_aliases", []):
                if alias in id_to_canonical and id_to_canonical[alias] != canonical:
                    raise ValueError(f"duplicate alias mapped twice: {alias}")
                id_to_canonical[alias] = canonical
            for digest in raw_hashes:
                if not SHA256.fullmatch(str(digest)):
                    raise ValueError(f"invalid SHA256 on manifest line {index}")
                if digest in sha_to_canonical and sha_to_canonical[digest] != canonical:
                    raise ValueError(f"SHA256 mapped to multiple canonical photos: {digest}")
                sha_to_canonical[digest] = canonical

    metrics = Counter()
    by_model_prompt = Counter()
    group_labels: dict[str, dict[str, set[tuple[str, ...]]]] = defaultdict(
        lambda: defaultdict(set)
    )
    group_valid: dict[str, set[str]] = defaultdict(set)
    unmatched_examples = []
    mismatch_examples = []
    mismatched_hash_and_key = 0
    invalid_content = 0

    with sqlite3.connect(f"file:{state_path.resolve()}?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute(
            "SELECT item_key, source_sha256, normalized_path, "
            "status, teacher_model, prompt_version, subject, action, object, adjuncts "
            "FROM items WHERE status='done'"
        )
        for row in rows:
            metrics["done"] += 1
            key = str(row["item_key"])
            sha = str(row["source_sha256"] or "").lower()
            model_prompt = f"{row['teacher_model'] or '<unknown>'} | {row['prompt_version'] or '<unknown>'}"
            by_model_prompt[model_prompt] += 1
            norm = row["normalized_path"]
            norm_exists = bool(norm and Path(str(norm)).is_file())
            label = tuple(str(row[field] or "") for field in FIELDS)
            label_valid = all(label)
            if norm_exists:
                metrics["normalized_file_exists"] += 1
            if sha and SHA256.fullmatch(sha):
                metrics["valid_source_sha256"] += 1
            if label_valid:
                metrics["all_svoa_fields_present"] += 1

            matched_key = id_to_canonical.get(key)
            matched_sha = sha_to_canonical.get(sha)
            if matched_key:
                metrics["matches_by_exact_or_alias_key"] += 1
            if matched_sha:
                metrics["matches_by_sha256"] += 1

            if matched_key and matched_sha and matched_key != matched_sha:
                mismatched_hash_and_key += 1
                if len(mismatch_examples) < 10:
                    mismatch_examples.append({
                        "historic_item_key": key,
                        "matched_by_key": matched_key,
                        "matched_by_sha256": matched_sha,
                    })
                continue
            canonical = matched_key or matched_sha
            if canonical:
                metrics["matches_by_any_verified_method"] += 1
                if matched_sha and not matched_key:
                    metrics["matches_by_sha256_only"] += 1
                if norm_exists and label_valid:
                    group_valid[canonical].add(model_prompt)
                    group_labels[canonical][model_prompt].add(label)
                    metrics["matched_rows_with_usable_label"] += 1
                else:
                    metrics["matched_rows_missing_cache_or_labels"] += 1
            else:
                metrics["unmatched_done_rows"] += 1
                if len(unmatched_examples) < 10:
                    unmatched_examples.append({
                        "historic_item_key": key,
                        "has_valid_sha256": bool(sha and SHA256.fullmatch(sha)),
                        "normalized_file_exists": norm_exists,
                        "teacher": model_prompt,
                    })

    ambiguous = 0
    available_by_profile = Counter()
    for canonical, profiles in group_labels.items():
        for profile, labels in profiles.items():
            if len(labels) != 1:
                ambiguous += 1
            else:
                available_by_profile[profile] += 1

    return {
        "canonical_unique_photos": canonical_count,
        "teacher_state": str(state_path.resolve()),
        "counts": dict(sorted(metrics.items())),
        "teacher_model_prompt_done": dict(sorted(by_model_prompt.items())),
        "reusable_canonical_groups_by_model_prompt": dict(
            sorted(available_by_profile.items())
        ),
        "ambiguous_groups_by_model_prompt": ambiguous,
        "key_and_hash_map_to_different_photos": mismatched_hash_and_key,
        "key_hash_conflict_examples": mismatch_examples,
        "unmatched_done_examples": unmatched_examples,
        "note": "This script is read-only. Source SHA256 matches prove identical "
                "image bytes, not just similar image content. A usable existing "
                "teacher label also needs the cached normalized image.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=Path("svoa_work_v2"))
    parser.add_argument("--unique-manifest", type=Path)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    work = args.work_dir.expanduser()
    result = audit(
        args.unique_manifest or work / "unique_manifest.jsonl",
        args.state or work / "state.sqlite3",
    )
    report = args.report or work / "legacy_vlm_reuse_audit.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print("VLM teacher cache — legacy ID and source SHA256 audit")
    for title, field in (
        ("Completed VLM records", "done"),
        ("Valid original source SHA256", "valid_source_sha256"),
        ("Normalized cache files present", "normalized_file_exists"),
        ("Matching by exact key or known alias", "matches_by_exact_or_alias_key"),
        ("Matching by original source SHA256", "matches_by_sha256"),
        ("Matching ONLY by SHA256 (legacy ID changed)", "matches_by_sha256_only"),
        ("Matched rows with usable labels/cache", "matched_rows_with_usable_label"),
        ("Unmatched historical done rows", "unmatched_done_rows"),
    ):
        print(f"{title}: {result['counts'].get(field, 0)}")
    print("Potentially reusable unique photos (teacher | prompt):")
    for profile, n in result["reusable_canonical_groups_by_model_prompt"].items():
        print(f"  {profile}: {n}")
    print("Ambiguous groups with conflicting old labels: "
          f"{result['ambiguous_groups_by_model_prompt']}")
    print("Conflicting key/hash mappings: "
          f"{result['key_and_hash_map_to_different_photos']}")
    print(f"Full read-only report: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
