#!/usr/bin/env python3
"""Build a lossless-provenance, one-photo-one-row manifest for Florence-2 SVOA.

The original download manifest and images are NEVER changed. All records from
all seven datasets are considered. Duplicate detection is conservative:

* identical bytes (SHA-256), including hard links with different file paths;
* same official Open Images 16-hex ImageID in openimages and mutual_gaze.

No generic similarity model merges visually similar but different photos.
Keep one canonical item per group and a complete list of original aliases.
Prefer annotated SWiG/HaGRID records for source-specific SVOA correction.
A separate prepare step can reuse previous VLM labels for any alias.

Usage:
    python scripts/build_unique_svoa_manifest.py
    python scripts/build_unique_svoa_manifest.py --json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

OFFICIAL_ID = re.compile(r"^[0-9a-f]{16}$", flags=re.I)
SPLIT_IMAGE_ID = re.compile(r"^(?:train|validation|test)/([0-9a-f]{16})$", flags=re.I)
# Annotation-bearing sources take priority, but all source records are retained
# as provenance. Do not lose SWiG/HaGRID corrections when a photo is shared.
PREFERENCE = {
    "swig": 0,
    "hagrid": 1,
    "mutual_gaze": 2,
    "easyportrait": 3,
    "widerface": 4,
    "gqa": 5,
    "openimages": 6,
}


def official_openimages_id(record: dict[str, Any]) -> str | None:
    dataset = str(record["dataset"]).lower()
    image_id = str(record["image_id"])
    if dataset == "openimages":
        match = SPLIT_IMAGE_ID.fullmatch(image_id)
        return match.group(1).lower() if match else None
    if dataset == "mutual_gaze" and OFFICIAL_ID.fullmatch(image_id):
        return image_id.lower()
    return None


def image_dimensions(record: dict[str, Any]) -> tuple[int, int] | None:
    try:
        width = int(record.get("width") or 0)
        height = int(record.get("height") or 0)
    except (TypeError, ValueError):
        return None
    return (width, height) if width > 0 and height > 0 else None


class HashCache:
    """Track SHA256 against immutable size/mtime/ctime and disk inode.

    The cache only accelerates later runs; no downloaded files or existing
    VLM labels are modified by this builder.
    """
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS hashes ("
            "path TEXT PRIMARY KEY, size INTEGER NOT NULL, "
            "mtime_ns INTEGER NOT NULL, ctime_ns INTEGER NOT NULL, "
            "sha256 TEXT NOT NULL)"
        )
        self.by_inode: dict[tuple[int, int, int, int], str] = {}
        self.cache_hits = 0
        self.bytes_read = 0

    def digest(self, path: Path) -> str:
        stat = path.stat()
        key = (stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns)
        if key in self.by_inode:
            self.cache_hits += 1
            return self.by_inode[key]
        cached = self.db.execute(
            "SELECT sha256 FROM hashes "
            "WHERE path=? AND size=? AND mtime_ns=? AND ctime_ns=?",
            (str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns),
        ).fetchone()
        if cached is not None:
            digest = str(cached[0])
            self.cache_hits += 1
        else:
            hasher = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    hasher.update(chunk)
            digest = hasher.hexdigest()
            self.bytes_read += stat.st_size
            self.db.execute(
                "INSERT INTO hashes(path,size,mtime_ns,ctime_ns,sha256) "
                "VALUES(?,?,?,?,?) ON CONFLICT(path) DO UPDATE SET "
                "size=excluded.size,mtime_ns=excluded.mtime_ns,"
                "ctime_ns=excluded.ctime_ns,sha256=excluded.sha256",
                (str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, digest),
            )
        self.by_inode[key] = digest
        return digest

    def close(self) -> None:
        self.db.commit()
        self.db.close()


class DisjointSet:
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a: int, b: int) -> bool:
        a, b = self.find(a), self.find(b)
        if a == b:
            return False
        if self.size[a] < self.size[b]:
            a, b = b, a
        self.parent[b] = a
        self.size[a] += self.size[b]
        return True


def load_downloaded_manifest(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    items: list[dict[str, Any]] = []
    keys: set[str] = set()
    with path.open("r", encoding="utf-8") as stream:
        for index, line in enumerate(stream, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            dataset = str(record.get("dataset", "")).strip()
            image_id = str(record.get("image_id", "")).strip()
            image = str(record.get("image") or "").strip()
            if not dataset or not image_id or not image:
                raise ValueError(f"{path}:{index}: dataset/image_id/image required")
            key = dataset + ":" + image_id
            if key in keys:
                raise ValueError(f"{path}:{index}: duplicate dataset:image_id {key}")
            keys.add(key)
            source_path = Path(image).expanduser().resolve()
            if not source_path.is_file():
                raise FileNotFoundError(
                    f"{path}:{index}: downloaded image is missing: {source_path}"
                )
            items.append({
                **record,
                "dataset": dataset,
                "image_id": image_id,
                "image": str(source_path),
                "_key": key,
            })
    if not items:
        raise ValueError(f"download manifest empty: {path}")
    return items


def _write_atomic(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as out:
            for row in records:
                out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            out.flush()
            os.fsync(out.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _cached_teacher_groups(
    state_path: Path, groups: list[list[dict[str, Any]]],
) -> dict[str, Any]:
    """Read-only legacy teacher audit by exact item key AND original-byte hash.

    The historic item_key may differ from today's dataset:ImageID after
    migration. Matching by source_sha256 restores evidence for the original
    exact photo without guessing an ID or trusting mutable source paths.
    """
    default = {
        "previously_labelled_groups_any_teacher": 0,
        "primary_previously_labelled_any_teacher": 0,
        "previously_labelled_groups_exact_key": 0,
        "previously_labelled_groups_by_source_sha256": 0,
        "teacher_state_done": 0,
        "teacher_state_done_with_sha256": 0,
        "teacher_state_done_normalized_file_present": 0,
        "teacher_state_done_normalized_file_missing": 0,
        "teacher_state_done_unmatched_by_key_or_sha256": 0,
        "teacher_state_done_unmatched_examples": [],
        "teacher_state_done_by_model_prompt": {},
    }
    if not state_path.is_file():
        return default

    with sqlite3.connect(f"file:{state_path.resolve()}?mode=ro", uri=True) as db:
        try:
            rows = list(db.execute(
                "SELECT item_key, source_sha256, normalized_path, "
                "teacher_model, prompt_version FROM items WHERE status='done'"
            ))
        except sqlite3.OperationalError:
            return default

    done_keys: set[str] = set()
    done_hashes: set[str] = set()
    done_rows: list[tuple[str, str]] = []
    by_model_prompt = Counter()
    normalized_present = 0
    unmatched_examples = []
    for key, raw_sha, normalized, teacher, prompt in rows:
        key = str(key)
        digest = str(raw_sha or "").lower()
        if not re.fullmatch(r"[a-f0-9]{64}", digest):
            digest = ""
        done_keys.add(key)
        if digest:
            done_hashes.add(digest)
        done_rows.append((key, digest))
        by_model_prompt[f"{teacher or '(unknown)'} | {prompt or '(unknown)'}"] += 1
        if normalized and Path(str(normalized)).is_file():
            normalized_present += 1

    canonical_keys = {group[0]["_key"] for group in groups}
    all_keys = {item["_key"] for group in groups for item in group}
    all_hashes = {item["_sha256"] for group in groups for item in group}
    exact = 0
    sha_only = 0
    main_exact = 0
    for group in groups:
        keys = {item["_key"] for item in group}
        hashes = {item["_sha256"] for item in group}
        is_exact = not done_keys.isdisjoint(keys)
        is_sha = not done_hashes.isdisjoint(hashes)
        if is_exact:
            exact += 1
        elif is_sha:
            sha_only += 1
        if group[0]["_key"] in done_keys:
            main_exact += 1

    unmatched = [
        key for key, digest in done_rows
        if key not in all_keys and (not digest or digest not in all_hashes)
    ]
    default.update({
        "previously_labelled_groups_any_teacher": exact + sha_only,
        "primary_previously_labelled_any_teacher": main_exact,
        "previously_labelled_groups_exact_key": exact,
        "previously_labelled_groups_by_source_sha256": sha_only,
        "teacher_state_done": len(rows),
        "teacher_state_done_with_sha256": sum(bool(d) for _, d in done_rows),
        "teacher_state_done_normalized_file_present": normalized_present,
        "teacher_state_done_normalized_file_missing": len(rows) - normalized_present,
        "teacher_state_done_unmatched_by_key_or_sha256": len(unmatched),
        "teacher_state_done_unmatched_examples": unmatched[:12],
        "teacher_state_done_by_model_prompt": dict(sorted(by_model_prompt.items())),
    })
    return default



def build(
    manifest: Path,
    output: Path,
    provenance: Path,
    report_path: Path,
    hash_cache_path: Path,
    teacher_state_path: Path | None = None,
) -> dict[str, Any]:
    if output.resolve() == manifest.resolve() or provenance.resolve() == manifest.resolve():
        raise ValueError("refusing to overwrite the original download manifest")
    source = load_downloaded_manifest(manifest)
    input_by_dataset = Counter(item["dataset"] for item in source)
    cache = HashCache(hash_cache_path)
    try:
        groupset = DisjointSet(len(source))
        hash_owner: dict[str, int] = {}
        id_owner: dict[str, int] = {}
        sha_merged = 0
        id_merged = 0
        id_dimension_conflicts: list[dict[str, Any]] = []
        hagrid_classes = Counter()
        for index, item in enumerate(source):
            path = Path(item["image"])
            digest = cache.digest(path)
            item["_sha256"] = digest
            if digest in hash_owner:
                if groupset.union(index, hash_owner[digest]):
                    sha_merged += 1
            else:
                hash_owner[digest] = index

            official_id = official_openimages_id(item)
            if official_id:
                prev = id_owner.get(official_id)
                if prev is None:
                    id_owner[official_id] = index
                else:
                    old_dims = image_dimensions(source[prev])
                    new_dims = image_dimensions(item)
                    if old_dims and new_dims and old_dims != new_dims:
                        id_dimension_conflicts.append({
                            "official_image_id": official_id,
                            "first": source[prev]["_key"],
                            "other": item["_key"],
                            "first_dimensions": list(old_dims),
                            "other_dimensions": list(new_dims),
                        })
                    elif groupset.union(index, prev):
                        id_merged += 1
            if item["dataset"] == "hagrid":
                gesture = item["image_id"].split("/", 1)[0]
                hagrid_classes[gesture] += 1
            if (index + 1) % 50000 == 0:
                print(f"unique SVOA: examined {index + 1}/{len(source)} photos", flush=True)
        cache_hits, bytes_read = cache.cache_hits, cache.bytes_read
    finally:
        cache.close()

    unsorted: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for index, item in enumerate(source):
        unsorted[groupset.find(index)].append(item)

    unique_manifest: list[dict[str, Any]] = []
    provenance_rows: list[dict[str, Any]] = []
    selected_by_dataset = Counter()
    hagrid_selected = Counter()
    annotated_cross_source_groups = 0
    hagrid_gesture_conflicts: list[dict[str, Any]] = []
    grouped_for_cached = []
    for group in unsorted.values():
        group.sort(key=lambda i: (
            PREFERENCE.get(i["dataset"], 100), i["_key"]
        ))
        grouped_for_cached.append(group)
        canonical = group[0]
        selected_by_dataset[canonical["dataset"]] += 1
        if canonical["dataset"] == "hagrid":
            hagrid_selected[canonical["image_id"].split("/", 1)[0]] += 1
        if {i["dataset"] for i in group}.issuperset({"swig", "hagrid"}):
            annotated_cross_source_groups += 1
        gestures_in_group = {
            i["image_id"].split("/", 1)[0]
            for i in group if i["dataset"] == "hagrid"
        }
        if len(gestures_in_group) > 1:
            hagrid_gesture_conflicts.append({
                "canonical_key": canonical["_key"],
                "different_gestures": sorted(gestures_in_group),
            })
        aliases = [item["_key"] for item in group[1:]]
        entry = {
            k: v for k, v in canonical.items()
            if not k.startswith("_")
        }
        # The original bytes were already hashed while building this report.
        # Store verified digests so older VLM labels can be reconciled by
        # source_sha256 even if migration changed every dataset:image_id.
        entry["dedup_sha256"] = canonical["_sha256"]
        if aliases:
            entry["dedup_group_sha256"] = sorted({
                item["_sha256"] for item in group
            })
            entry["duplicate_aliases"] = aliases
            entry["original_datasets"] = sorted({
                item["dataset"] for item in group
            })
            provenance_rows.append({
                "canonical_key": canonical["_key"],
                "members": [{
                    "key": item["_key"],
                    "dataset": item["dataset"],
                    "image": item["image"],
                    "source_ref": item.get("source_ref", ""),
                    "sha256": item["_sha256"],
                    "official_openimages_id": official_openimages_id(item),
                } for item in group],
            })
        unique_manifest.append(entry)

    unique_manifest.sort(key=lambda i: (i["dataset"], i["image_id"]))
    provenance_rows.sort(key=lambda i: i["canonical_key"])
    grouped_for_cached.sort(key=lambda g: g[0]["_key"])
    report = {
        "input_manifest": str(manifest.resolve()),
        "input_source_records": len(source),
        "unique_images_for_svoa": len(unique_manifest),
        "duplicate_source_records": len(source) - len(unique_manifest),
        "groups_with_multiple_source_records": len(provenance_rows),
        "matched_by_exact_sha256_unions": sha_merged,
        "matched_by_official_openimages_id_unions": id_merged,
        "official_image_id_dimension_conflicts": len(id_dimension_conflicts),
        "official_image_id_dimension_conflict_examples": id_dimension_conflicts[:20],
        "groups_with_both_swig_and_hagrid": annotated_cross_source_groups,
        "groups_with_multiple_hagrid_gestures": len(hagrid_gesture_conflicts),
        "multiple_hagrid_gestures_examples": hagrid_gesture_conflicts[:20],
        "input_by_dataset": dict(sorted(input_by_dataset.items())),
        "selected_canonical_by_dataset": dict(sorted(selected_by_dataset.items())),
        "hagrid_source_by_class": dict(sorted(hagrid_classes.items())),
        "hagrid_canonical_by_class": dict(sorted(hagrid_selected.items())),
        "cache_hits": cache_hits,
        "file_bytes_hashed_this_run": bytes_read,
        "unique_manifest": str(output.resolve()),
        "report_path": str(report_path.resolve()),
        "duplicate_provenance_jsonl": str(provenance.resolve()),
        "note": "Near-duplicates, resized images and visually similar photos "
                "with different official IDs may remain. No images were deleted.",
    }
    if teacher_state_path is not None:
        report.update(_cached_teacher_groups(teacher_state_path, grouped_for_cached))

    _write_atomic(output, unique_manifest)
    _write_atomic(provenance, provenance_rows)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = report_path.with_suffix(report_path.suffix + ".tmp")
    try:
        temporary.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, report_path)
    finally:
        temporary.unlink(missing_ok=True)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path,
                        default=Path("downloaded_images_v2/manifest.jsonl"))
    parser.add_argument("--work-dir", type=Path, default=Path("svoa_work_v2"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--provenance", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--hash-cache", type=Path)
    parser.add_argument("--json", action="store_true", help="print complete JSON report")
    args = parser.parse_args()
    work = args.work_dir.expanduser()
    result = build(
        manifest=args.manifest.expanduser(),
        output=args.output or work / "unique_manifest.jsonl",
        provenance=args.provenance or work / "duplicate_provenance.jsonl",
        report_path=args.report or work / "unique_manifest_report.json",
        hash_cache_path=args.hash_cache or work / "dedup_hash_cache.sqlite3",
        teacher_state_path=work / "state.sqlite3",
    )
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(f"Original source records: {result['input_source_records']}")
        print(f"Unique SVOA photos:      {result['unique_images_for_svoa']}")
        print(f"Duplicate records:       {result['duplicate_source_records']}")
        print(f"Multi-record groups:     {result['groups_with_multiple_source_records']}")
        print(f"Previously labelled groups (any teacher): "
              f"{result['previously_labelled_groups_any_teacher']}")
        print("Canonical photos per dataset:")
        for dataset, count in result["selected_canonical_by_dataset"].items():
            print(f"  {dataset}: {count}")
        print(f"Full report: {result['report_path']}")
        print(f"Unique manifest: {result['unique_manifest']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
