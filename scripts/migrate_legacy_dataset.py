#!/usr/bin/env python3
"""Safely migrate an old SVOA download directory without re-downloading images.

Run from repository root, for example:
    python scripts/migrate_legacy_dataset.py \
        --from-download /old/dataset/downloaded_images_v2 \
        --to-download ./downloaded_images_v2

Nothing is written until --apply is supplied. In --method move, source files are removed individually after transfer. The download SQLite database or manifest is the preferred source of
image IDs; filename-only recovery requires a verified SHA-256 suffix match.
"""
from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
import re
import shutil
import sqlite3
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

try:
    from .download_svoa_images import (
        DATASETS, HAGRID_GESTURES, IMAGE_SUFFIXES, StateDB, stable_name,
    )
except ImportError:
    from download_svoa_images import (
        DATASETS, HAGRID_GESTURES, IMAGE_SUFFIXES, StateDB, stable_name,
    )


MANAGED_NAME = re.compile(r"^(?P<readable>.+)-[0-9a-f]{12}\.jpg$")
AUXILIARY = ("_cache", "swig_annotations", "hagrid_annotations")


def verify_recovered_id(dataset: str, filename: str) -> str | None:
    """Recover only IDs that reproduce the full 12-hex filename hash.

    This is a conservative fallback, not an inverse of stable_name: truncated
    or ambiguously flattened filenames cannot always be reconstructed.
    """
    match = MANAGED_NAME.fullmatch(filename)
    if not match:
        return None
    readable = match.group("readable")
    candidates = [readable]
    if dataset == "swig" and readable.startswith("images_512_"):
        candidates.append("images_512/" + readable[len("images_512_"):])
    if dataset == "easyportrait" and readable.startswith("images_train_"):
        candidates.append("images/train/" + readable[len("images_train_"):])
    if dataset == "widerface" and readable.startswith("WIDER_train_images_"):
        tail = readable[len("WIDER_train_images_"):]
        category = re.match(r"(\d+--[^_]+)_(.+)", tail)
        if category:
            candidates.append(
                "WIDER_train/images/" + category.group(1) + "/" +
                category.group(2)
            )
    if dataset == "hagrid":
        for gesture in HAGRID_GESTURES:
            if readable.startswith(gesture + "_"):
                candidates.append(gesture + "/" + readable[len(gesture) + 1:])
    matches = [
        candidate for candidate in dict.fromkeys(candidates)
        if stable_name(dataset, candidate) == filename
    ]
    return matches[0] if len(matches) == 1 else None


def load_download_records(source: Path):
    records: dict[tuple[str, str], dict] = {}
    meta: dict[str, str] = {}
    db_path = source / "download_state.sqlite3"
    if db_path.is_file():
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as db:
            db.row_factory = sqlite3.Row
            for row in db.execute("SELECT * FROM downloads"):
                data = dict(row)
                records[(data["dataset"], data["image_id"])] = data
            meta = dict(db.execute("SELECT key,value FROM metadata"))
    manifest = source / "manifest.jsonl"
    if manifest.is_file():
        with manifest.open(encoding="utf-8") as stream:
            for lineno, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                entry = json.loads(line)
                dataset = entry.get("dataset")
                image_id = entry.get("image_id")
                if dataset not in DATASETS or not isinstance(image_id, str):
                    raise ValueError(f"{manifest}:{lineno}: invalid dataset or image_id")
                key = (dataset, image_id)
                if key not in records:
                    records[key] = {
                        "dataset": dataset, "image_id": image_id,
                        "source_ref": entry.get("source_ref", "legacy://manifest"),
                        "local_path": entry.get("image"),
                        "width": entry.get("width"), "height": entry.get("height"),
                        "status": "done", "attempts": 1, "last_error": None,
                        "created_at": None, "updated_at": None,
                    }
    return records, meta


def hagrid_gesture_from_source_ref(source_ref: str | None) -> str | None:
    """Identify a HaGRID class only from an explicit archive provenance."""
    if not source_ref:
        return None
    gestures = set(HAGRID_GESTURES)
    for name in re.findall(r"/([A-Za-z0-9_]+)\.zip(?=[?#]|$)", str(source_ref)):
        if name in gestures:
            return name
    return None


def hagrid_gesture_metadata(work_dir: Path | None) -> dict[str, str]:
    """Recover original HaGRID archive provenance from historical VLM rows."""
    gestures: dict[str, str] = {}
    if work_dir is None:
        return gestures
    db_file = work_dir / "state.sqlite3"
    if not db_file.is_file():
        return gestures
    with sqlite3.connect(f"file:{db_file}?mode=ro", uri=True) as db:
        fields = {column[1] for column in db.execute("PRAGMA table_info(items)")}
        if "source_metadata_json" not in fields:
            return gestures
        for image_id, metadata in db.execute(
            "SELECT image_id,source_metadata_json FROM items WHERE dataset='hagrid'"
        ):
            try:
                gesture = hagrid_gesture_from_source_ref(
                    json.loads(metadata or "{}").get("source_ref")
                )
            except (TypeError, ValueError):
                continue
            if gesture:
                gestures[str(image_id)] = gesture
    return gestures


def canonicalize_hagrid_records(records: dict, gestures: dict[str, str]):
    """Re-key old classless HaGRID IDs to gesture/member IDs.

    Old samples sometimes used plain member names as HaGRID image IDs.
    New downloader counts per-gesture prefixes; preserving plain IDs would
    cause duplicate re-downloads, so proven archive classes are restored.
    """
    remap = {}
    for key, row in list(records.items()):
        dataset, old_id = key
        if dataset != "hagrid" or any(
            old_id.startswith(gesture + "/") for gesture in HAGRID_GESTURES
        ):
            continue
        gesture = hagrid_gesture_from_source_ref(row.get("source_ref"))
        if gesture is None:
            gesture = gestures.get(old_id)
        if gesture is None:
            if row.get("status") == "done":
                raise RuntimeError(
                    "HaGRID image has no verified class: " + old_id +
                    ". Restore original download SQLite or VLM source_ref."
                )
            continue
        new_id = f"{gesture}/{old_id}"
        new_key = (dataset, new_id)
        if new_key in records and new_key != key:
            raise RuntimeError(
                f"HaGRID IDs collide during migration: {old_id} -> {new_id}"
            )
        replacement = dict(row)
        replacement["image_id"] = new_id
        replacement["_legacy_image_id"] = old_id
        del records[key]
        records[new_key] = replacement
        remap[key] = new_id
    return remap


def final_relative_path(dataset: str, image_id: str, row: dict, old_relative: Path):
    """Keep manual filenames; canonicalize downloader-managed old filenames."""
    if row.get("_legacy_image_id") and row.get("status") == "done":
        return Path(dataset) / stable_name(dataset, image_id)
    return old_relative


def expected_source_file(source: Path, row: dict) -> Path:
    dataset, image_id = row["dataset"], row["image_id"]
    local = str(row.get("local_path") or "").replace("\\", "/")
    original_name = local.rsplit("/", 1)[-1]
    # The canonical name takes priority over stale Windows or Linux absolute
    # paths stored in the old SQLite database.
    canonical = source / dataset / stable_name(dataset, image_id)
    if canonical.is_file():
        return canonical

    candidates = []
    # Manually registered image IDs already encode the full relative path.
    if "manual:" in image_id:
        candidates.append(image_id.split("manual:", 1)[1])
    # Old SQLite local_path may be absolute; retain the part *below* dataset.
    marker = "/" + dataset + "/"
    if marker in local:
        candidates.append(local.rsplit(marker, 1)[1])
    if original_name:
        candidates.append(original_name)
    legacy_id = row.get("_legacy_image_id")
    if legacy_id:
        candidates.append(stable_name(dataset, legacy_id))

    for name in candidates:
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            continue
        alternative = source / dataset / relative
        if alternative.is_file():
            return alternative
    return canonical


def inventory(source: Path, records: dict, destination: Path | None = None):
    """Match original IDs across old and new folders, including interrupted moves.

    Source SQLite remains in place until completion. If a move was interrupted
    after os.rename but before updating SQLite, the destination file is still
    matched to that SQLite identity on the next invocation.
    """
    destination = destination or source
    files: dict[tuple[str, str], tuple] = {}
    seen_paths: set[Path] = set()
    missing: list[str] = []
    unidentified: list[str] = []
    unclassified_hagrid: list[str] = []

    for key, row in records.items():
        if row.get("status") != "done":
            continue
        old_file = expected_source_file(source, row)
        new_file = expected_source_file(destination, row)
        old_exists, new_exists = old_file.is_file(), new_file.is_file()
        if old_exists and new_exists and old_file != new_file:
            if not same_file_content(old_file, new_file):
                raise RuntimeError(
                    f"same image ID has different source and target content: {key}"
                )
        if not old_exists and not new_exists:
            missing.append(f"{key[0]}:{key[1]}")
            continue
        chosen = old_file if old_exists else new_file
        base = source if old_exists else destination
        seen_paths.add(chosen)
        if old_exists and new_exists:
            seen_paths.add(new_file)
        files[key] = (chosen, key, row, chosen.relative_to(base))

    roots = [source]
    if source != destination:
        roots.append(destination)
    for base in roots:
        for dataset in DATASETS:
            folder = base / dataset
            if not folder.is_dir():
                continue
            for path in sorted(folder.rglob("*")):
                if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
                    continue
                if path in seen_paths:
                    continue
                image_id = verify_recovered_id(dataset, path.name)
                if image_id is None:
                    unidentified.append(str(path))
                    continue
                key = (dataset, image_id)
                if key in files:
                    other = files[key][0]
                    if not same_file_content(other, path):
                        raise RuntimeError(
                            f"duplicate image ID has different content: {key}"
                        )
                    seen_paths.add(path)
                    # Preserve the source copy as the one that must be moved.
                    if base == source:
                        files[key] = (path, key, files[key][2], path.relative_to(base))
                    continue
                if key in records and records[key].get("status") == "done":
                    unidentified.append(str(path))
                    continue
                records[key] = {
                    "dataset": dataset, "image_id": image_id,
                    "source_ref": "legacy://verified-filename",
                    "local_path": str(path),
                    "width": None, "height": None,
                    "status": "done", "attempts": 1, "last_error": None,
                    "created_at": None, "updated_at": None,
                }
                files[key] = (path, key, records[key], path.relative_to(base))
                seen_paths.add(path)

    for dataset, image_id in files:
        if dataset == "hagrid" and not any(
            image_id.startswith(f"{gesture}/") for gesture in HAGRID_GESTURES
        ):
            unclassified_hagrid.append(image_id)
    return list(files.values()), missing, unidentified, unclassified_hagrid

def same_file_content(source: Path, dest: Path) -> bool:
    if source.samefile(dest):
        return True
    if source.stat().st_size != dest.stat().st_size:
        return False
    def digest(path):
        h = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(block)
        return h.digest()
    return digest(source) == digest(dest)


def transfer(source: Path, destination: Path, method: str, apply: bool):
    """Move source immediately. Atomic rename uses no extra image storage.

    When the two folders are on different filesystems, copy *one* file to a
    temporary destination, verify its SHA-256, atomically install it and only
    then remove the source. Thus extra space is bounded by the largest single
    image rather than the size of the dataset.
    """
    if source.resolve() == destination.resolve():
        return "same"
    if destination.exists():
        if not same_file_content(source, destination):
            raise RuntimeError(f"conflicting destination (not identical): {destination}")
        if apply and method == "move":
            source.unlink()
            return "deduplicated"
        return "existing"
    if not apply:
        return "planned"
    destination.parent.mkdir(parents=True, exist_ok=True)
    if method == "move":
        if source.stat().st_dev == destination.parent.stat().st_dev:
            try:
                os.rename(source, destination)
                return "moved"
            except OSError as exc:
                if exc.errno != errno.EXDEV:
                    raise
                # Bind-mounted filesystems can report the same st_dev but
                # still reject rename across mount points.
        # Cross-device: at most one temporary file is needed.
        temporary = destination.with_name(destination.name + ".migration-part")
        try:
            with source.open("rb") as src, temporary.open("wb") as target:
                shutil.copyfileobj(src, target, 1024 * 1024)
                target.flush()
                os.fsync(target.fileno())
            shutil.copystat(source, temporary)
            if not same_file_content(source, temporary):
                raise RuntimeError(f"file verification failed: {source}")
            os.replace(temporary, destination)
            source.unlink()
            return "moved-cross-device"
        finally:
            temporary.unlink(missing_ok=True)

    temporary = destination.with_name(destination.name + ".migration-part")
    try:
        if method == "hardlink":
            try:
                os.link(source, temporary)
            except OSError:
                shutil.copy2(source, temporary)
        else:
            shutil.copy2(source, temporary)
        os.replace(temporary, destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return "created"

def transfer_tree(source: Path, destination: Path, method: str, apply: bool,
                  skip: frozenset[str] = frozenset()):
    count = 0
    if not source.is_dir():
        return count
    for path in source.rglob("*"):
        if not path.is_file() or path.name in skip:
            continue
        transfer(path, destination / path.relative_to(source), method, apply)
        count += 1
        if apply and count % 1000 == 0:
            print(f"auxiliary files moved: {count} ({source.name})", flush=True)
    return count


def backup_database(path: Path):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup = path.with_name(path.name + "." + stamp + ".bak")
    with sqlite3.connect(path) as old, sqlite3.connect(backup) as new:
        old.backup(new)
    return backup


def merge_download_state(destination: Path, rows: list[dict], meta: dict):
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / "download_state.sqlite3"
    if path.exists():
        print(f"Backing up destination SQLite: {backup_database(path)}")
    db = StateDB(path)
    try:
        now = datetime.now(timezone.utc).isoformat()
        with db.connection:
            for row in rows:
                db.connection.execute(
                    """
                    INSERT INTO downloads(
                        dataset,image_id,source_ref,local_path,width,height,
                        status,attempts,last_error,created_at,updated_at
                    ) VALUES(?,?,?,?,?,?,?,?,?,?,?)
                    ON CONFLICT(dataset,image_id) DO UPDATE SET
                        source_ref=CASE WHEN excluded.status='done'
                            THEN excluded.source_ref ELSE downloads.source_ref END,
                        local_path=CASE WHEN excluded.status='done'
                            THEN excluded.local_path ELSE downloads.local_path END,
                        width=COALESCE(excluded.width,downloads.width),
                        height=COALESCE(excluded.height,downloads.height),
                        status=CASE WHEN excluded.status='done'
                            THEN 'done' ELSE downloads.status END,
                        attempts=MAX(downloads.attempts,excluded.attempts),
                        updated_at=excluded.updated_at
                    """,
                    (
                        row["dataset"], row["image_id"], row["source_ref"],
                        row.get("local_path"), row.get("width"), row.get("height"),
                        row["status"], row.get("attempts") or 1,
                        row.get("last_error"), row.get("created_at") or now,
                        row.get("updated_at") or now,
                    ),
                )
            for key, value in meta.items():
                previous = db.connection.execute(
                    "SELECT value FROM metadata WHERE key=?", (key,)
                ).fetchone()
                if previous is not None and key.endswith(".next_offset"):
                    value = str(max(int(value), int(previous["value"])))
                db.connection.execute(
                    "INSERT INTO metadata(key,value) VALUES(?,?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                    (key, value),
                )
        db.export_manifest(destination / "manifest.jsonl")
    finally:
        db.close()


def work_cache_relative(value: str | None):
    if not value:
        return None
    normalized = str(value).replace("\\", "/")
    marker = "/cache/"
    if marker not in normalized:
        if normalized.startswith("cache/"):
            return Path(normalized)
        return None
    return Path("cache") / normalized.split(marker, 1)[1]


def same_teacher_labels(source_db: Path, target_db: Path, id_remap=None) -> bool:
    """Compare VLM labels, allowing deliberate HaGRID ID remapping on resume."""
    id_remap = id_remap or {}
    fields = (
        "item_key", "dataset", "image_id", "status",
        "subject", "action", "object", "adjuncts",
        "teacher_model", "prompt_version", "raw_response",
    )
    with sqlite3.connect(source_db) as source, sqlite3.connect(target_db) as target:
        def columns(conn):
            return {row[1] for row in conn.execute("PRAGMA table_info(items)")}
        common = [field for field in fields
                  if field in columns(source) and field in columns(target)]
        if "dataset" not in common or "image_id" not in common:
            return False
        projection = ", ".join(common)
        sql = f"SELECT {projection} FROM items"
        orig_rows = [list(row) for row in source.execute(sql)]
        target_rows = [tuple(row) for row in target.execute(sql)]
        for row in orig_rows:
            dataset = row[common.index("dataset")]
            image_id = row[common.index("image_id")]
            replacement = id_remap.get((dataset, image_id))
            if replacement:
                row[common.index("image_id")] = replacement
                if "item_key" in common:
                    row[common.index("item_key")] = dataset + ":" + replacement
        return sorted(tuple(row) for row in orig_rows) == sorted(target_rows)


def rewrite_dataset_jsonl(work_dir: Path, id_remap: dict, normalized_files: dict):
    """Update old absolute Windows image paths and remapped HaGRID item keys."""
    for name in ("dataset.jsonl", "dataset_vlm.jsonl", "dataset_swig_corrected.jsonl"):
        path = work_dir / name
        if not path.is_file():
            continue
        temporary = path.with_suffix(path.suffix + ".migration-part")
        changed = 0
        with path.open(encoding="utf-8") as src, temporary.open(
            "w", encoding="utf-8", newline="\n"
        ) as out:
            for lineno, raw in enumerate(src, 1):
                if not raw.strip():
                    continue
                try:
                    record = json.loads(raw)
                except json.JSONDecodeError as exc:
                    temporary.unlink(missing_ok=True)
                    raise RuntimeError(f"invalid JSONL in {path}:{lineno}") from exc
                identifier = record.get("image_id")
                if isinstance(identifier, str) and ":" in identifier:
                    dataset, old_id = identifier.split(":", 1)
                    normalized = normalized_files.get((dataset, old_id))
                    new_id = id_remap.get((dataset, old_id))
                    if new_id:
                        record["image_id"] = f"{dataset}:{new_id}"
                        changed += 1
                    if normalized:
                        record["image_path"] = normalized.relative_to(work_dir).as_posix()
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
        os.replace(temporary, path)
        if changed:
            print(f"{name}: remapped {changed} HaGRID labels", flush=True)


def migrate_work(source: Path, destination: Path, images: dict,
                 original_images: dict, method: str, apply: bool,
                 id_remap: dict | None = None):
    """Move VLM state and caches while preserving completed SVOA labels."""
    id_remap = id_remap or {}
    if not source.is_dir():
        raise ValueError(f"work directory missing: {source}")
    db_source = source / "state.sqlite3"
    if not db_source.is_file():
        raise ValueError(f"VLM state missing: {db_source}")
    counts = Counter()
    with sqlite3.connect(f"file:{db_source}?mode=ro", uri=True) as db:
        state_rows = list(db.execute(
            "SELECT dataset,image_id,source_image,original_path,"
            "normalized_path,status FROM items"
        ))
    normalized_files = {}
    for dataset, image_id, source_image, original_path, normalized_path, status in state_rows:
        key = (dataset, image_id)
        mapped_key = (dataset, id_remap.get(key, image_id))
        if mapped_key not in images:
            counts["unmatched_teacher_items"] += 1
        rel = work_cache_relative(normalized_path)
        if rel is not None:
            normalized_files[key] = destination / rel
        if status != "done":
            continue
        if rel is None:
            counts["unrecoverable_teacher_rows"] += 1
            continue
        if (source / rel).is_file() or (destination / rel).is_file():
            counts["present_normalized_cache"] += 1
        elif mapped_key in original_images and original_images[mapped_key].is_file():
            counts["rebuild_normalized_locally"] += 1
        else:
            counts["unrecoverable_teacher_rows"] += 1
    counts["teacher_rows"] = len(state_rows)
    counts["reclassified_teacher_rows"] = sum(
        1 for dataset, image_id, *_ in state_rows
        if (dataset, image_id) in id_remap
    )
    target_db = destination / "state.sqlite3"
    if target_db.is_file() and target_db.resolve() != db_source.resolve():
        with sqlite3.connect(target_db) as check:
            table = check.execute(
                "SELECT COUNT(*) FROM sqlite_master "
                "WHERE type='table' AND name='items'"
            ).fetchone()[0]
            if table:
                existing = check.execute("SELECT COUNT(*) FROM items").fetchone()[0]
                if existing and not same_teacher_labels(db_source, target_db, id_remap):
                    counts["target_state_conflict"] = existing
                elif existing:
                    counts["resumable_teacher_rows"] = existing
    if not apply:
        return dict(counts)
    if counts["target_state_conflict"]:
        raise RuntimeError("destination teacher state conflicts with old labels")
    if counts["unrecoverable_teacher_rows"]:
        raise RuntimeError(
            "VLM cache cannot be recovered for "
            f"{counts['unrecoverable_teacher_rows']} rows; "
            "transfer normalized cache files or omit --from-work."
        )

    destination.mkdir(parents=True, exist_ok=True)
    target_db = destination / "state.sqlite3"
    transfer_tree(
        source, destination, method, True,
        frozenset({"state.sqlite3", "state.sqlite3-wal", "state.sqlite3-shm", ".env"}),
    )
    if target_db.resolve() == db_source.resolve():
        print(f"Backing up VLM SQLite: {backup_database(target_db)}")
    else:
        with sqlite3.connect(db_source) as prior, sqlite3.connect(target_db) as new:
            prior.backup(new)

    try:
        from .prepare_svoa_dataset import normalize_image, DEFAULT_SIZE
    except ImportError:
        from prepare_svoa_dataset import normalize_image, DEFAULT_SIZE

    with sqlite3.connect(target_db) as db:
        fields = {r[1] for r in db.execute("PRAGMA table_info(items)")}
        for dataset, image_id, source_image, original_path, normalized_path, status in state_rows:
            old_key = (dataset, image_id)
            mapped_id = id_remap.get(old_key, image_id)
            mapped_key = (dataset, mapped_id)
            source_image = str(images.get(mapped_key, source_image))
            original_rel = work_cache_relative(original_path)
            normalized_rel = work_cache_relative(normalized_path)
            new_original = str(destination / original_rel) if original_rel else None
            new_normalized = str(destination / normalized_rel) if normalized_rel else None
            normalized_hash = None
            if status == "done" and new_normalized:
                norm_file = Path(new_normalized)
                if not norm_file.is_file():
                    normalize_image(Path(source_image), norm_file, DEFAULT_SIZE)
                    hasher = hashlib.sha256()
                    with norm_file.open("rb") as stream:
                        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                            hasher.update(chunk)
                    normalized_hash = hasher.hexdigest()
            updates = {
                "source_image": source_image,
                "original_path": new_original,
                "normalized_path": new_normalized,
            }
            if normalized_hash and "normalized_sha256" in fields:
                updates["normalized_sha256"] = normalized_hash
            if mapped_id != image_id:
                updates["image_id"] = mapped_id
                if "item_key" in fields:
                    updates["item_key"] = f"{dataset}:{mapped_id}"
            assignment = ",".join(f"{key}=?" for key in updates)
            db.execute(
                f"UPDATE items SET {assignment} WHERE dataset=? AND image_id=?",
                (*updates.values(), dataset, image_id),
            )
        db.commit()
    rewrite_dataset_jsonl(destination, id_remap, normalized_files)
    return dict(counts)


def run(args) -> dict:
    source = args.from_download.expanduser().resolve()
    dest = args.to_download.expanduser().resolve()
    if not source.is_dir():
        raise ValueError(f"source download folder does not exist: {source}")
    records, metadata = load_download_records(source)
    gestures = hagrid_gesture_metadata(
        args.from_work.expanduser().resolve() if args.from_work else None
    )
    id_remap = canonicalize_hagrid_records(records, gestures)
    files, missing, unmatched, unclassified = inventory(source, records, dest)
    # Files recovered from filenames (no download SQLite) also need HaGRID
    # class qualifiers. The historical teacher metadata can prove their class.
    extra_remap = canonicalize_hagrid_records(records, gestures)
    id_remap.update(extra_remap)
    files = [
        (
            path,
            (key[0], extra_remap.get(key, key[1])),
            records[(key[0], extra_remap.get(key, key[1]))],
            final_relative_path(
                key[0], extra_remap.get(key, key[1]),
                records[(key[0], extra_remap.get(key, key[1]))], relative,
            ),
        )
        for path, key, row, relative in files
    ]
    unclassified = [item for item in unclassified
                    if ("hagrid", item) not in extra_remap]
    count_by_dataset = dict(Counter(key[0] for _, key, _, _ in files))
    report = {
        "from_download": str(source), "to_download": str(dest),
        "download_state_found": (source / "download_state.sqlite3").is_file(),
        "manifest_found": (source / "manifest.jsonl").is_file(),
        "verified_images": len(files), "by_dataset": count_by_dataset,
        "missing_registered_images": len(missing),
        "unidentified_images": len(unmatched),
        "unclassified_hagrid_images": len(unclassified),
        "samples": {
            "missing": missing[:8],
            "unidentified": unmatched[:8],
            "unclassified_hagrid": unclassified[:8],
        },
        "work": None, "applied": False,
        "method": args.method,
        "already_at_destination": sum(
            1 for path, _, _, _ in files
            if path.is_relative_to(dest)
        ),
        "reclassified_hagrid_images": len(id_remap),
    }
    image_paths = {
        key: dest / relative for _, key, _, relative in files
    }
    original_images = {key: path for path, key, _, _ in files}
    if args.from_work:
        report["work"] = migrate_work(
            args.from_work.expanduser().resolve(),
            args.to_work.expanduser().resolve(), image_paths,
            original_images, args.method, False, id_remap,
        )
    if (report["work"] or {}).get("target_state_conflict"):
        print(json.dumps(report, ensure_ascii=False, indent=2))
        raise RuntimeError("destination VLM state already has data; refusing to overwrite")
    if (report["work"] or {}).get("unrecoverable_teacher_rows"):
        print(json.dumps(report, ensure_ascii=False, indent=2))
        raise RuntimeError("unrecoverable VLM cache rows; supply the original normalized cache")
    if missing or unmatched or unclassified:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        raise RuntimeError(
            "Unsafe migration: missing, unidentifiable, or unclassified "
            "HaGRID images. Supply the original download_state.sqlite3/"
            "manifest.jsonl or restore the files. Nothing was changed."
        )
    if not files:
        raise RuntimeError("no image files found to migrate; verify the source path")
    # Detect target conflicts for the entire transfer before any source is removed.
    for path, key, row, relative in files:
        target = dest / relative
        if path != target and target.is_file() and not same_file_content(path, target):
            raise RuntimeError(f"target image conflicts with historical ID {key}: {target}")
    # Verify both directories are disjoint, otherwise moving can traverse its
    # own output and accidentally move already-migrated images again.
    if source != dest and (source in dest.parents or dest in source.parents):
        raise RuntimeError("download source and target directories must not be nested")
    if not args.apply:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return report

    # Transfer all files before claiming successful downloads in SQLite.
    print(f"Starting {args.method}: {len(files)} identified images", flush=True)
    for index, (source_file, key, row, relative) in enumerate(files, 1):
        transfer(source_file, dest / relative, args.method, True)
        if index % 1000 == 0 or index == len(files):
            print(
                f"images processed: {index}/{len(files)} "
                f"({100.0 * index / len(files):.1f}%)",
                flush=True,
            )
    for folder in AUXILIARY:
        transfer_tree(source / folder, dest / folder, args.method, True)
    updated_rows = []
    for key, row in records.items():
        copy = dict(row)
        if row.get("status") == "done":
            copy["local_path"] = str(image_paths[key].resolve())
        copy.pop("_legacy_image_id", None)
        updated_rows.append(copy)
    merge_download_state(dest, updated_rows, metadata)
    old_status = source / "source_status.json"
    if old_status.is_file():
        status = json.loads(old_status.read_text(encoding="utf-8"))
        for item in status.get("sources", []):
            if item.get("dataset") in DATASETS:
                item["directory"] = str(dest / item["dataset"])
        status_target = dest / "source_status.json"
        temporary_status = dest / "source_status.json.migration-part"
        temporary_status.write_text(
            json.dumps(status, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary_status.replace(status_target)
    if args.from_work:
        report["work"] = migrate_work(
            args.from_work.expanduser().resolve(),
            args.to_work.expanduser().resolve(), image_paths,
            image_paths, args.method, True, id_remap,
        )
    report["applied"] = True
    report_path = dest / "migration_report.json"
    tmp_report = report_path.with_suffix(".json.tmp")
    tmp_report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    tmp_report.replace(report_path)

    if args.method == "move" and source != dest:
        # The target database, manifest and report are now complete. Remove
        # old metadata only at the end so a partial move is always resumable.
        for name in ("download_state.sqlite3", "download_state.sqlite3-wal",
                     "download_state.sqlite3-shm", "manifest.jsonl"):
            (source / name).unlink(missing_ok=True)
        (source / "source_status.json").unlink(missing_ok=True)
        if args.from_work:
            old_work = args.from_work.expanduser().resolve()
            new_work = args.to_work.expanduser().resolve()
            if old_work != new_work:
                for name in ("state.sqlite3", "state.sqlite3-wal", "state.sqlite3-shm"):
                    (old_work / name).unlink(missing_ok=True)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def resolve_directories(args):
    """Select the legacy layout based on actual files, not empty placeholders."""
    if args.from_root is None and args.from_download is None:
        raise ValueError("specify --from-root or --from-download")
    if args.from_root is not None:
        old_root = args.from_root.expanduser().resolve()
        if not old_root.is_dir():
            raise ValueError(f"old dataset folder does not exist: {old_root}")
        if args.from_download is None:
            candidates = [
                old_root / "downloaded_images_v2",
                old_root / "downloaded_images",
            ]
            viable = []
            for folder in candidates:
                if not folder.is_dir():
                    continue
                count = sum(
                    1 for dataset in DATASETS
                    for p in (folder / dataset).glob("*")
                    if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
                )
                has_db = (folder / "download_state.sqlite3").is_file()
                has_manifest = (folder / "manifest.jsonl").is_file()
                if count or has_db or has_manifest:
                    viable.append((folder, count, has_db, has_manifest))
            if len(viable) > 1:
                raise ValueError(
                    "both downloaded_images and downloaded_images_v2 contain "
                    "data; choose one explicitly with --from-download"
                )
            if not viable:
                raise ValueError(
                    f"no image data or download SQLite found under {old_root}; "
                    "use --from-download to select the actual source"
                )
            args.from_download = viable[0][0]
        if args.from_work is None and not args.skip_work:
            possible = [
                old_root / "svoa_work",
                old_root / "svoa_work_v2",
            ]
            existing = [p for p in possible if (p / "state.sqlite3").is_file()]
            if len(existing) > 1:
                raise ValueError(
                    "two VLM work databases exist; select --from-work explicitly "
                    "or pass --skip-work"
                )
            if existing:
                args.from_work = existing[0]
    if args.skip_work and args.from_work is not None:
        raise ValueError("--skip-work is incompatible with --from-work")
    if args.to_download is None:
        new_root = args.to_root or Path(".")
        args.to_download = new_root / "downloaded_images_v2"
    if args.to_work is None:
        new_root = args.to_root or Path(".")
        args.to_work = new_root / "svoa_work_v2"
    return args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-root", type=Path,
        help="old dataset/ folder; auto-detect downloaded_images[_v2] and svoa_work",
    )
    parser.add_argument(
        "--to-root", type=Path,
        help="new florence2-svoa repo folder (defaults to current directory)",
    )
    parser.add_argument("--from-download", type=Path)
    parser.add_argument("--to-download", type=Path)
    parser.add_argument("--from-work", type=Path)
    parser.add_argument("--to-work", type=Path)
    parser.add_argument(
        "--skip-work", action="store_true",
        help="only migrate downloads; leave the VLM cache in its old location",
    )
    parser.add_argument("--method", choices=("move", "copy", "hardlink"), default="move")
    parser.add_argument("--apply", action="store_true", help="commit after safe dry run")
    args = parser.parse_args()
    try:
        args = resolve_directories(args)
        run(args)
    except (ValueError, RuntimeError, sqlite3.Error) as exc:
        print(f"MIGRATION BLOCKED: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
