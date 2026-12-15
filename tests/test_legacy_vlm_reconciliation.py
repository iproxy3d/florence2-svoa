"""Regression: migrated VLM cache must be recovered by original image bytes.

The old 22,300 successful teacher responses must not be discarded merely
because their historic dataset:image_id keys no longer match current images.
"""
import hashlib
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import svoa

from scripts.audit_legacy_vlm_reuse import audit
from scripts.build_unique_svoa_manifest import build
from scripts.prepare_svoa_dataset import (
    SourceItem,
    StateDB,
    export_jsonl,
    reuse_previous_teacher_labels,
)


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


class LegacyTeacherReconciliationTest(unittest.TestCase):
    def make_source(self, work):
        photo = work / "downloaded" / "gqa" / "new_name.jpg"
        photo.parent.mkdir(parents=True, exist_ok=True)
        photo.write_bytes(b"the-original-unique-JPEG-bytes")
        raw = work / "downloaded" / "manifest.jsonl"
        raw.write_text(json.dumps({
            "dataset": "gqa", "image_id": "new-identifier",
            "image": str(photo), "width": 10, "height": 20,
        }) + "\n")
        return raw, photo

    def make_builder(self, work, raw):
        report = build(
            manifest=raw,
            output=work / "unique_manifest.jsonl",
            provenance=work / "duplicate_provenance.jsonl",
            report_path=work / "unique_manifest_report.json",
            hash_cache_path=work / "dedup_hash_cache.sqlite3",
            teacher_state_path=work / "state.sqlite3",
        )
        return report

    def test_existing_paid_teacher_label_recovers_with_mismatched_ids(self):
        with tempfile.TemporaryDirectory() as name:
            work = Path(name)
            raw, photo = self.make_source(work)
            db = StateDB(work / "state.sqlite3")
            try:
                legacy = SourceItem("gqa", "OLD/historical_filename", str(photo), {}, work)
                canonical = SourceItem(
                    "gqa", "new-identifier", str(photo),
                    {"dedup_sha256": digest(photo.read_bytes())}, work,
                )
                db.register([legacy])
                normalized = work / "cache" / "normalized" / "gqa" / "old.jpg"
                normalized.parent.mkdir(parents=True, exist_ok=True)
                normalized.write_bytes(b"previously-paid-normalized-photo")
                db.update(
                    legacy.key, status="done",
                    source_sha256=digest(photo.read_bytes()),
                    normalized_path=str(normalized),
                    subject="dog", action="run", object="none",
                    adjuncts="grass", raw_response='{"subject":"dog"}',
                    teacher_model="google/gemini-3.5-flash-lite",
                    prompt_version="event_roles_v4",
                )
                report = self.make_builder(work, raw)
                self.assertEqual(report["teacher_state_done"], 1)
                self.assertEqual(report["previously_labelled_groups_exact_key"], 0)
                self.assertEqual(report["previously_labelled_groups_by_source_sha256"], 1)
                self.assertEqual(report["previously_labelled_groups_any_teacher"], 1)
                self.assertEqual(report["teacher_state_done_normalized_file_present"], 1)
                audit_report = audit(work / "unique_manifest.jsonl", work / "state.sqlite3")
                self.assertEqual(audit_report["counts"]["matches_by_sha256_only"], 1)
                self.assertEqual(
                    audit_report["reusable_canonical_groups_by_model_prompt"],
                    {"google/gemini-3.5-flash-lite | event_roles_v4": 1},
                )
                db.register([canonical])
                reused = reuse_previous_teacher_labels(
                    [canonical], db,
                    "google/gemini-3.5-flash-lite", "event_roles_v4",
                )
                self.assertEqual(reused, 1)
                self.assertEqual(db.get(canonical.key)["status"], "done")
                self.assertEqual(db.get(canonical.key)["normalized_path"], str(normalized))
                self.assertEqual(db.get(canonical.key)["action"], "run")
                out = work / "labelled.jsonl"
                self.assertEqual(
                    export_jsonl(db, out, work,
                                 "google/gemini-3.5-flash-lite",
                                 active_keys={canonical.key}),
                    1,
                )
                self.assertEqual(
                    json.loads(out.read_text().strip())["image_id"], canonical.key
                )
                self.assertEqual(db.get(legacy.key)["status"], "done")
            finally:
                db.close()

    def test_missing_normalized_image_prevents_unverifiable_reuse(self):
        with tempfile.TemporaryDirectory() as name:
            work = Path(name)
            raw, photo = self.make_source(work)
            db = StateDB(work / "state.sqlite3")
            try:
                older = SourceItem("gqa", "old", str(photo), {}, work)
                canonical = SourceItem(
                    "gqa", "new-identifier", str(photo),
                    {"dedup_sha256": digest(photo.read_bytes())}, work
                )
                db.register([older, canonical])
                db.update(
                    older.key, status="done",
                    source_sha256=digest(photo.read_bytes()),
                    normalized_path=str(work / "missing.jpg"),
                    subject="woman", action="wave",
                    object="none", adjuncts="street",
                    teacher_model="model", prompt_version="v4",
                )
                self.assertEqual(reuse_previous_teacher_labels(
                    [canonical], db, "model", "v4"), 0)
                report = self.make_builder(work, raw)
                self.assertEqual(report["teacher_state_done_normalized_file_missing"], 1)
                self.assertEqual(db.get(canonical.key)["status"], "pending")
            finally:
                db.close()

    def test_same_photo_conflicting_legacy_labels_is_not_automatically_selected(self):
        with tempfile.TemporaryDirectory() as name:
            work = Path(name)
            _, photo = self.make_source(work)
            db = StateDB(work / "state.sqlite3")
            try:
                norm = work / "cached.jpg"
                norm.write_bytes(b"already normalized")
                previous_items = [
                    SourceItem("gqa", f"old{i}", str(photo), {}, work)
                    for i in (1, 2)
                ]
                canonical = SourceItem(
                    "gqa", "new-identifier", str(photo),
                    {"dedup_sha256": digest(photo.read_bytes())}, work,
                )
                db.register([*previous_items, canonical])
                for i, item in enumerate(previous_items):
                    db.update(
                        item.key, status="done",
                        source_sha256=digest(photo.read_bytes()),
                        normalized_path=str(norm),
                        subject="man",
                        action="walk" if i == 0 else "run",
                        object="none", adjuncts="park",
                        teacher_model="teacher", prompt_version="v4",
                    )
                self.assertEqual(
                    reuse_previous_teacher_labels(
                        [canonical], db, "teacher", "v4",
                    ), 0,
                )
                self.assertEqual(db.get(canonical.key)["status"], "pending")
            finally:
                db.close()


    def test_unique_all_preflight_blocks_paid_calls_on_unmatched_teacher_cache(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            download = root / "downloaded"
            download.mkdir()
            (download / "manifest.jsonl").write_text("{}\\n")
            swig = download / "swig_annotations" / "SWiG_jsons"
            swig.mkdir(parents=True)
            for filename in ("train.json", "dev.json", "test.json",
                             "imsitu_space.json"):
                (swig / filename).write_text("{}")
            (download / "hagrid_annotations").mkdir()
            work = root / "work"
            work.mkdir()
            (work / "state.sqlite3").write_bytes(b"placeholder for mocked audit")
            args = svoa.build_parser().parse_args(["prepare", "--unique-all"])
            args.download_dir = download
            args.work_dir = work
            fake_report = {
                "counts": {"done": 22300, "matched_rows_with_usable_label": 0},
                "key_and_hash_map_to_different_photos": 0,
            }
            with patch.object(svoa, "run_script") as run, patch(
                "scripts.audit_legacy_vlm_reuse.audit", return_value=fake_report
            ):
                with self.assertRaisesRegex(RuntimeError, "22\\,300|22300"):
                    svoa.command_prepare(args, [])
            self.assertEqual(run.call_count, 1)
            self.assertEqual(run.call_args.args[0],
                             "build_unique_svoa_manifest.py")

    def test_current_key_mapped_to_different_source_sha_is_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            work = Path(name)
            db = StateDB(work / "state.sqlite3")
            try:
                original = SourceItem(
                    "swig", "same-name", "picture.jpg",
                    {"dedup_sha256": digest(b"new content")}, work,
                )
                db.register([original])
                db.update(
                    original.key, status="done", source_sha256=digest(b"old content"),
                    subject="cat", action="sleep",
                    object="none", adjuncts="room",
                    teacher_model="teacher", prompt_version="v4",
                )
                with self.assertRaisesRegex(RuntimeError, "mismatched source_sha256"):
                    reuse_previous_teacher_labels([original], db, "teacher", "v4")
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
