"""Read-only forensic reconciliation for old SVOA labels outside downloaded data."""
import hashlib
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from scripts.audit_unmatched_vlm_photos import audit


def sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


class HistoricalVLMAuditTest(unittest.TestCase):
    def make_db(self, root: Path):
        state = root / "state.sqlite3"
        db = sqlite3.connect(state)
        db.executescript("""
            CREATE TABLE items (
                item_key TEXT, dataset TEXT, image_id TEXT,
                source_image TEXT, original_path TEXT,
                normalized_path TEXT, source_sha256 TEXT,
                normalized_sha256 TEXT, teacher_model TEXT,
                prompt_version TEXT, status TEXT,
                subject TEXT, action TEXT, object TEXT, adjuncts TEXT
            );
        """)
        return db, state

    def append(self, db, root, key, dataset, payload, action,
               original_exists=True, include_norm=True):
        image = root / (key.replace(":", "_").replace("/", "_") + ".jpg")
        norm = root / (image.name + "-normal.jpg")
        if original_exists:
            image.write_bytes(payload)
        if include_norm:
            norm.write_bytes(b"norm" + payload)
        db.execute(
            "INSERT INTO items VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                key, dataset, key.split(":", 1)[-1],
                str(image), str(image), str(norm),
                sha(payload), sha(b"norm" + payload),
                "google/gemini-3.5-flash-lite", "event_roles_v4",
                "done", "person", action, "none", "room",
            )
        )

    def test_detects_exact_missing_images_and_conflicting_teacher_labels(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            raw = root / "unique_manifest.jsonl"
            raw.write_text(json.dumps({
                "dataset": "gqa", "image_id": "new-1",
                "image": str(root / "main.jpg"),
                "dedup_sha256": sha(b"canonical"),
            }) + "\n")
            db, state = self.make_db(root)
            try:
                # The exact photo exists under today's canonical sha;
                # historic model responses disagree: flag rather than pick one.
                self.append(db, root, "gqa:old-one", "gqa",
                            b"canonical", "walk")
                self.append(db, root, "gqa:old-two", "gqa",
                            b"canonical", "run")
                # Original photo outside the new corpus, still present:
                self.append(db, root, "hagrid:old-image", "hagrid",
                            b"only-in-old-corpus", "like")
                # Another paid label outside new corpus; original file lost,
                # but VLM normalized cache remains valid.
                self.append(db, root, "hagrid:lost-original", "hagrid",
                            b"truly-missing-original", "look",
                            original_exists=False)
                db.commit()
                before_count = db.execute("SELECT COUNT(*) FROM items").fetchone()[0]
            finally:
                db.close()
            result, candidates = audit(raw, state)
            self.assertEqual(result["done_records"], 4)
            self.assertEqual(result["matched_done_records"], 2)
            self.assertEqual(result["unmatched_done_records"], 2)
            self.assertEqual(result["unmatched_by_dataset"], {"hagrid": 2})
            self.assertEqual(result["original_recovery_candidates"], 1)
            self.assertEqual(result["unique_unmatched_original_sha256"], 2)
            self.assertEqual(
                result["source_and_cache_file_checks"]["unmatched_normalized_matches_old_sha256"],
                2,
            )
            self.assertEqual(result["conflicting_teacher_label_groups"], 1)
            self.assertEqual(
                set(r["labels"]["action"] for r in
                    result["conflicting_teacher_label_details"][0]["historic_labels"]),
                {"walk", "run"},
            )
            self.assertEqual(candidates[0]["historic_item_key"], "hagrid:old-image")
            self.assertEqual(
                candidates[0]["original_sha256"], sha(b"only-in-old-corpus")
            )
            with sqlite3.connect(state) as verify:
                self.assertEqual(
                    verify.execute("SELECT COUNT(*) FROM items").fetchone()[0],
                    before_count,
                )

    def test_hash_missing_refuses_unsafe_recovery_without_bytes(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            manifest = root / "manifest.jsonl"
            manifest.write_text(json.dumps({
                "dataset": "swig", "image_id": "a",
                "dedup_sha256": sha(b"photo"),
            }) + "\n")
            db, state = self.make_db(root)
            try:
                self.append(db, root, "swig:old", "swig",
                            b"different-content", "smile",
                            original_exists=False, include_norm=False)
                db.commit()
            finally:
                db.close()
            report, candidates = audit(manifest, state)
            self.assertEqual(report["unmatched_done_records"], 1)
            self.assertEqual(report["original_recovery_candidates"], 0)
            self.assertFalse(candidates)

    def test_missing_manifest_is_explicit_error(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            _, state = self.make_db(root)
            with self.assertRaises(FileNotFoundError):
                audit(root / "missing.jsonl", state)


if __name__ == "__main__":
    unittest.main()
