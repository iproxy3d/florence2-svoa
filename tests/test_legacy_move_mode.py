"""Regression tests for disk-space-neutral migration and interrupted moves."""
import sqlite3
import tempfile
import unittest
import errno
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from scripts.download_svoa_images import DownloadedImage, StateDB, stable_name
from scripts.migrate_legacy_dataset import run, transfer, resolve_directories, migrate_work


def options(source, dest, **extra):
    return SimpleNamespace(
        from_download=source,
        to_download=dest,
        from_work=extra.get("from_work"),
        to_work=extra.get("to_work", Path("svoa_work_v2")),
        method="move",
        apply=extra.get("apply", False),
    )


def image(root, dataset, image_id):
    path = root / dataset / stable_name(dataset, image_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (16, 12), "blue").save(path)
    return path


def make_download_state(root, items):
    db = StateDB(root / "download_state.sqlite3")
    try:
        for dataset, image_id, original in items:
            db.record_success(DownloadedImage(
                dataset=dataset, image_id=image_id,
                source_ref="https://example.test/a.zip#file.jpg",
                local_path=original, width=16, height=12,
            ))
        db.record_failure("gqa", "missing", "https://x", OSError("HTTP 429"))
        db.set_offset("gqa", 900)
    finally:
        db.close()


class MoveMigrationTest(unittest.TestCase):
    def test_move_deletes_each_source_and_preserves_state(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            source, dest = root / "legacy", root / "new"
            items = [
                ("swig", "images_512/person1.jpg"),
                ("gqa", "10512"),
                ("hagrid", "like/a.jpg"),
            ]
            images = [(ds, key, image(source, ds, key)) for ds, key in items]
            make_download_state(source, images)
            anno = source / "hagrid_annotations" / "annotations.json"
            anno.parent.mkdir(parents=True)
            anno.write_text("{}", encoding="utf-8")
            cached = source / "_cache" / "gaze.csv"
            cached.parent.mkdir(parents=True)
            cached.write_text("a,b", encoding="utf-8")
            old_manifest = source / "manifest.jsonl"
            old_manifest.write_text("", encoding="utf-8")
            (source / "source_status.json").write_text(
                json.dumps({"sources": [
                    {"dataset": "gqa", "directory": str(source / "gqa")}
                ]}), encoding="utf-8",
            )

            report = run(options(source, dest))
            self.assertFalse(report["applied"])
            self.assertEqual(report["verified_images"], 3)
            self.assertFalse(dest.exists())
            for _, _, path in images:
                self.assertTrue(path.is_file())

            with patch(
                "scripts.migrate_legacy_dataset.shutil.copyfileobj",
                side_effect=AssertionError("not a same-disk move"),
            ):
                done = run(options(source, dest, apply=True))
            self.assertTrue(done["applied"])
            for ds, key, path in images:
                self.assertFalse(path.exists())
                self.assertTrue((dest / ds / path.name).is_file())
            self.assertFalse(anno.exists())
            self.assertTrue((dest / "hagrid_annotations" / "annotations.json").is_file())
            self.assertFalse(cached.exists())
            self.assertTrue((dest / "_cache" / "gaze.csv").is_file())
            self.assertFalse((source / "download_state.sqlite3").exists())
            self.assertFalse(old_manifest.exists())
            self.assertFalse((source / "source_status.json").exists())
            status = json.loads((dest / "source_status.json").read_text())
            self.assertEqual(status["sources"][0]["directory"], str(dest / "gqa"))
            db = StateDB(dest / "download_state.sqlite3")
            try:
                for ds in ["swig", "gqa", "hagrid"]:
                    db.assert_existing_files(ds, dest)
                    self.assertEqual(db.success_count(ds), 1)
                self.assertEqual(db.get_offset("gqa"), 900)
                self.assertEqual(db.failed_count("gqa"), 1)
            finally:
                db.close()
            self.assertEqual(
                len((dest / "manifest.jsonl").read_text().splitlines()), 3
            )

    def test_interrupted_move_continues_without_recopies(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            source, dest = root / "legacy", root / "new"
            items = [("gqa", str(n)) for n in range(3)]
            paths = [(ds, key, image(source, ds, key)) for ds, key in items]
            make_download_state(source, paths)
            first = paths[0][2]
            real_transfer = transfer
            state = {"calls": 0}
            def interrupted(src, destination, method, apply):
                result = real_transfer(src, destination, method, apply)
                if src.suffix == ".jpg":
                    state["calls"] += 1
                    if state["calls"] == 1:
                        raise RuntimeError("simulated power loss after rename")
                return result
            with patch(
                "scripts.migrate_legacy_dataset.transfer",
                side_effect=interrupted,
            ):
                with self.assertRaisesRegex(RuntimeError, "power loss"):
                    run(options(source, dest, apply=True))
            self.assertFalse(first.is_file())
            self.assertTrue((dest / "gqa" / first.name).is_file())
            self.assertTrue((source / "download_state.sqlite3").is_file())
            report = run(options(source, dest))
            self.assertEqual(report["verified_images"], 3)
            self.assertEqual(report["already_at_destination"], 1)
            done = run(options(source, dest, apply=True))
            self.assertTrue(done["applied"])
            self.assertEqual(len(list((dest / "gqa").glob("*.jpg"))), 3)
            self.assertFalse(any((source / "gqa").glob("*.jpg")))
            db = StateDB(dest / "download_state.sqlite3")
            try:
                self.assertEqual(db.success_count("gqa"), 3)
                db.assert_existing_files("gqa", dest)
            finally:
                db.close()

    def test_target_conflict_stops_before_removing_any_file(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            source, dest = root / "legacy", root / "new"
            path = image(source, "gqa", "4")
            make_download_state(source, [("gqa", "4", path)])
            collision = dest / "gqa" / path.name
            collision.parent.mkdir(parents=True)
            Image.new("RGB", (16, 12), "red").save(collision)
            with self.assertRaises(RuntimeError):
                run(options(source, dest, apply=True))
            self.assertTrue(path.is_file())
            self.assertTrue((source / "download_state.sqlite3").exists())

    def test_no_download_sqlite_filename_hash_recovery(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            source, dest = root / "downloaded_images", root / "downloaded_images_v2"
            path = image(source, "gqa", "00538")
            out = run(options(source, dest, apply=True))
            self.assertEqual(out["by_dataset"]["gqa"], 1)
            self.assertFalse(path.is_file())
            db = StateDB(dest / "download_state.sqlite3")
            try:
                self.assertEqual(db.successful_ids("gqa"), {"00538"})
            finally:
                db.close()

    def test_old_root_detects_downloads_and_vlm_work(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            old_root, new_root = root / "old_dataset", root / "new_repo"
            image(old_root / "downloaded_images", "gqa", "12")
            (old_root / "svoa_work").mkdir(parents=True)
            with sqlite3.connect(old_root / "svoa_work" / "state.sqlite3") as db:
                db.execute("CREATE TABLE items(dataset TEXT, image_id TEXT)")
            args = SimpleNamespace(
                from_root=old_root, to_root=new_root,
                from_download=None, to_download=None,
                from_work=None, to_work=None, skip_work=False,
            )
            found = resolve_directories(args)
            self.assertEqual(found.from_download, old_root / "downloaded_images")
            self.assertEqual(found.to_download, new_root / "downloaded_images_v2")
            self.assertEqual(found.from_work, old_root / "svoa_work")
            self.assertEqual(found.to_work, new_root / "svoa_work_v2")

    def test_root_detection_rejects_two_legacy_download_roots(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            image(root / "downloaded_images", "gqa", "12")
            image(root / "downloaded_images_v2", "swig", "person.jpg")
            args = SimpleNamespace(
                from_root=root, to_root=root / "repo",
                from_download=None, to_download=None,
                from_work=None, to_work=None, skip_work=True,
            )
            with self.assertRaisesRegex(ValueError, "both downloaded_images"):
                resolve_directories(args)

    def test_cross_device_fallback_verifies_then_deletes_source(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            old, new = root / "old.jpg", root / "new.jpg"
            Image.new("RGB", (32, 24), "yellow").save(old)
            content = old.read_bytes()
            # Simulate bind-mounted paths that report the same device but
            # reject rename with EXDEV.
            with patch(
                "scripts.migrate_legacy_dataset.os.rename",
                side_effect=OSError(errno.EXDEV, "cross-device link"),
            ):
                result = transfer(old, new, "move", apply=True)
            self.assertEqual(result, "moved-cross-device")
            self.assertFalse(old.exists())
            self.assertEqual(new.read_bytes(), content)
            self.assertFalse(new.with_name("new.jpg.migration-part").exists())

    def test_nested_manual_image_keeps_id_and_subdirectory(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            source, dest = root / "old", root / "new"
            image_id = "like/manual:like/custom.jpg"
            path = source / "hagrid" / "like" / "custom.jpg"
            path.parent.mkdir(parents=True)
            Image.new("RGB", (11, 12), "orange").save(path)
            make_download_state(source, [("hagrid", image_id, path)])
            done = run(options(source, dest, apply=True))
            self.assertTrue(done["applied"])
            self.assertFalse(path.exists())
            self.assertTrue((dest / "hagrid" / "like" / "custom.jpg").exists())
            db = StateDB(dest / "download_state.sqlite3")
            try:
                self.assertEqual(db.successful_ids("hagrid"), {image_id})
                db.assert_existing_files("hagrid", dest)
            finally:
                db.close()

    def test_resume_after_target_teacher_sqlite_was_written(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            source, dest = root / "old_download", root / "new_download"
            old_work, new_work = root / "old_work", root / "new_work"
            img = image(source, "gqa", "71")
            make_download_state(source, [("gqa", "71", img)])
            norm = old_work / "cache" / "normalized" / "gqa" / "71.jpg"
            norm.parent.mkdir(parents=True)
            Image.new("RGB", (768, 768), "green").save(norm)
            with sqlite3.connect(old_work / "state.sqlite3") as db:
                db.execute(
                    "CREATE TABLE items(dataset TEXT,image_id TEXT,"
                    "source_image TEXT,original_path TEXT,normalized_path TEXT,"
                    "status TEXT,normalized_sha256 TEXT)"
                )
                db.execute(
                    "INSERT INTO items VALUES(?,?,?,?,?,?,?)",
                    ("gqa", "71", str(img), None, str(norm), "done", None),
                )
            args = options(source, dest, from_work=old_work,
                           to_work=new_work, apply=True)

            def fail_after_database_created(*call_args):
                result = migrate_work(*call_args)
                if call_args[-2]:
                    raise RuntimeError("interrupted after work SQLite")
                return result

            with patch(
                "scripts.migrate_legacy_dataset.migrate_work",
                side_effect=fail_after_database_created,
            ):
                with self.assertRaisesRegex(RuntimeError, "work SQLite"):
                    run(args)
            self.assertTrue((new_work / "state.sqlite3").is_file())
            self.assertTrue((old_work / "state.sqlite3").is_file())
            preview = run(options(
                source, dest, from_work=old_work, to_work=new_work,
            ))
            self.assertEqual(preview["work"]["resumable_teacher_rows"], 1)
            done = run(args)
            self.assertTrue(done["applied"])
            self.assertFalse((old_work / "state.sqlite3").exists())

    def test_move_teacher_state_and_cache_without_api_calls(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            source, dest = root / "legacy_downloaded", root / "new_downloaded"
            old_work, new_work = root / "svoa_work", root / "svoa_work_v2"
            img = image(source, "gqa", "14")
            make_download_state(source, [("gqa", "14", img)])
            norm = old_work / "cache" / "normalized" / "gqa" / "14.jpg"
            norm.parent.mkdir(parents=True)
            Image.new("RGB", (768, 768), "green").save(norm)
            old_work.mkdir(exist_ok=True)
            with sqlite3.connect(old_work / "state.sqlite3") as db:
                db.execute(
                    "CREATE TABLE items(dataset TEXT,image_id TEXT,"
                    "source_image TEXT,original_path TEXT,normalized_path TEXT,"
                    "status TEXT,normalized_sha256 TEXT)"
                )
                db.execute(
                    "INSERT INTO items VALUES(?,?,?,?,?,?,?)",
                    ("gqa", "14", str(img), None, str(norm), "done", None),
                )
            args = options(source, dest, from_work=old_work,
                           to_work=new_work, apply=True)
            done = run(args)
            self.assertTrue(done["applied"])
            self.assertFalse(norm.exists())
            self.assertTrue(
                (new_work / "cache" / "normalized" / "gqa" / "14.jpg").exists()
            )
            self.assertFalse((old_work / "state.sqlite3").exists())
            with sqlite3.connect(new_work / "state.sqlite3") as db:
                original, normalized = db.execute(
                    "SELECT source_image,normalized_path FROM items"
                ).fetchone()
            self.assertTrue(Path(original).is_file())
            self.assertTrue(Path(normalized).is_file())


if __name__ == "__main__":
    unittest.main()
