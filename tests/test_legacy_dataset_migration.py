import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from scripts.download_svoa_images import (
    DownloadedImage, StateDB, register_manual_images, stable_name,
)
from scripts.migrate_legacy_dataset import (
    run, verify_recovered_id,
)


def options(old_download, new_download, *, old_work=None, new_work=None, apply=False):
    return SimpleNamespace(
        from_download=old_download,
        to_download=new_download,
        from_work=old_work,
        to_work=new_work or Path("svoa_work_v2"),
        method="hardlink",
        apply=apply,
    )


class LegacyMigrationTest(unittest.TestCase):
    def make_image(self, root, dataset, image_id):
        dest = root / dataset / stable_name(dataset, image_id)
        dest.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (14, 11), "white").save(dest)
        return dest

    def test_existing_sqlite_id_and_offset_survive_relocation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = root / "legacy" / "downloaded_images_v2"
            new = root / "repo" / "downloaded_images_v2"
            img = self.make_image(old, "swig", "images_512/hiking_172.jpg")
            hagrid = self.make_image(old, "hagrid", "like/test.jpg")
            annotation = old / "swig_annotations" / "SWiG_jsons" / "train.json"
            annotation.parent.mkdir(parents=True)
            annotation.write_text("{}", encoding="utf-8")
            cached = old / "_cache" / "mutual_gaze_train.csv"
            cached.parent.mkdir(parents=True)
            cached.write_text("ImageID\n123\n", encoding="utf-8")

            db = StateDB(old / "download_state.sqlite3")
            try:
                for dataset, image_id in [
                    ("swig", "images_512/hiking_172.jpg"),
                    ("hagrid", "like/test.jpg"),
                ]:
                    db.record_success(DownloadedImage(
                        dataset=dataset, image_id=image_id,
                        source_ref="remote.zip#member",
                        local_path=Path("/windows/path/no-longer-present.jpg"),
                        width=14, height=11,
                    ))
                db.record_failure(
                    "gqa", "bad-row", "hf://broken", RuntimeError("HTTP 429")
                )
                db.set_offset("gqa", 23913)
            finally:
                db.close()
            report = run(options(old, new))
            self.assertEqual(report["verified_images"], 2)
            self.assertFalse(report["applied"])
            self.assertFalse(new.exists())
            committed = run(options(old, new, apply=True))
            self.assertTrue(committed["applied"])
            self.assertTrue(
                (new / "swig" / img.name).is_file()
            )
            self.assertTrue((new / "hagrid" / hagrid.name).is_file())
            self.assertEqual(annotation.read_bytes(),
                             (new / annotation.relative_to(old)).read_bytes())
            self.assertTrue((new / "_cache" / "mutual_gaze_train.csv").is_file())
            saved = StateDB(new / "download_state.sqlite3")
            try:
                saved.assert_existing_files("swig")
                self.assertEqual(saved.success_count("swig"), 1)
                self.assertEqual(saved.success_count("hagrid"), 1)
                self.assertEqual(saved.failed_count("gqa"), 1)
                self.assertEqual(saved.get_offset("gqa"), 23913)
                names = saved.successful_ids("swig")
                self.assertEqual(names, {"images_512/hiking_172.jpg"})
            finally:
                saved.close()
            manifest = [
                json.loads(line)
                for line in (new / "manifest.jsonl").read_text().splitlines()
            ]
            self.assertEqual(len(manifest), 2)
            self.assertEqual(
                next(row for row in manifest if row["dataset"] == "hagrid")["image_id"],
                "like/test.jpg",
            )
            self.assertTrue(
                next(row for row in manifest if row["dataset"] == "swig")["image"].startswith(str(new))
            )

    def test_verified_filename_recovery_requires_hash_and_full_id(self):
        for dataset, image_id in [
            ("swig", "images_512/hiking_172.jpg"),
            ("easyportrait", "images/train/example.jpg"),
            ("gqa", "2386621"),
            ("openimages", "10"),
            ("mutual_gaze", "0056462f4ad1138e"),
            ("hagrid", "like/abc.jpg"),
            ("widerface", "WIDER_train/images/13--Interview/13_Tennis_100.jpg"),
        ]:
            with self.subTest(dataset=dataset):
                name = stable_name(dataset, image_id)
                self.assertEqual(verify_recovered_id(dataset, name), image_id)
        long_name = "WIDER_train/images/13--Interview/13_Interview_Interview_2_People_Visible_13_231.jpg"
        self.assertIsNone(
            verify_recovered_id("widerface", stable_name("widerface", long_name))
        )

    def test_untracked_canonical_image_blocks_download_before_redownload(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_image(root, "gqa", "2386621")
            db = StateDB(root / "download_state.sqlite3")
            try:
                with self.assertRaisesRegex(RuntimeError, "migrate_legacy_dataset"):
                    register_manual_images("gqa", root, db)
            finally:
                db.close()

    def test_stale_path_in_copied_sqlite_blocks_download(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = StateDB(root / "download_state.sqlite3")
            try:
                db.record_success(DownloadedImage(
                    dataset="gqa", image_id="42", source_ref="test",
                    local_path=Path("/old/computer/gqa/image.jpg"),
                    width=10, height=10,
                ))
                with self.assertRaisesRegex(RuntimeError, "stale SQLite"):
                    db.assert_existing_files("gqa")
            finally:
                db.close()

    def test_cached_path_still_in_old_directory_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            old = base / "old" / "downloaded_images_v2"
            new = base / "new" / "downloaded_images_v2"
            image = self.make_image(old, "gqa", "42")
            new.mkdir(parents=True)
            db = StateDB(new / "download_state.sqlite3")
            try:
                db.record_success(DownloadedImage(
                    dataset="gqa", image_id="42", source_ref="test",
                    local_path=image, width=14, height=11,
                ))
                with self.assertRaisesRegex(RuntimeError, "stale SQLite"):
                    db.assert_existing_files("gqa", new)
            finally:
                db.close()

    def test_teacher_cache_is_reconstructed_locally_and_labels_survive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = root / "old" / "downloaded_images"
            new = root / "new" / "downloaded_images_v2"
            old_work = root / "old" / "svoa_work"
            new_work = root / "new" / "svoa_work_v2"
            image_id = "images_512/example.jpg"
            self.make_image(old, "swig", image_id)
            old_work.mkdir(parents=True)
            with sqlite3.connect(old_work / "state.sqlite3") as db:
                db.execute("""
                    CREATE TABLE items (
                        dataset TEXT, image_id TEXT, source_image TEXT,
                        original_path TEXT, normalized_path TEXT,
                        status TEXT, normalized_sha256 TEXT
                    )
                """)
                db.execute(
                    "INSERT INTO items VALUES(?,?,?,?,?,?,?)",
                    (
                        "swig", image_id, "D:\\old\\downloaded_images\\swig\\x.jpg",
                        "D:\\old\\svoa_work\\cache\\original\\swig\\x.bin",
                        "D:\\old\\svoa_work\\cache\\normalized\\swig\\x.jpg",
                        "done", None,
                    ),
                )
            before = run(options(
                old, new, old_work=old_work, new_work=new_work,
            ))
            self.assertEqual(
                before["work"]["rebuild_normalized_locally"], 1,
            )
            committed = run(options(
                old, new, old_work=old_work, new_work=new_work, apply=True,
            ))
            self.assertEqual(committed["work"]["rebuild_normalized_locally"], 1)
            with sqlite3.connect(new_work / "state.sqlite3") as db:
                source, normalized, digest = db.execute(
                    "SELECT source_image,normalized_path,normalized_sha256 FROM items"
                ).fetchone()
            self.assertTrue(Path(source).is_file())
            self.assertTrue(Path(normalized).is_file())
            self.assertEqual(len(digest), 64)
            with Image.open(normalized) as image:
                self.assertEqual(image.size, (768, 768))

    def test_unidentifiable_managed_image_is_rejected_without_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = root / "old"
            new = root / "new"
            self.make_image(
                old, "widerface",
                "WIDER_train/images/13--Interview/"
                "13_Interview_Interview_2_People_Visible_13_231.jpg",
            )
            with self.assertRaisesRegex(RuntimeError, "Unsafe migration"):
                run(options(old, new, apply=True))
            self.assertFalse(new.exists())


if __name__ == "__main__":
    unittest.main()
