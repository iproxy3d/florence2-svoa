"""Verify the exact UX: one old dataset/ path and one new checkout path."""
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from migrate_dataset import migrate
from scripts.download_svoa_images import DownloadedImage, StateDB, stable_name


def sample_image(folder, dataset, image_id):
    file = folder / dataset / stable_name(dataset, image_id)
    file.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (20, 15), "white").save(file)
    return file


def make_checkout(root):
    (root / "scripts").mkdir(parents=True)
    (root / "svoa.py").write_text("# new GitHub checkout", encoding="utf-8")
    (root / "scripts" / "download_svoa_images.py").write_text(
        "# new download engine", encoding="utf-8"
    )


class TwoFolderDatasetMigrationTest(unittest.TestCase):
    def make_tree(self, root):
        old = root / "dataset"
        new = root / "florence2-svoa"
        make_checkout(new)
        original = old / "downloaded_images"
        hagrid_member = "d9392760-2537-47df-8973-b2ef5d2d540b.jpg"
        hagrid = sample_image(original, "hagrid", hagrid_member)
        swig = sample_image(original, "swig", "images_512/hiking_172.jpg")
        db = StateDB(original / "download_state.sqlite3")
        try:
            db.record_success(DownloadedImage(
                dataset="hagrid", image_id=hagrid_member,
                source_ref=("https://example.test/datasets/hagrid_v2_zip/"
                            "no_gesture.zip#" + hagrid_member),
                local_path=hagrid, width=20, height=15,
            ))
            db.record_success(DownloadedImage(
                dataset="swig", image_id="images_512/hiking_172.jpg",
                source_ref="https://example.test/swig.zip#images_512/hiking_172.jpg",
                local_path=swig, width=20, height=15,
            ))
            db.set_offset("gqa", 12123)
        finally:
            db.close()
        work = old / "svoa_work"
        norm = work / "cache" / "normalized" / "hagrid" / hagrid.name
        norm.parent.mkdir(parents=True)
        Image.new("RGB", (768, 768), "green").save(norm)
        with sqlite3.connect(work / "state.sqlite3") as c:
            c.execute(
                "CREATE TABLE items(item_key TEXT PRIMARY KEY,"
                "dataset TEXT,image_id TEXT,status TEXT,"
                "source_metadata_json TEXT,source_image TEXT,"
                "original_path TEXT,normalized_path TEXT,"
                "subject TEXT,action TEXT,object TEXT,adjuncts TEXT)"
            )
            c.execute("INSERT INTO items VALUES(?,?,?,?,?,?,?,?,?,?,?,?)", (
                "hagrid:" + hagrid_member, "hagrid", hagrid_member, "done",
                json.dumps({"source_ref": "https://example.test/no_gesture.zip#"
                            + hagrid_member}),
                "D:\\dataset\\downloaded_images\\hagrid\\" + hagrid.name,
                None,
                "D:\\dataset\\svoa_work\\cache\\normalized\\hagrid\\" + hagrid.name,
                "person", "none", "none", "none",
            ))
        (work / "dataset.jsonl").write_text(
            json.dumps({
                "image_id": "hagrid:" + hagrid_member,
                "image_path": "D:\\dataset\\svoa_work\\cache\\normalized\\hagrid\\" + hagrid.name,
                "subject": "person", "action": "none",
                "object": "none", "adjuncts": "none",
            }) + "\n", encoding="utf-8"
        )
        model_file = old / "florence2_svoa_smoke" / "best_model" / "model.safetensors"
        model_file.parent.mkdir(parents=True)
        model_file.write_bytes(b"FAKE-MODEL-WEIGHTS")
        (old / ".env").write_text("API_KEY=TEST_PLACEHOLDER\n", encoding="utf-8")
        (old / "example.jpg").write_bytes(hagrid.read_bytes())
        (old / "download_svoa_images.py").write_text(
            "# old Python code, do not overwrite new", encoding="utf-8"
        )
        return old, new, hagrid, swig, model_file

    def test_move_two_distinct_roots_rekeys_hagrid_and_preserves_everything(self):
        with tempfile.TemporaryDirectory() as raw:
            old, new, hagrid, swig, model = self.make_tree(Path(raw))
            preview = migrate(old, new, dry_run=True)
            self.assertFalse(preview["applied"])
            self.assertEqual(preview["verified_images"], 2)
            self.assertEqual(preview["reclassified_hagrid_images"], 1)
            self.assertTrue(hagrid.exists())
            self.assertFalse((new / "downloaded_images_v2").exists())

            result = migrate(old, new)
            self.assertTrue(result["applied"])
            self.assertFalse(hagrid.exists())
            self.assertFalse(swig.exists())
            self.assertFalse(model.exists())
            self.assertTrue((new / "florence2_svoa_smoke" /
                             "best_model" / "model.safetensors").exists())
            self.assertTrue((new / ".env").exists())
            self.assertTrue((new / "example.jpg").exists())
            self.assertTrue((old / "download_svoa_images.py").is_file())
            self.assertEqual(
                (new / "scripts" / "download_svoa_images.py").read_text(),
                "# new download engine",
            )
            canonical = "no_gesture/d9392760-2537-47df-8973-b2ef5d2d540b.jpg"
            saved_hagrid = (
                new / "downloaded_images_v2" / "hagrid" /
                stable_name("hagrid", canonical)
            )
            self.assertTrue(saved_hagrid.is_file())
            state = StateDB(new / "downloaded_images_v2" / "download_state.sqlite3")
            try:
                self.assertEqual(state.successful_ids("hagrid"), {canonical})
                self.assertEqual(state.get_offset("gqa"), 12123)
                state.assert_existing_files("hagrid", new / "downloaded_images_v2")
                state.assert_existing_files("swig", new / "downloaded_images_v2")
            finally:
                state.close()
            with sqlite3.connect(new / "svoa_work_v2" / "state.sqlite3") as db:
                row = db.execute(
                    "SELECT item_key,image_id,source_image,normalized_path,"
                    "subject FROM items"
                ).fetchone()
            self.assertEqual(row[0], "hagrid:" + canonical)
            self.assertEqual(row[1], canonical)
            self.assertEqual(row[2], str(saved_hagrid))
            self.assertTrue(Path(row[3]).is_file())
            self.assertEqual(row[4], "person")
            label = json.loads(
                (new / "svoa_work_v2" / "dataset.jsonl").read_text().strip()
            )
            self.assertEqual(label["image_id"], "hagrid:" + canonical)
            self.assertTrue(
                (new / "svoa_work_v2" / label["image_path"]).is_file()
            )

    def test_existing_env_is_preserved_instead_of_overwritten(self):
        with tempfile.TemporaryDirectory() as raw:
            old, new, _, _, _ = self.make_tree(Path(raw))
            (new / ".env").write_text("API_KEY=KEEP_NEW\n", encoding="utf-8")
            migrate(old, new)
            self.assertEqual((new / ".env").read_text(), "API_KEY=KEEP_NEW\n")
            self.assertEqual(
                (new / ".env.legacy-migration").read_text(),
                "API_KEY=TEST_PLACEHOLDER\n",
            )

    def test_two_roots_not_same_or_nested_and_target_must_be_repo(self):
        with tempfile.TemporaryDirectory() as raw:
            old, new, _, _, _ = self.make_tree(Path(raw))
            with self.assertRaisesRegex(ValueError, "distinct"):
                migrate(old, old)
            with self.assertRaisesRegex(ValueError, "repository root"):
                migrate(old, new / "downloaded_images_v2")


if __name__ == "__main__":
    unittest.main()
