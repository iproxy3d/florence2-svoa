"""Read-only coverage report regression for duplicated annotated face pairs."""
from __future__ import annotations

import csv
import sqlite3
import tempfile
import unittest
from pathlib import Path

from scripts.audit_mutual_gaze_coverage import audit, source_type


class MutualGazeCoverageAuditTest(unittest.TestCase):
    def test_multiple_pairs_per_photo_and_sqlite_statuses(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / "_cache").mkdir()
            csv_path = root / "_cache" / "mutual_gaze_train.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=["ImageID", "Annotation"])
                writer.writeheader()
                for image_id in ("id1", "id1", "id2", "id3", "id2"):
                    writer.writerow({"ImageID": image_id, "Annotation": 1})
            (root / "mutual_gaze").mkdir()
            for filename in ("id1.jpg", "id2.jpg", "extra.jpg"):
                (root / "mutual_gaze" / filename).write_bytes(b"test")
            with sqlite3.connect(root / "download_state.sqlite3") as db:
                db.executescript("""
                    CREATE TABLE downloads (
                        dataset TEXT, image_id TEXT, status TEXT,
                        local_path TEXT, source_ref TEXT, last_error TEXT
                    );
                    CREATE TABLE metadata (key TEXT, value TEXT);
                """)
                for image_id, source_ref in (
                    ("id1", "local-openimages://train/id1"),
                    ("id2", "https://open-images-dataset.s3.amazonaws.com/train/id2.jpg"),
                    ("extra", "https://farm1.staticflickr.com/x.jpg"),
                ):
                    db.execute(
                        "INSERT INTO downloads VALUES (?, ?, 'done', ?, ?, NULL)",
                        ("mutual_gaze", image_id,
                         str(root / "mutual_gaze" / f"{image_id}.jpg"),
                         source_ref),
                    )
                db.execute(
                    "INSERT INTO downloads VALUES (?, ?, 'failed', NULL, ?, ?)",
                    ("mutual_gaze", "id3", "openimages://id3",
                     "ImageLocationsUnavailable: all image locations 404/410"),
                )
                db.execute("INSERT INTO metadata VALUES('mutual_gaze.next_offset', '5')")
            report = audit(root, csv_path)
            self.assertEqual(report["annotation_rows"], 5)
            self.assertEqual(report["unique_image_ids_in_csv"], 3)
            self.assertEqual(report["duplicate_annotation_rows"], 2)
            self.assertEqual(report["image_ids_with_multiple_annotations"], 2)
            self.assertEqual(report["unique_images_in_csv_available"], 2)
            self.assertEqual(report["annotation_rows_covered_by_available_images"], 4)
            self.assertEqual(report["unique_images_in_csv_failed"], 1)
            self.assertEqual(report["unique_images_in_csv_unseen"], 0)
            self.assertEqual(report["unique_images_in_csv_missing_total"], 1)
            self.assertEqual(report["registered_done_outside_csv"], 1)
            self.assertEqual(report["total_downloaded_mutual_gaze_images"], 3)
            self.assertEqual(report["saved_csv_offset"], 5)
            self.assertEqual(report["missing_files_in_done_rows"], 0)
            self.assertEqual(
                report["success_origins_all_downloaded"],
                {
                    "reused_local_openimages": 1,
                    "downloaded_cvdf": 1,
                    "downloaded_flickr": 1,
                },
            )
            self.assertEqual(
                report["historical_failure_reasons"],
                {"all_cvdf_urls_404_or_410": 1},
            )

    def test_missing_database_does_not_create_new_sqlite(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            path = root / "train.csv"
            path.write_text("ImageID\n0123456789abcdef\n", encoding="utf-8")
            with self.assertRaises(FileNotFoundError):
                audit(root, path)
            self.assertFalse((root / "download_state.sqlite3").exists())

    def test_unseen_and_missing_done_image_are_reported(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            path = root / "train.csv"
            path.write_text("ImageID\nA\nB\n", encoding="utf-8")
            with sqlite3.connect(root / "download_state.sqlite3") as db:
                db.executescript("""
                    CREATE TABLE downloads (
                        dataset TEXT, image_id TEXT, status TEXT,
                        local_path TEXT, source_ref TEXT, last_error TEXT
                    );
                    CREATE TABLE metadata (key TEXT, value TEXT);
                """)
                db.execute(
                    "INSERT INTO downloads VALUES ('mutual_gaze', 'A', 'done', ?, 'manual://A', NULL)",
                    (str(root / "missing.jpg"),),
                )
            report = audit(root, path)
            self.assertEqual(report["unique_images_in_csv_available"], 1)
            self.assertEqual(report["unique_images_in_csv_unseen"], 1)
            self.assertEqual(report["missing_files_in_done_rows"], 1)

    def test_source_ref_type(self):
        self.assertEqual(source_type("local-openimages://train/A"), "reused_local_openimages")
        self.assertEqual(source_type("manual://a"), "manual")


if __name__ == "__main__":
    unittest.main()
