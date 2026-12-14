"""Mutual Gaze reuse from the local 50k CVDF dataset and safe no-Flickr mode."""
from __future__ import annotations

import csv
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from scripts.download_svoa_images import (
    DownloadedImage,
    ImageHTTPError,
    ImageLocationsUnavailable,
    StateDB,
    build_parser,
    download_mutual_gaze,
    fetch_first_available_image,
    mutual_gaze_image_urls,
    reuse_local_openimages_for_mutual_gaze,
    stable_name,
)


def write_csv(root: Path, identifiers: list[str]):
    file = root / "_cache" / "mutual_gaze_train.csv"
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=["ImageID", "ImageUrl"])
        writer.writeheader()
        for index, image_id in enumerate(identifiers):
            writer.writerow({
                "ImageID": image_id,
                "ImageUrl": f"https://farm1.staticflickr.com/{index}.jpg",
            })
    return file


def downloaded_image(root: Path, state: StateDB, image_id: str):
    original = root / "openimages" / stable_name("openimages", f"train/{image_id}")
    original.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (11, 13), "white").save(original, "JPEG")
    state.record_success(DownloadedImage(
        dataset="openimages", image_id=f"train/{image_id}",
        source_ref=f"https://open-images-dataset.s3.amazonaws.com/train/{image_id}.jpg",
        local_path=original, width=11, height=13,
    ))
    return original


class CVDFMutualGazeTest(unittest.TestCase):
    def test_cvdf_source_default_has_no_flickr_requests(self):
        opts = build_parser().parse_args([])
        self.assertEqual(opts.mutual_gaze_source, "cvdf")
        self.assertEqual(
            build_parser().parse_args(["--mutual-gaze-source", "cvdf-flickr"])
            .mutual_gaze_source,
            "cvdf-flickr",
        )
        self.assertNotIn(
            "staticflickr",
            "\n".join(mutual_gaze_image_urls(
                "0123456789abcdef",
                "https://c3.staticflickr.com/a.jpg",
                include_flickr=False,
            )),
        )
        self.assertEqual(
            len(mutual_gaze_image_urls(
                "0123456789abcdef", "https://c3.staticflickr.com/a.jpg",
                include_flickr=True
            )), 4,
        )

    def test_local_reuse_hard_links_without_network_or_copy(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            image_id = "1234567890abcdef"
            write_csv(folder, [image_id])
            db = StateDB(folder / "download_state.sqlite3")
            try:
                original = downloaded_image(folder, db, image_id)
                with patch(
                    "scripts.download_svoa_images.fetch_first_available_image",
                    side_effect=AssertionError("should never request remote image"),
                ):
                    download_mutual_gaze(
                        db, folder, target=1, csv_url="https://unused.test/file.csv",
                        timeout=5, max_errors=1, max_consecutive_errors=1,
                        source="cvdf",
                    )
                target = folder / "mutual_gaze" / stable_name("mutual_gaze", image_id)
                self.assertTrue(target.is_file())
                self.assertEqual(os.stat(original).st_ino, os.stat(target).st_ino)
                self.assertEqual(db.success_count("mutual_gaze"), 1)
                self.assertEqual(db.success_count("openimages"), 1)
                self.assertTrue(original.is_file())
                row = db.connection.execute(
                    "SELECT source_ref, local_path, width, height FROM downloads "
                    "WHERE dataset='mutual_gaze' AND image_id=?",
                    (image_id,)
                ).fetchone()
                self.assertEqual(row["source_ref"], f"local-openimages://train/{image_id}")
                self.assertEqual(row["width"], 11)
                self.assertEqual(row["height"], 13)
                db.assert_existing_files("mutual_gaze", folder)
                self.assertEqual(db.get_offset("mutual_gaze"), 0)
                self.assertEqual(
                    reuse_local_openimages_for_mutual_gaze(
                        db, folder, [{"ImageID": image_id}]
                    ), 0,
                )
            finally:
                db.close()

    def test_local_reuse_scans_earlier_failed_records_but_does_not_rewind(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            image_ids = [f"{i:016x}" for i in range(10)]
            write_csv(folder, image_ids)
            db = StateDB(folder / "download_state.sqlite3")
            try:
                downloaded_image(folder, db, image_ids[2])
                db.record_failure(
                    "mutual_gaze", image_ids[2], "openimages://previous",
                    RuntimeError("HTTP 429")
                )
                db.set_offset("mutual_gaze", 6)
                with patch(
                    "scripts.download_svoa_images.fetch_first_available_image",
                    side_effect=AssertionError("not allowed in first link pass"),
                ):
                    download_mutual_gaze(
                        db, folder, target=1, csv_url="https://unused.test/file.csv",
                        timeout=5, max_errors=10, max_consecutive_errors=2,
                        source="cvdf",
                    )
                self.assertEqual(db.success_count("mutual_gaze"), 1)
                self.assertEqual(db.failed_count("mutual_gaze"), 0)
                self.assertEqual(db.get_offset("mutual_gaze"), 6)
            finally:
                db.close()

    def test_20_missing_cvdf_urls_do_not_trigger_fifteen_error_limit(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            image_ids = [f"{i:016x}" for i in range(20)]
            write_csv(folder, image_ids)
            db = StateDB(folder / "download_state.sqlite3")
            seen = []
            try:
                def fetch(url, timeout, attempts=3):
                    seen.append(url)
                    self.assertNotIn("staticflickr", url)
                    raise ImageHTTPError(404, url)
                with patch("scripts.download_svoa_images.fetch_remote_image",
                           side_effect=fetch):
                    with self.assertRaisesRegex(RuntimeError, "CSV ended before target"):
                        download_mutual_gaze(
                            db, folder, target=1,
                            csv_url="https://unused.test/file.csv",
                            timeout=5, max_errors=1,
                            max_consecutive_errors=2, source="cvdf",
                        )
                self.assertEqual(db.failed_count("mutual_gaze"), 20)
                self.assertEqual(db.get_offset("mutual_gaze"), 20)
                self.assertEqual(len(seen), 20 * 3)
                with patch("scripts.download_svoa_images.fetch_remote_image",
                           side_effect=AssertionError("should be at EOF")):
                    with self.assertRaisesRegex(RuntimeError, "CSV ended before target"):
                        download_mutual_gaze(
                            db, folder, target=1,
                            csv_url="https://unused.test/file.csv",
                            timeout=5, max_errors=1,
                            max_consecutive_errors=2, source="cvdf",
                        )
                self.assertEqual(db.get_offset("mutual_gaze"), 20)
            finally:
                db.close()

    def test_cvdf_only_propagates_rate_limit_and_preserves_cursor(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            write_csv(folder, ["1234567890abcdef"])
            db = StateDB(folder / "download_state.sqlite3")
            try:
                from scripts.download_svoa_images import RateLimitedError
                def rate_limited(url, timeout, attempts=3):
                    raise RateLimitedError(url, "120")
                with patch("scripts.download_svoa_images.fetch_remote_image",
                           side_effect=rate_limited):
                    with self.assertRaisesRegex(RuntimeError, "paused rather than skipping"):
                        download_mutual_gaze(
                            db, folder, target=1,
                            csv_url="https://unused.test/file.csv",
                            timeout=5, max_errors=1,
                            max_consecutive_errors=2, source="cvdf",
                        )
                self.assertEqual(db.get_offset("mutual_gaze"), 0)
                self.assertEqual(db.failed_count("mutual_gaze"), 0)
            finally:
                db.close()

    def test_all_404s_are_typed_unavailable(self):
        urls = [
            "https://open-images-dataset.s3.amazonaws.com/train/a.jpg",
            "https://open-images-dataset.s3.amazonaws.com/validation/a.jpg",
            "https://open-images-dataset.s3.amazonaws.com/test/a.jpg",
        ]
        def fail(url, timeout, attempts=3):
            raise ImageHTTPError(404, url)
        with patch("scripts.download_svoa_images.fetch_remote_image",
                   side_effect=fail):
            with self.assertRaises(ImageLocationsUnavailable):
                fetch_first_available_image(urls, timeout=1)


if __name__ == "__main__":
    unittest.main()
