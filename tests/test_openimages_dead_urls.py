"""Regression coverage for stale BitMind Open Images v7 URLs and rate limits."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from scripts.download_svoa_images import (
    ImageHTTPError, RateLimitedError, StateDB,
    download_openimages, openimages_permanent_url_error, scan_openimages_offset,
)


def row(index):
    return {
        "row_idx": index,
        "row": {
            "index": index,
            "url": f"https://farm1.staticflickr.com/{index}.jpg",
        },
    }


def run(db, root, target, max_errors=100, max_consecutive_errors=15):
    return download_openimages(
        db, root, target=target,
        dataset_name="bitmind/open-images-v7",
        viewer_url="https://datasets-server.huggingface.co/rows",
        timeout=1,
        max_errors=max_errors,
        max_consecutive_errors=max_consecutive_errors,
    )


class OpenImagesBrokenUrlsTest(unittest.TestCase):
    def test_expired_urls_recognized_from_historical_sqlite_errors(self):
        for error in (
            "RuntimeError: HTTP 404 while downloading image",
            "RuntimeError: HTTP 410 while downloading image",
            "ImageHTTPError: HTTP 404 while downloading image",
        ):
            self.assertTrue(openimages_permanent_url_error(error))
        for error in (
            "RuntimeError: HTTP 429 while downloading image",
            "RuntimeError: HTTP 503 while downloading image",
            "RuntimeError: HTTP 4041 while downloading image",
            "RuntimeError: unavailable",
            None,
        ):
            self.assertFalse(openimages_permanent_url_error(error))

    def test_twenty_dead_urls_do_not_trigger_fifteen_consecutive_error_cutoff(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            db = StateDB(folder / "download_state.sqlite3")
            try:
                def fetch(url, timeout, attempts=3):
                    index = int(url.split("/")[-1].removesuffix(".jpg"))
                    if index < 20:
                        raise ImageHTTPError(404 if index % 2 else 410, url)
                    return Image.new("RGB", (8, 8), "white")
                with patch(
                    "scripts.download_svoa_images.dataset_viewer_rows",
                    return_value=[row(index) for index in range(21)]
                ) as viewer, patch(
                    "scripts.download_svoa_images.fetch_remote_image",
                    side_effect=fetch
                ):
                    run(db, folder, target=1, max_errors=3, max_consecutive_errors=2)
                self.assertEqual(viewer.call_args.args[3], 0)
                self.assertEqual(db.success_count("openimages"), 1)
                self.assertEqual(db.failed_count("openimages"), 20)
                self.assertEqual(db.get_offset("openimages"), 21)
                self.assertEqual(scan_openimages_offset(db)[0], 21)
                self.assertEqual(len(scan_openimages_offset(db)[1]), 20)
            finally:
                db.close()

    def test_no_retries_of_old_404s_when_starting_new_run(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            db = StateDB(folder / "download_state.sqlite3")
            try:
                db.record_failure("openimages", "74",
                    "https://example.test/74.jpg",
                    RuntimeError("HTTP 404 while downloading image"))
                db.record_failure("openimages", "77",
                    "https://example.test/77.jpg",
                    RuntimeError("HTTP 410 while downloading image"))
                db.set_offset("openimages", 120)
                with patch(
                    "scripts.download_svoa_images.dataset_viewer_rows",
                    return_value=[row(120)]
                ) as viewer, patch(
                    "scripts.download_svoa_images.fetch_remote_image",
                    return_value=Image.new("RGB", (8, 8), "white"),
                ) as fetch:
                    run(db, folder, target=1)
                self.assertEqual(viewer.call_args.args[3], 120)
                self.assertEqual(fetch.call_count, 1)
                self.assertEqual(db.get_offset("openimages"), 121)
                self.assertEqual(db.success_count("openimages"), 1)
            finally:
                db.close()

    def test_429_stops_without_marking_url_failed_or_advancing_cursor(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            db = StateDB(folder / "download_state.sqlite3")
            try:
                with patch(
                    "scripts.download_svoa_images.dataset_viewer_rows",
                    return_value=[row(0)]
                ), patch(
                    "scripts.download_svoa_images.fetch_remote_image",
                    side_effect=RateLimitedError(
                        "https://farm1.staticflickr.com/0.jpg", "120"
                    )
                ):
                    with self.assertRaisesRegex(RuntimeError, "paused without skipping"):
                        run(db, folder, target=1)
                self.assertEqual(db.get_offset("openimages"), 0)
                self.assertEqual(db.failed_count("openimages"), 0)
                with patch(
                    "scripts.download_svoa_images.dataset_viewer_rows",
                    return_value=[row(0)]
                ), patch(
                    "scripts.download_svoa_images.fetch_remote_image",
                    return_value=Image.new("RGB", (8, 8), "white"),
                ):
                    run(db, folder, target=1)
                self.assertEqual(db.get_offset("openimages"), 1)
                self.assertEqual(db.success_count("openimages"), 1)
            finally:
                db.close()

    def test_resume_retries_only_transient_failed_id(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            db = StateDB(folder / "download_state.sqlite3")
            try:
                db.record_failure(
                    "openimages", "74", "https://example.test/74.jpg",
                    ImageHTTPError(404, "https://example.test/74.jpg")
                )
                db.record_failure(
                    "openimages", "75", "https://example.test/75.jpg",
                    ImageHTTPError(503, "https://example.test/75.jpg")
                )
                db.set_offset("openimages", 120)
                offset, dead_ids = scan_openimages_offset(db)
                self.assertEqual(offset, 75)
                self.assertEqual(dead_ids, {"74"})
                with patch(
                    "scripts.download_svoa_images.dataset_viewer_rows",
                    return_value=[row(75)]
                ) as viewer, patch(
                    "scripts.download_svoa_images.fetch_remote_image",
                    return_value=Image.new("RGB", (8, 8), "white"),
                ):
                    run(db, folder, target=1)
                self.assertEqual(viewer.call_args.args[3], 75)
                self.assertEqual(db.failed_count("openimages"), 1)
                self.assertEqual(db.success_count("openimages"), 1)
                self.assertEqual(db.get_offset("openimages"), 120)
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
