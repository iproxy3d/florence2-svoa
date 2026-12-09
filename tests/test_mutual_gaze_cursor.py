"""Mutual Gaze resumes at the saved CSV cursor, never silently rewinds to 429."""
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from scripts.download_svoa_images import (
    StateDB, RateLimitedError, download_mutual_gaze, build_parser,
)


def seed_csv(root: Path, count=10):
    file = root / "_cache" / "mutual_gaze_train.csv"
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=["ImageID", "ImageUrl"])
        writer.writeheader()
        for index in range(count):
            writer.writerow({
                "ImageID": f"{index:016x}",
                "ImageUrl": f"https://farm{index}.staticflickr.com/{index}.jpg",
            })


class MutualGazeCursorTest(unittest.TestCase):
    def test_default_does_not_replay_failed_images_before_saved_highwater(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            seed_csv(root)
            state = StateDB(root / "state.sqlite3")
            try:
                state.record_failure(
                    "mutual_gaze", f"{1:016x}", "flickr://old",
                    RuntimeError("HTTP 429"))
                state.set_offset("mutual_gaze", 6)
                attempted = []
                def fetch(urls, timeout, preview_url=""):
                    attempted.append(preview_url)
                    return Image.new("RGB", (8, 8), "white"), urls[0]
                with patch(
                    "scripts.download_svoa_images.fetch_first_available_image",
                    side_effect=fetch,
                ):
                    download_mutual_gaze(
                        state, root, target=1, csv_url="https://unused.test/data.csv",
                        timeout=5, max_errors=10, max_consecutive_errors=5,
                    )
                self.assertEqual(len(attempted), 1)
                self.assertEqual(attempted[0], "https://farm6.staticflickr.com/6.jpg")
                self.assertEqual(state.get_offset("mutual_gaze"), 7)
                self.assertEqual(state.failed_count("mutual_gaze"), 1)
                self.assertEqual(state.success_count("mutual_gaze"), 1)
            finally:
                state.close()

    def test_explicit_recheck_rewinds_only_on_request_and_does_not_advance_on_429(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            seed_csv(root)
            state = StateDB(root / "state.sqlite3")
            try:
                state.record_failure(
                    "mutual_gaze", f"{1:016x}", "flickr://old",
                    RuntimeError("HTTP 429"))
                state.set_offset("mutual_gaze", 6)
                attempted = []
                def fetch(urls, timeout, preview_url=""):
                    attempted.append(preview_url)
                    raise RateLimitedError(preview_url, "120")
                with patch(
                    "scripts.download_svoa_images.fetch_first_available_image",
                    side_effect=fetch,
                ):
                    with self.assertRaisesRegex(RuntimeError, "paused rather than skipping"):
                        download_mutual_gaze(
                            state, root, target=1,
                            csv_url="https://unused.test/data.csv",
                            timeout=5, max_errors=10,
                            max_consecutive_errors=5,
                            retry_failed=True,
                        )
                self.assertEqual(attempted[0], "https://farm0.staticflickr.com/0.jpg")
                self.assertEqual(state.get_offset("mutual_gaze"), 6)
                self.assertEqual(state.failed_count("mutual_gaze"), 1)
            finally:
                state.close()

    def test_cli_is_safe_by_default_and_opt_in_retry_is_forwarded(self):
        parser = build_parser()
        self.assertFalse(parser.parse_args([]).mutual_gaze_retry_failed)
        args = parser.parse_args(["--mutual-gaze-retry-failed"])
        self.assertTrue(args.mutual_gaze_retry_failed)


if __name__ == "__main__":
    unittest.main()
