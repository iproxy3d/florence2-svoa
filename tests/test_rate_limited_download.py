"""Ensure 429 is treated as a temporary host restriction, not a missing image."""
from __future__ import annotations

import csv
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from scripts.download_svoa_images import (
    RateLimitedError,
    StateDB,
    download_mutual_gaze,
    fetch_first_available_image,
    fetch_remote_image,
    request_headers,
)


class RateLimitedDownloadTest(unittest.TestCase):
    def test_only_hugging_face_hosts_receive_hf_token(self):
        with patch.dict("os.environ", {"HF_TOKEN": "do-not-leak"}, clear=False):
            for url in (
                "https://farm1.staticflickr.com/1/photo.jpg",
                "https://open-images-dataset.s3.amazonaws.com/train/x.jpg",
                "https://not-huggingface.co.example.net/test",
            ):
                self.assertNotIn("Authorization", request_headers("image/*", url))
            self.assertEqual(
                request_headers("image/*", "https://huggingface.co/test")[
                    "Authorization"
                ],
                "Bearer do-not-leak",
            )
            self.assertEqual(
                request_headers(
                    "application/json", "https://datasets-server.huggingface.co/rows"
                )["Authorization"],
                "Bearer do-not-leak",
            )

    def test_429_retains_retry_after_and_is_not_reported_as_404(self):
        url = "https://farm1.staticflickr.com/1/photo.jpg"
        error = urllib.error.HTTPError(
            url, 429, "Too Many Requests", {"Retry-After": "120"}, None
        )
        with patch("scripts.download_svoa_images.urllib.request.urlopen",
                   side_effect=error):
            with self.assertRaises(RateLimitedError) as error_context:
                fetch_remote_image(url, timeout=1, attempts=1)
        self.assertIn("429", str(error_context.exception))
        self.assertEqual(error_context.exception.retry_after, "120")

    def test_failed_mirrors_do_not_hide_flickr_rate_limit(self):
        urls = [
            "https://open-images-dataset.s3.amazonaws.com/train/123.jpg",
            "https://open-images-dataset.s3.amazonaws.com/validation/123.jpg",
            "https://open-images-dataset.s3.amazonaws.com/test/123.jpg",
            "https://farm1.staticflickr.com/1/123.jpg",
        ]
        def fake_fetch(url, timeout, attempts=3):
            if "staticflickr" in url:
                raise RateLimitedError(url, "60")
            raise RuntimeError("HTTP 404 while downloading image")
        with patch("scripts.download_svoa_images.fetch_remote_image",
                   side_effect=fake_fetch) as mocked:
            with self.assertRaises(RateLimitedError):
                fetch_first_available_image(urls, timeout=1, preview_url=urls[-1])
        self.assertEqual(mocked.call_count, 4)
        self.assertEqual(mocked.call_args.kwargs["attempts"], 1)

    def test_mutual_gaze_does_not_skip_or_fail_on_429_then_resumes(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            cache = root / "_cache" / "mutual_gaze_train.csv"
            cache.parent.mkdir(parents=True)
            with cache.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=["ImageID", "ImageUrl"])
                writer.writeheader()
                writer.writerow({
                    "ImageID": "0123456789abcdef",
                    "ImageUrl": "https://farm1.staticflickr.com/1/one.jpg",
                })
            db = StateDB(root / "download_state.sqlite3")
            try:
                def limited(urls, timeout, preview_url=""):
                    raise RateLimitedError(preview_url, "120")
                with patch(
                    "scripts.download_svoa_images.fetch_first_available_image",
                    side_effect=limited,
                ):
                    with self.assertRaisesRegex(RuntimeError, "paused rather than skipping"):
                        download_mutual_gaze(
                            db, root, target=1, csv_url="https://example.test/a.csv",
                            timeout=1, max_errors=100, max_consecutive_errors=15,
                        )
                self.assertEqual(db.get_offset("mutual_gaze"), 0)
                self.assertEqual(db.failed_count("mutual_gaze"), 0)
                self.assertEqual(db.success_count("mutual_gaze"), 0)
                with patch(
                    "scripts.download_svoa_images.fetch_first_available_image",
                    return_value=(
                        Image.new("RGB", (8, 8), "white"),
                        "https://example.test/photo.jpg",
                    ),
                ):
                    download_mutual_gaze(
                        db, root, target=1, csv_url="https://example.test/a.csv",
                        timeout=1, max_errors=100, max_consecutive_errors=15,
                    )
                self.assertEqual(db.get_offset("mutual_gaze"), 1)
                self.assertEqual(db.success_count("mutual_gaze"), 1)
                self.assertEqual(db.failed_count("mutual_gaze"), 0)
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
