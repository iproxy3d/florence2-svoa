"""CVDF source must be resumable and not replace existing BitMind files."""
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from scripts.download_svoa_images import (
    DownloadedImage,
    ImageHTTPError,
    RateLimitedError,
    StateDB,
    build_parser,
    download_openimages_cvdf,
    load_cvdf_train_ids,
    run_dataset,
)


def official_csv(ids):
    rows = ["ImageID,Subset,OriginalURL,Rotation"]
    for image_id in ids:
        rows.append(f'{image_id},train,https://example.test/unused.jpg,0')
    return ("\n".join(rows) + "\n").encode()


def small_image():
    return Image.new("RGB", (8, 8), "white")


class CVDFOpenImagesTest(unittest.TestCase):
    def test_cvdf_default_and_legacy_bitmind_opt_in(self):
        opts = build_parser().parse_args([])
        self.assertEqual(opts.openimages_source, "cvdf")
        self.assertEqual(
            build_parser().parse_args(
                ["--openimages-source", "bitmind"]
            ).openimages_source, "bitmind",
        )

    def test_stream_limited_compact_id_cache_without_full_metadata(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "ids.txt"
            ids = [f"{i:016x}" for i in range(10)]
            with patch(
                "scripts.download_svoa_images.urllib.request.urlopen",
                return_value=io.BytesIO(official_csv(ids)),
            ) as urlopen:
                load_cvdf_train_ids(path, "https://example.test/ids.csv", 3, 5)
            self.assertEqual(path.read_text().splitlines(), ids[:3])
            self.assertEqual(urlopen.call_count, 1)
            with patch(
                "scripts.download_svoa_images.urllib.request.urlopen",
                side_effect=AssertionError("cache must be reused"),
            ):
                load_cvdf_train_ids(path, "https://example.test/ids.csv", 2, 5)
            with patch(
                "scripts.download_svoa_images.urllib.request.urlopen",
                return_value=io.BytesIO(official_csv(ids)),
            ) as urlopen:
                load_cvdf_train_ids(path, "https://example.test/ids.csv", 5, 5)
            self.assertEqual(path.read_text().splitlines(), ids[:5])
            self.assertEqual(urlopen.call_count, 1)

    def test_cvdf_adds_to_existing_bitmind_count_and_keeps_source_cursor(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            state = StateDB(folder / "download_state.sqlite3")
            try:
                legacy = folder / "existing.jpg"
                small_image().save(legacy)
                state.record_success(DownloadedImage(
                    dataset="openimages", image_id="74",
                    source_ref="https://farm1.staticflickr.com/a.jpg",
                    local_path=legacy, width=8, height=8,
                ))
                state.set_offset("openimages", 309)
                (folder / "_cache").mkdir()
                (folder / "_cache" / "openimages_cvdf_train_ids.txt").write_text(
                    "1234567890abcdef\n" "1234567890abcdee\n",
                )
                with patch(
                    "scripts.download_svoa_images.fetch_remote_image",
                    return_value=small_image(),
                ) as fetch:
                    download_openimages_cvdf(
                        state, folder, target=3,
                        metadata_url="https://example.test/ids.csv",
                        s3_url="https://open-images-dataset.s3.amazonaws.com/train",
                        timeout=5, candidate_limit=2,
                        max_errors=10, max_consecutive_errors=5,
                    )
                self.assertEqual(fetch.call_count, 2)
                self.assertEqual(state.get_offset("openimages"), 309)
                self.assertEqual(state.get_offset("openimages_cvdf"), 2)
                self.assertEqual(state.success_count("openimages"), 3)
                ids = state.successful_ids("openimages")
                self.assertEqual(ids, {
                    "74", "train/1234567890abcdef", "train/1234567890abcdee",
                })
            finally:
                state.close()

    def test_cvdf_preserves_cursor_at_http_429_and_resumes_exact_id(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            state = StateDB(folder / "download_state.sqlite3")
            try:
                (folder / "_cache").mkdir()
                (folder / "_cache" / "openimages_cvdf_train_ids.txt").write_text(
                    "1234567890abcdef\n1234567890abcdee\n"
                )
                calls = []
                def first_attempt(url, timeout):
                    calls.append(url)
                    if url.endswith("cdee.jpg"):
                        raise RateLimitedError(url, "60")
                    return small_image()
                with patch(
                    "scripts.download_svoa_images.fetch_remote_image",
                    side_effect=first_attempt,
                ):
                    with self.assertRaisesRegex(RuntimeError, "HTTP 429"):
                        download_openimages_cvdf(
                            state, folder, target=2,
                            metadata_url="https://example.test/ids.csv",
                            s3_url="https://example.test/train",
                            timeout=5, candidate_limit=2,
                            max_errors=10, max_consecutive_errors=5,
                        )
                self.assertEqual(state.get_offset("openimages_cvdf"), 1)
                self.assertEqual(state.failed_count("openimages"), 0)
                self.assertEqual(state.success_count("openimages"), 1)
                calls.clear()
                with patch(
                    "scripts.download_svoa_images.fetch_remote_image",
                    side_effect=lambda url, timeout: (
                        calls.append(url) or small_image()
                    ),
                ):
                    download_openimages_cvdf(
                        state, folder, target=2,
                        metadata_url="https://example.test/ids.csv",
                        s3_url="https://example.test/train",
                        timeout=5, candidate_limit=2,
                        max_errors=10, max_consecutive_errors=5,
                    )
                self.assertEqual(len(calls), 1)
                self.assertTrue(calls[0].endswith("cdee.jpg"))
                self.assertEqual(state.get_offset("openimages_cvdf"), 2)
            finally:
                state.close()

    def test_dead_official_id_skipped_preserving_legacy_db(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            state = StateDB(folder / "download_state.sqlite3")
            try:
                (folder / "_cache").mkdir()
                (folder / "_cache" / "openimages_cvdf_train_ids.txt").write_text(
                    "1234567890abcdef\n1234567890abcdee\n"
                )
                def fetch(url, timeout):
                    if url.endswith("cdef.jpg"):
                        raise ImageHTTPError(404, url)
                    return small_image()
                with patch(
                    "scripts.download_svoa_images.fetch_remote_image",
                    side_effect=fetch,
                ):
                    download_openimages_cvdf(
                        state, folder, target=1,
                        metadata_url="https://example.test/ids.csv",
                        s3_url="https://example.test/train",
                        timeout=5, candidate_limit=2,
                        max_errors=1, max_consecutive_errors=1,
                    )
                self.assertEqual(state.success_count("openimages"), 1)
                self.assertEqual(state.failed_count("openimages"), 1)
                self.assertEqual(state.get_offset("openimages_cvdf"), 2)
            finally:
                state.close()


if __name__ == "__main__":
    unittest.main()
