#!/usr/bin/env python3
"""Probe SVOA image sources and download a small resumable sample.

The default command tries to keep exactly one image from every configured
source::

    python download_svoa_images.py \
        --output-dir ./downloaded_images \
        --limit-per-dataset 1

The program never downloads a complete large archive as a fallback. Sources
are handled in one of two ways:

* individual images are requested by URL/ID (GQA, Open Images, Mutual Gaze);
* selected members are read from a remote ZIP with HTTP Range requests
  (SWiG, EasyPortrait, WIDER FACE, HaGRIDv2). ZIP members are processed
  in physical order or shuffled in contiguous blocks instead of per file.

If selective access is unavailable, the dataset directory is still created
and receives ``_PLACE_IMAGES_HERE.txt``. Images can be copied there manually
at a later stage. A failed probe is expected and does not make the command
fail unless ``--strict`` is supplied.

Progress is stored in SQLite. ``manifest.jsonl`` contains every successfully
downloaded or previously cached image, and ``source_status.json`` records
which sources supported selective access during the latest run.

Install dependencies::

    python -m pip install "Pillow>=10" "remotezip>=0.12"

``--limit-per-dataset`` is a target total, not an amount added on every run.
For HaGRID it is the target for each selected gesture; override it with
``--hagrid-limit-per-gesture``.  The default still probes only ``no_gesture``.
Select useful interaction labels explicitly, for example::

    python download_svoa_images.py \
        --datasets hagrid \
        --hagrid-gestures like dislike ok little_finger thumb_index \
        --hagrid-limit-per-gesture 100 \
        --hagrid-download-annotations

Images are preserved at their source dimensions. Resizing and SVOA labelling
remain the responsibility of ``prepare_svoa_dataset.py``.
"""

from __future__ import annotations

import argparse
import csv
import errno
import hashlib
import json
import os
import random
import re
import shutil
import sqlite3
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from io import BytesIO, StringIO
from pathlib import Path
from typing import Any, Iterable

from PIL import Image, ImageOps


DEFAULT_SWIG_URL = (
    "https://swig-data-weights.s3.us-east-2.amazonaws.com/images_512.zip"
)
DEFAULT_GQA_DATASET = "wliafe/GQA200"
DEFAULT_OPENIMAGES_DATASET = "bitmind/open-images-v7"
DEFAULT_OPENIMAGES_CVDF_TRAIN_IDS = (
    "https://storage.googleapis.com/openimages/2018_04/train/"
    "train-images-boxable-with-rotation.csv"
)
DEFAULT_OPENIMAGES_CVDF_S3 = (
    "https://open-images-dataset.s3.amazonaws.com/train"
)
DEFAULT_DATASET_VIEWER_URL = "https://datasets-server.huggingface.co/rows"
DEFAULT_MUTUAL_GAZE_CSV_URL = (
    "https://raw.githubusercontent.com/"
    "google-research-datasets/Google-Open-Images-Mutual-Gaze-dataset/"
    "main/train_data.csv"
)
DEFAULT_EASYPORTRAIT_URL = (
    "https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/"
    "datasets/easyportrait/v2/train.zip"
)
DEFAULT_WIDERFACE_URL = (
    "https://huggingface.co/datasets/CUHK-CSE/wider_face/resolve/"
    "833d07e7bf3860f294242312fe95eed0561eeb17/data/WIDER_train.zip"
)
DEFAULT_HAGRID_URL_TEMPLATE = (
    "https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/"
    "datasets/hagrid_v2/hagrid_v2_zip/{gesture}.zip"
)
DEFAULT_HAGRID_ANNOTATIONS_URL = (
    "https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/"
    "datasets/hagrid_v2/annotations_with_landmarks/annotations.zip"
)
HAGRID_GESTURES = (
    "grabbing",
    "grip",
    "holy",
    "point",
    "call",
    "three3",
    "timeout",
    "xsign",
    "hand_heart",
    "hand_heart2",
    "little_finger",
    "middle_finger",
    "take_picture",
    "dislike",
    "fist",
    "four",
    "like",
    "mute",
    "ok",
    "one",
    "palm",
    "peace",
    "peace_inverted",
    "rock",
    "stop",
    "stop_inverted",
    "three",
    "three2",
    "two_up",
    "two_up_inverted",
    "three_gun",
    "thumb_index",
    "thumb_index2",
    "no_gesture",
)

DATASETS = (
    "swig",
    "gqa",
    "openimages",
    "mutual_gaze",
    "easyportrait",
    "widerface",
    "hagrid",
)

SOURCE_MODES = {
    "swig": "remote_zip",
    "gqa": "individual",
    "openimages": "individual",
    "mutual_gaze": "individual",
    "easyportrait": "remote_zip",
    "widerface": "remote_zip",
    "hagrid": "remote_zip",
}

MANUAL_SOURCE_NOTES = {
    "swig": "Copy SWiG image files here if the official remote ZIP is unavailable.",
    "gqa": "Copy ordinary GQA scene images here if Dataset Viewer is unavailable.",
    "openimages": "Copy selected Open Images JPG/PNG files here.",
    "mutual_gaze": (
        "Copy full Open Images frames containing two visible people here; "
        "do not crop the faces separately."
    ),
    "easyportrait": (
        "Copy selected EasyPortrait RGB images here. Do not copy segmentation "
        "masks. Prefer the official train split."
    ),
    "widerface": (
        "Copy selected WIDER FACE images here. Prefer scenes with 1-4 "
        "sufficiently large faces and avoid dense crowds."
    ),
    "hagrid": (
        "Copy selected HaGRIDv2 RGB images here. Preserve the official class "
        "directory or image identifier so annotations can be matched later."
    ),
}

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def stable_name(dataset: str, image_id: str) -> str:
    readable = re.sub(r"[^A-Za-z0-9._-]+", "_", image_id).strip("._-")[:80]
    readable = readable or "image"
    suffix = hashlib.sha256(f"{dataset}\0{image_id}".encode()).hexdigest()[:12]
    return f"{readable}-{suffix}.jpg"


def image_id_from_url(index: Any, url: str) -> str:
    if index is not None and str(index).strip():
        return str(index).strip()
    return hashlib.sha256(url.encode()).hexdigest()[:24]


def dataset_seed(seed: int, dataset: str) -> int:
    digest = hashlib.sha256(dataset.encode("utf-8")).digest()
    return seed ^ int.from_bytes(digest[:4], "big")


@dataclass(frozen=True)
class DownloadedImage:
    dataset: str
    image_id: str
    source_ref: str
    local_path: Path
    width: int
    height: int


@dataclass(frozen=True)
class SourceStatus:
    dataset: str
    mode: str
    status: str
    downloaded: int
    target: int
    directory: str
    detail: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "mode": self.mode,
            "status": self.status,
            "downloaded": self.downloaded,
            "target": self.target,
            "directory": self.directory,
            "detail": self.detail,
        }


class StateDB:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA synchronous=FULL")
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS downloads (
                dataset TEXT NOT NULL,
                image_id TEXT NOT NULL,
                source_ref TEXT NOT NULL,
                local_path TEXT,
                width INTEGER,
                height INTEGER,
                status TEXT NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0,
                last_error TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY(dataset, image_id)
            );

            CREATE INDEX IF NOT EXISTS idx_downloads_dataset_status
                ON downloads(dataset, status);

            CREATE TABLE IF NOT EXISTS metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            """
        )

    def close(self) -> None:
        self.connection.close()

    def success_count(self, dataset: str) -> int:
        row = self.connection.execute(
            "SELECT COUNT(*) AS count FROM downloads "
            "WHERE dataset = ? AND status = 'done'",
            (dataset,),
        ).fetchone()
        return int(row["count"])

    def successful_ids(self, dataset: str) -> set[str]:
        rows = self.connection.execute(
            "SELECT image_id FROM downloads "
            "WHERE dataset = ? AND status = 'done'",
            (dataset,),
        )
        return {str(row["image_id"]) for row in rows}

    def successful_paths(self, dataset: str) -> set[Path]:
        rows = self.connection.execute(
            "SELECT local_path FROM downloads "
            "WHERE dataset = ? AND status = 'done' AND local_path IS NOT NULL",
            (dataset,),
        )
        return {Path(str(row["local_path"])).resolve() for row in rows}

    def assert_existing_files(self, dataset: str, output_dir: Path | None = None) -> None:
        """Reject stale or external paths in copied download databases."""
        expected_dir = (output_dir / dataset).resolve() if output_dir else None
        rows = self.connection.execute(
            "SELECT image_id, local_path FROM downloads "
            "WHERE dataset=? AND status='done'", (dataset,)
        )
        for row in rows:
            path = Path(str(row["local_path"] or ""))
            if not path.is_file() or (
                expected_dir is not None
                and not path.resolve().is_relative_to(expected_dir)
            ):
                raise RuntimeError(
                    f"{dataset}: downloaded image has a missing/stale SQLite "
                    f"path for {row['image_id']}: {path}. "
                    "Run scripts/migrate_legacy_dataset.py before download."
                )

    def failed_count(self, dataset: str) -> int:
        row = self.connection.execute(
            "SELECT COUNT(*) AS count FROM downloads "
            "WHERE dataset = ? AND status = 'failed'",
            (dataset,),
        ).fetchone()
        return int(row["count"])

    def get_offset(self, dataset: str) -> int:
        row = self.connection.execute(
            "SELECT value FROM metadata WHERE key = ?",
            (f"{dataset}.next_offset",),
        ).fetchone()
        return int(row["value"]) if row else 0

    def set_offset(self, dataset: str, value: int) -> None:
        self.connection.execute(
            "INSERT INTO metadata(key, value) VALUES(?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value "
            "WHERE CAST(excluded.value AS INTEGER) > CAST(metadata.value AS INTEGER)",
            (f"{dataset}.next_offset", str(value)),
        )
        self.connection.commit()

    def record_success(self, item: DownloadedImage) -> None:
        now = utc_now()
        self.connection.execute(
            """
            INSERT INTO downloads(
                dataset, image_id, source_ref, local_path, width, height,
                status, attempts, last_error, created_at, updated_at
            ) VALUES(?, ?, ?, ?, ?, ?, 'done', 1, NULL, ?, ?)
            ON CONFLICT(dataset, image_id) DO UPDATE SET
                source_ref = excluded.source_ref,
                local_path = excluded.local_path,
                width = excluded.width,
                height = excluded.height,
                status = 'done',
                attempts = downloads.attempts + 1,
                last_error = NULL,
                updated_at = excluded.updated_at
            """,
            (
                item.dataset,
                item.image_id,
                item.source_ref,
                str(item.local_path.resolve()),
                item.width,
                item.height,
                now,
                now,
            ),
        )
        self.connection.commit()

    def record_failure(
        self, dataset: str, image_id: str, source_ref: str, error: Exception
    ) -> None:
        now = utc_now()
        message = f"{type(error).__name__}: {error}"[:2000]
        self.connection.execute(
            """
            INSERT INTO downloads(
                dataset, image_id, source_ref, status, attempts, last_error,
                created_at, updated_at
            ) VALUES(?, ?, ?, 'failed', 1, ?, ?, ?)
            ON CONFLICT(dataset, image_id) DO UPDATE SET
                source_ref = excluded.source_ref,
                status = 'failed',
                attempts = downloads.attempts + 1,
                last_error = excluded.last_error,
                updated_at = excluded.updated_at
            """,
            (dataset, image_id, source_ref, message, now, now),
        )
        self.connection.commit()

    def export_manifest(self, path: Path) -> None:
        rows = self.connection.execute(
            """
            SELECT dataset, image_id, source_ref, local_path, width, height
            FROM downloads
            WHERE status = 'done'
            ORDER BY dataset, image_id
            """
        )
        temporary = path.with_suffix(path.suffix + ".tmp")
        path.parent.mkdir(parents=True, exist_ok=True)
        with temporary.open("w", encoding="utf-8") as stream:
            for row in rows:
                local_path = Path(str(row["local_path"]))
                if not local_path.is_file():
                    continue
                record = {
                    "dataset": row["dataset"],
                    "image_id": row["image_id"],
                    "image": str(local_path.resolve()),
                    "source_ref": row["source_ref"],
                    "width": row["width"],
                    "height": row["height"],
                }
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)


def save_image(
    image: Image.Image,
    dataset: str,
    image_id: str,
    source_ref: str,
    output_dir: Path,
) -> DownloadedImage:
    """Validate and store an image without changing its dimensions."""
    image = ImageOps.exif_transpose(image)
    image.load()
    width, height = image.size
    if width < 1 or height < 1:
        raise ValueError(f"invalid image dimensions: {width}x{height}")
    if image.mode != "RGB":
        image = image.convert("RGB")

    destination_dir = output_dir / dataset
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / stable_name(dataset, image_id)
    temporary = destination.with_suffix(destination.suffix + ".part")
    image.save(temporary, format="JPEG", quality=95, subsampling=0)
    temporary.replace(destination)
    return DownloadedImage(
        dataset=dataset,
        image_id=image_id,
        source_ref=source_ref,
        local_path=destination,
        width=width,
        height=height,
    )


def request_headers(accept: str, url: str = "") -> dict[str, str]:
    headers = {
        "Accept": accept,
        "User-Agent": "svoa-dataset-builder/3.0",
    }
    # Never send Hugging Face tokens to Flickr, public S3 or other hosts.
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    hf_host = host in {"huggingface.co", "hf.co"} or host.endswith(
        (".huggingface.co", ".hf.co")
    )
    token = os.environ.get("HF_TOKEN", "").strip()
    if token and hf_host:
        headers["Authorization"] = f"Bearer {token}"
    return headers


class ImageHTTPError(RuntimeError):
    """Image URL returned a non-rate-limit HTTP status, with a known code."""

    def __init__(self, status_code: int, url: str):
        self.status_code = status_code
        self.url = url
        super().__init__(f"HTTP {status_code} while downloading image")


class ImageLocationsUnavailable(RuntimeError):
    """All candidate locations returned permanent HTTP 404/410."""


class RateLimitedError(RuntimeError):
    """A remote image host has returned HTTP 429; this image is not missing."""

    def __init__(self, url: str, retry_after: str | None = None):
        self.url = url
        self.retry_after = retry_after
        hint = f" (Retry-After: {retry_after})" if retry_after else ""
        super().__init__(f"HTTP 429 Too Many Requests for {url}{hint}")


def retry_delay(attempt: int) -> float:
    return min(8.0, 2.0**attempt)


def fetch_bytes(
    url: str,
    timeout: float,
    maximum: int,
    accept: str,
    attempts: int = 5,
) -> bytes:
    for attempt in range(attempts):
        request = urllib.request.Request(url, headers=request_headers(accept, url))
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = response.read(maximum + 1)
            if len(payload) > maximum:
                raise ValueError(f"response exceeds the {maximum}-byte safety limit")
            return payload
        except urllib.error.HTTPError as exc:
            retryable = exc.code == 429 or 500 <= exc.code <= 599
            if retryable and attempt + 1 < attempts:
                time.sleep(retry_delay(attempt))
                continue
            try:
                detail = exc.read(2000).decode("utf-8", errors="replace").strip()
            except Exception:
                detail = ""
            suffix = f": {detail}" if detail else ""
            raise RuntimeError(f"HTTP {exc.code} for {url}{suffix}") from exc
        except urllib.error.URLError as exc:
            if attempt + 1 < attempts:
                time.sleep(retry_delay(attempt))
                continue
            raise RuntimeError(f"cannot access {url}: {exc.reason}") from exc
    raise RuntimeError(f"cannot access {url} after {attempts} attempts")


def fetch_json(url: str, timeout: float) -> dict[str, Any]:
    payload = fetch_bytes(
        url,
        timeout=timeout,
        maximum=10 * 1024 * 1024,
        accept="application/json",
    )
    try:
        result = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise RuntimeError("server returned invalid JSON") from exc
    if not isinstance(result, dict):
        raise RuntimeError("server returned an unexpected JSON response")
    return result


def dataset_viewer_rows(
    api_url: str,
    dataset_name: str,
    split: str,
    offset: int,
    length: int,
    timeout: float,
) -> list[dict[str, Any]]:
    query = urllib.parse.urlencode(
        {
            "dataset": dataset_name,
            "config": "default",
            "split": split,
            "offset": offset,
            "length": max(1, min(100, length)),
        }
    )
    result = fetch_json(f"{api_url}?{query}", timeout)
    rows = result.get("rows")
    if not isinstance(rows, list):
        error = result.get("error") or result.get("message") or "missing rows"
        raise RuntimeError(f"Dataset Viewer error for {dataset_name}: {error}")
    return [item for item in rows if isinstance(item, dict)]


def fetch_remote_image(url: str, timeout: float, attempts: int = 3) -> Image.Image:
    maximum = 50 * 1024 * 1024
    for attempt in range(attempts):
        request = urllib.request.Request(url, headers=request_headers("image/*", url))
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                content_type = response.headers.get_content_type().lower()
                if content_type.startswith("text/") or content_type in {
                    "application/json",
                    "application/xml",
                    "text/xml",
                }:
                    raise ValueError(
                        f"URL returned {content_type!r}, not binary image data"
                    )
                payload = response.read(maximum + 1)
            if len(payload) > maximum:
                raise ValueError("image exceeds the 50 MiB safety limit")
            return Image.open(BytesIO(payload))
        except urllib.error.HTTPError as exc:
            retryable = exc.code == 429 or 500 <= exc.code <= 599
            if retryable and attempt + 1 < attempts:
                time.sleep(retry_delay(attempt))
                continue
            if exc.code == 429:
                raise RateLimitedError(
                    url, exc.headers.get("Retry-After") if exc.headers else None
                ) from exc
            raise ImageHTTPError(exc.code, url) from exc
        except urllib.error.URLError as exc:
            if attempt + 1 < attempts:
                time.sleep(retry_delay(attempt))
                continue
            raise RuntimeError(f"cannot download image: {exc.reason}") from exc
    raise RuntimeError(f"cannot download image after {attempts} attempts")


def ordered_image_members(
    infos: Iterable[zipfile.ZipInfo], seed: int, block_size: int
) -> list[zipfile.ZipInfo]:
    """Visit neighboring ZIP entries together, optionally shuffle whole blocks.

    Each entry is ordered by its physical ZIP header offset, which may differ
    from the listing order. A block size of 0 disables all shuffling.
    """
    images = [
        info for info in infos
        if not info.filename.endswith("/")
        and Path(info.filename).suffix.lower() in IMAGE_SUFFIXES
    ]
    images.sort(key=lambda info: (info.header_offset, info.filename))
    if block_size <= 0:
        return images
    blocks = [
        images[index:index + block_size]
        for index in range(0, len(images), block_size)
    ]
    random.Random(seed).shuffle(blocks)
    return [info for block in blocks for info in block]


def retrying_zip_session(archive_url: str):
    """Give RemoteZip HTTP retries for 429, 5xx and transient connections."""
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    policy = Retry(
        total=4,
        connect=4,
        read=4,
        status=4,
        backoff_factor=1.0,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET", "HEAD"}),
        respect_retry_after_header=True,
    )
    session = requests.Session()
    session.headers.update(request_headers("application/zip", archive_url))
    adapter = HTTPAdapter(max_retries=policy, pool_connections=1, pool_maxsize=2)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def retryable_zip_error(exc: Exception) -> bool:
    """Avoid repeatedly requesting bad images and permanently missing URLs."""
    if isinstance(exc, (ValueError, Image.UnidentifiedImageError)):
        return False
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    if status is not None:
        return status in (408, 429) or 500 <= status <= 599
    description = str(exc).lower()
    if any(token in description for token in (
        "range not supported", "range requests", "http 403", "http 404",
        "403 client error", "404 client error",
    )):
        return False
    return True


def open_remote_archive(
    archive_url: str, timeout: float, attempts: int = 3
):
    """Return a RemoteZip and its owning HTTP session; retry initial probes."""
    try:
        from remotezip import RemoteZip
    except ImportError as exc:
        raise RuntimeError(
            'missing dependency: install it with remotezip>=0.12'
        ) from exc

    for attempt in range(attempts):
        session = retrying_zip_session(archive_url)
        try:
            archive = RemoteZip(
                archive_url, session=session, timeout=timeout,
                initial_buffer_size=1024 * 1024,
            )
            return archive, session
        except Exception as exc:
            session.close()
            if attempt + 1 >= attempts or not retryable_zip_error(exc):
                raise
            time.sleep(retry_delay(attempt))
    raise RuntimeError(f"cannot open ZIP archive {archive_url}")


def close_remote_archive(archive, session) -> None:
    try:
        if archive is not None:
            archive.close()
    finally:
        if session is not None:
            session.close()


def download_remote_zip(
    dataset: str,
    db: StateDB,
    output_dir: Path,
    target: int,
    seed: int,
    archive_url: str,
    max_errors: int,
    *,
    timeout: float = 60.0,
    shuffle_block_size: int = 256,
    member_retries: int = 3,
    max_consecutive_errors: int = 15,
    image_prefix: str = "",
    initial_count: int | None = None,
    known: set[str] | None = None,
) -> None:
    """Download ZIP members with bounded remote seeks and resilient retries."""
    count = db.success_count(dataset) if initial_count is None else initial_count
    if count >= target:
        print(f"{dataset}/{image_prefix}: target already reached ({target})")
        return
    if known is None:
        known = db.successful_ids(dataset)

    archive, session = open_remote_archive(archive_url, timeout)
    errors = 0
    consecutive_errors = 0
    try:
        members = ordered_image_members(
            archive.infolist(), seed, shuffle_block_size,
        )
        if not members:
            raise RuntimeError("remote ZIP contains no supported image files")
        for member in members:
            image_id = f"{image_prefix}{member.filename}"
            if image_id in known:
                continue
            source_ref = f"{archive_url}#{member.filename}"
            last_error = None

            for attempt in range(member_retries + 1):
                try:
                    with archive.open(member.filename) as source:
                        with Image.open(BytesIO(source.read())) as image:
                            item = save_image(
                                image, dataset, image_id, source_ref, output_dir
                            )
                    db.record_success(item)
                    known.add(image_id)
                    count += 1
                    consecutive_errors = 0
                    print(f"{dataset}: {count}/{target} {image_id}")
                    break
                except Exception as exc:
                    last_error = exc
                    if attempt >= member_retries or not retryable_zip_error(exc):
                        break
                    print(
                        f"{dataset}: retry {attempt + 1}/{member_retries} "
                        f"{image_id}: {exc}", file=sys.stderr,
                    )
                    time.sleep(retry_delay(attempt))
                    close_remote_archive(archive, session)
                    archive, session = None, None
                    archive, session = open_remote_archive(archive_url, timeout)

            if last_error is not None and image_id not in known:
                db.record_failure(dataset, image_id, source_ref, last_error)
                errors += 1
                consecutive_errors += 1
                print(
                    f"{dataset}: skipped {image_id}: {last_error}",
                    file=sys.stderr,
                )
                if errors >= max_errors or consecutive_errors >= max_consecutive_errors:
                    raise RuntimeError(
                        f"{dataset}: download error threshold reached "
                        f"({errors} total, {consecutive_errors} consecutive)"
                    ) from last_error

            if count >= target:
                return
    finally:
        close_remote_archive(archive, session)

    raise RuntimeError(
        f"{dataset}: archive ended before target {target}; "
        f"only {count} images are available locally"
    )

def hagrid_success_count(db: StateDB, gesture: str) -> int:
    """Return the number of downloaded HaGRID images for one gesture."""

    prefix = f"{gesture}/"
    return sum(
        image_id.startswith(prefix)
        for image_id in db.successful_ids("hagrid")
    )


def hagrid_selected_success_count(
    db: StateDB, gestures: Iterable[str]
) -> int:
    return sum(hagrid_success_count(db, gesture) for gesture in gestures)


def hagrid_archive_url(args: argparse.Namespace, gesture: str) -> str:
    """Resolve the official or explicitly supplied archive URL."""

    custom_url = getattr(args, "hagrid_url", None)
    gestures = list(getattr(args, "hagrid_gestures", []))
    if custom_url:
        if len(gestures) != 1:
            raise ValueError(
                "--hagrid-url can only be used with exactly one "
                "--hagrid-gestures value"
            )
        return str(custom_url)
    try:
        return str(args.hagrid_url_template).format(gesture=gesture)
    except (KeyError, ValueError) as exc:
        raise ValueError(
            "--hagrid-url-template must contain a valid {gesture} placeholder"
        ) from exc


def download_hagrid(
    args: argparse.Namespace,
    db: StateDB,
    output_dir: Path,
) -> None:
    """Download each HaGRID class independently; one failed class cannot stop others."""
    target = args.hagrid_limit_per_gesture or args.limit_per_dataset
    known = db.successful_ids("hagrid")
    failures: list[str] = []
    for gesture in args.hagrid_gestures:
        current = hagrid_success_count(db, gesture)
        if current >= target:
            print(f"hagrid/{gesture}: target already reached ({target})")
            continue
        archive_url = hagrid_archive_url(args, gesture)
        try:
            download_remote_zip(
                "hagrid",
                db,
                output_dir,
                target,
                dataset_seed(args.seed, f"hagrid/{gesture}"),
                archive_url,
                args.max_errors,
                timeout=args.request_timeout,
                shuffle_block_size=args.archive_shuffle_block_size,
                member_retries=args.archive_member_retries,
                max_consecutive_errors=args.max_consecutive_errors,
                image_prefix=f"{gesture}/",
                initial_count=current,
                known=known,
            )
        except Exception as exc:
            detail = f"{gesture}: {type(exc).__name__}: {exc}"
            failures.append(detail)
            print(
                f"hagrid: incomplete {detail}; continuing with next class",
                file=sys.stderr,
            )
    if failures:
        preview = "; ".join(failures[:8])
        if len(failures) > 8:
            preview += f"; ... ({len(failures)} classes affected)"
        raise RuntimeError(f"hagrid: {len(failures)} incomplete classes: {preview}")

def download_and_extract_hagrid_annotations(
    url: str,
    output_dir: Path,
    timeout: float,
) -> Path:
    """Download and safely extract the official HaGRID annotation archive."""

    target = output_dir / "hagrid_annotations"
    marker = target / "_COMPLETE"
    if marker.exists():
        print(f"hagrid annotations: already available in {target}")
        return target

    target.mkdir(parents=True, exist_ok=True)
    archive_path = output_dir / "hagrid_annotations.zip.part"
    request = urllib.request.Request(url, headers=request_headers("application/zip", url))
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            with archive_path.open("wb") as destination:
                shutil.copyfileobj(response, destination)

        with zipfile.ZipFile(archive_path) as archive:
            for member in archive.infolist():
                member_path = Path(member.filename)
                if member_path.is_absolute() or ".." in member_path.parts:
                    raise ValueError(
                        f"unsafe path in annotation archive: {member.filename}"
                    )
            archive.extractall(target)
        marker.write_text(f"source={url}\n", encoding="utf-8")
    finally:
        archive_path.unlink(missing_ok=True)

    print(f"hagrid annotations: extracted to {target}")
    return target


def download_gqa(
    db: StateDB,
    output_dir: Path,
    target: int,
    dataset_name: str,
    viewer_url: str,
    timeout: float,
    max_errors: int,
    max_consecutive_errors: int,
) -> None:
    if db.success_count("gqa") >= target:
        print(f"gqa: target already reached ({target})")
        return
    offset = scan_offset(db, "gqa")
    known = db.successful_ids("gqa")
    errors = 0
    consecutive_errors = 0
    while db.success_count("gqa") < target:
        page_length = 100
        wrappers = dataset_viewer_rows(
            viewer_url, dataset_name, "train", offset, page_length, timeout
        )
        if not wrappers:
            raise RuntimeError(
                f"gqa: Dataset Viewer ended at offset {offset} before target {target}"
            )
        for wrapper in wrappers:
            index = int(wrapper.get("row_idx", offset))
            row = wrapper.get("row")
            if not isinstance(row, dict):
                db.set_offset("gqa", index + 1)
                offset = index + 1
                continue
            image_id = str(row.get("id") or f"row-{index}")
            source_ref = f"hf://datasets/{dataset_name}/train/{image_id}"
            try:
                if image_id in known:
                    continue
                image_cell = row.get("image")
                if not isinstance(image_cell, dict):
                    raise ValueError("row has no image object")
                image_url = str(image_cell.get("src") or "").strip()
                if not image_url.startswith(("http://", "https://")):
                    raise ValueError("row has no valid image URL")
                image = fetch_remote_image(image_url, timeout)
                item = save_image(image, "gqa", image_id, source_ref, output_dir)
                db.record_success(item)
                known.add(image_id)
                consecutive_errors = 0
                print(f"gqa: {db.success_count('gqa')}/{target} {image_id}")
            except Exception as exc:
                db.record_failure("gqa", image_id, source_ref, exc)
                errors += 1
                consecutive_errors += 1
                print(f"gqa: skipped {image_id}: {exc}", file=sys.stderr)
                if errors >= max_errors or consecutive_errors >= max_consecutive_errors:
                    raise RuntimeError(
                        f"gqa: download error threshold reached "
                        f"({errors} total, {consecutive_errors} consecutive)"
                    ) from exc
            finally:
                db.set_offset("gqa", index + 1)
                offset = index + 1
            if db.success_count("gqa") >= target:
                return



def load_cvdf_train_ids(
    cache_path: Path, source_url: str, candidate_limit: int, timeout: float,
) -> Path:
    """Save only official Open Images train IDs; never download the entire metadata.

    Google's train-images-boxable-with-rotation.csv is hundreds of MB. Fetch
    just the first candidate_limit rows, then stop reading and close the HTTP
    connection. The compact line-oriented ID cache is a few MB and reusable.
    """
    if cache_path.is_file():
        with cache_path.open(encoding="utf-8") as file:
            existing = sum(1 for line in file if line.strip())
        if existing >= candidate_limit:
            return cache_path
        print(
            f"openimages CVDF: cached {existing} candidates, "
            f"expanding to {candidate_limit}", flush=True,
        )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_suffix(cache_path.suffix + ".part")
    temporary.unlink(missing_ok=True)
    request = urllib.request.Request(
        source_url, headers=request_headers("text/csv", source_url),
    )
    count = 0
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            # TextIOWrapper yields CSV records without buffering the full
            # 600+ MB upstream metadata CSV in memory or on disk.
            import io
            reader = csv.DictReader(
                io.TextIOWrapper(response, encoding="utf-8-sig", newline="")
            )
            if "ImageID" not in (reader.fieldnames or []):
                raise ValueError(
                    "official Open Images metadata has no ImageID column"
                )
            with temporary.open("w", encoding="ascii", newline="\n") as out:
                for record in reader:
                    image_id = str(record.get("ImageID", "")).strip().lower()
                    if not re.fullmatch(r"[a-f0-9]{16}", image_id):
                        continue
                    out.write(image_id + "\n")
                    count += 1
                    if count % 25000 == 0:
                        print(
                            f"openimages CVDF: {count} official IDs indexed",
                            flush=True,
                        )
                    if count >= candidate_limit:
                        break
        if not count:
            raise RuntimeError("no valid official Open Images train IDs found")
        temporary.replace(cache_path)
    finally:
        temporary.unlink(missing_ok=True)
    print(
        f"openimages CVDF: cached {count} official image IDs in {cache_path}",
        flush=True,
    )
    return cache_path


def download_openimages_cvdf(
    db: StateDB, output_dir: Path, target: int, metadata_url: str,
    s3_url: str, timeout: float, candidate_limit: int,
    max_errors: int, max_consecutive_errors: int,
) -> None:
    """Download only needed images from CVDF by their real Open Images IDs.

    CVDF and legacy bitmind rows share the dataset quota, but use separate ID
    namespaces (train/<16-hex> vs numeric) and separate resume offsets.
    """
    total = db.success_count("openimages")
    if total >= target:
        print(f"openimages: target already reached ({target})")
        return
    cache = load_cvdf_train_ids(
        output_dir / "_cache" / "openimages_cvdf_train_ids.txt",
        metadata_url, candidate_limit, timeout,
    )
    offset_key = "openimages_cvdf"
    offset = db.get_offset(offset_key)
    known = db.successful_ids("openimages")
    errors = 0
    consecutive_errors = 0
    visited = 0
    with cache.open("r", encoding="ascii") as file:
        for index, raw in enumerate(file):
            if index < offset:
                continue
            image_id = raw.strip()
            if not re.fullmatch(r"[a-f0-9]{16}", image_id):
                raise RuntimeError(
                    f"invalid official Open Images ID at cache line {index + 1}"
                )
            key = f"train/{image_id}"
            url = f"{s3_url.rstrip('/')}/{image_id}.jpg"
            advance = True
            try:
                if key in known:
                    continue
                image = fetch_remote_image(url, timeout)
                item = save_image(image, "openimages", key, url, output_dir)
                db.record_success(item)
                known.add(key)
                consecutive_errors = 0
                print(f"openimages (CVDF): {db.success_count('openimages')}/{target} {key}")
            except RateLimitedError as exc:
                advance = False
                raise RuntimeError(
                    f"openimages CVDF: HTTP 429 at image {key}; "
                    "paused without losing progress. Retry later. "
                    f"{exc}"
                ) from exc
            except ImageHTTPError as exc:
                if exc.status_code in {404, 410}:
                    db.record_failure("openimages", key, url, exc)
                    if index < offset + 3 or index % 100 == 0:
                        print(
                            f"openimages CVDF: unavailable {key}: HTTP {exc.status_code}",
                            file=sys.stderr,
                        )
                    consecutive_errors = 0
                else:
                    # Do not silently skip a transient S3 failure; next run
                    # retries this exact ID, rather than moving to the next.
                    advance = False
                    raise RuntimeError(
                        f"openimages CVDF: interrupted at {key}: {exc}"
                    ) from exc
            except (OSError, RuntimeError, ValueError) as exc:
                # Any unknown download/decode problem must remain retryable.
                advance = False
                raise RuntimeError(
                    f"openimages CVDF: interrupted at {key}: {exc}"
                ) from exc
            finally:
                if advance:
                    db.set_offset(offset_key, index + 1)
            visited += 1
            if db.success_count("openimages") >= target:
                return
    raise RuntimeError(
        f"openimages CVDF: cached {visited} candidates exhausted; "
        f"{db.success_count('openimages')}/{target} images. "
        "Increase --openimages-cvdf-candidate-limit and retry."
    )


def download_openimages(
    db: StateDB,
    output_dir: Path,
    target: int,
    dataset_name: str,
    viewer_url: str,
    timeout: float,
    max_errors: int,
    max_consecutive_errors: int,
) -> None:
    if db.success_count("openimages") >= target:
        print(f"openimages: target already reached ({target})")
        return
    offset, dead_ids = scan_openimages_offset(db)
    known = db.successful_ids("openimages")
    transient_errors = 0
    consecutive_transient_errors = 0
    permanently_unavailable = 0
    while db.success_count("openimages") < target:
        wrappers = dataset_viewer_rows(
            viewer_url, dataset_name, "train", offset, 100, timeout
        )
        if not wrappers:
            raise RuntimeError(
                f"openimages: Dataset Viewer ended at offset {offset} before target {target}"
            )
        for wrapper in wrappers:
            index = int(wrapper.get("row_idx", offset))
            row = wrapper.get("row")
            if not isinstance(row, dict):
                db.set_offset("openimages", index + 1)
                offset = index + 1
                continue
            url = str(row.get("url") or "").strip()
            image_id = image_id_from_url(row.get("index"), url)
            advance_offset = True
            try:
                if image_id in known or image_id in dead_ids:
                    continue
                if not url.startswith(("http://", "https://")):
                    raise ValueError("row has no valid image URL")
                image = fetch_remote_image(url, timeout)
                item = save_image(image, "openimages", image_id, url, output_dir)
                db.record_success(item)
                known.add(image_id)
                consecutive_transient_errors = 0
                print(
                    f"openimages: {db.success_count('openimages')}/{target} {image_id}"
                )
            except RateLimitedError as exc:
                # A 429 is a temporary host-wide throttle, not a bad image.
                # Preserve the exact CSV offset and stop the request burst.
                advance_offset = False
                host = urllib.parse.urlsplit(exc.url).hostname or "remote host"
                raise RuntimeError(
                    f"openimages: {host} returned HTTP 429 at row {index}; "
                    "paused without skipping this row. Retry later. "
                    f"{exc}"
                ) from exc
            except ImageHTTPError as exc:
                if exc.status_code in {404, 410}:
                    db.record_failure("openimages", image_id, url, exc)
                    dead_ids.add(image_id)
                    permanently_unavailable += 1
                    # A dead individual URL is not an unavailable data source.
                    # Do not let a run of broken Flickr links stop the scan.
                    consecutive_transient_errors = 0
                    if permanently_unavailable <= 3 or permanently_unavailable % 100 == 0:
                        print(
                            f"openimages: unavailable source URLs: "
                            f"{permanently_unavailable} (last {image_id}: "
                            f"HTTP {exc.status_code})",
                            file=sys.stderr,
                        )
                else:
                    db.record_failure("openimages", image_id, url, exc)
                    transient_errors += 1
                    consecutive_transient_errors += 1
            except Exception as exc:
                db.record_failure("openimages", image_id, url or "missing-url", exc)
                transient_errors += 1
                consecutive_transient_errors += 1
            finally:
                if advance_offset:
                    db.set_offset("openimages", index + 1)
                    offset = index + 1
            if (transient_errors >= max_errors or
                    consecutive_transient_errors >= max_consecutive_errors):
                raise RuntimeError(
                    f"openimages: transient download error threshold reached "
                    f"({transient_errors} total, "
                    f"{consecutive_transient_errors} consecutive); "
                    f"{permanently_unavailable} dead 404/410 URLs skipped"
                )
            if db.success_count("openimages") >= target:
                return


def scan_offset(db: StateDB, dataset: str) -> int:
    """Rescan historical failures while preserving the high-water mark."""
    cursor = db.get_offset(dataset)
    if db.failed_count(dataset) > 0 and cursor > 0:
        print(
            f"{dataset}: retrying historical failed rows from offset 0 "
            f"(cached high-water mark {cursor})"
        )
        return 0
    return cursor


def openimages_permanent_url_error(last_error: str | None) -> bool:
    """404/410 describe dead source URLs, not an entire missing image class."""
    return bool(re.search(r"\bHTTP (?:404|410)\b", last_error or ""))


def scan_openimages_offset(db: StateDB) -> tuple[int, set[str]]:
    """Resume after last good offset, retrying *only* transient past failures.

    The default bitmind Open Images source uses monotonically increasing
    integer row indices as image IDs. Already-known 404/410 URLs are skipped
    during any rescan rather than repeatedly re-requested on every launch.
    """
    offset = db.get_offset("openimages")
    dead_ids: set[str] = set()
    retry_positions: list[int] = []
    for row in db.connection.execute(
        "SELECT image_id,last_error FROM downloads "
        "WHERE dataset='openimages' AND status='failed'"
    ):
        image_id = str(row["image_id"])
        if openimages_permanent_url_error(row["last_error"]):
            dead_ids.add(image_id)
            continue
        if image_id.isdecimal():
            retry_positions.append(int(image_id))
        else:
            # Unknown alternate source ID: conservative full rescan.
            retry_positions.append(0)
    if retry_positions:
        offset = min(offset, min(retry_positions))
        print(f"openimages: resuming from transient failure at offset {offset}")
    elif dead_ids:
        print(
            f"openimages: skipping {len(dead_ids)} known 404/410 URLs; "
            f"resuming from offset {offset}"
        )
    return offset, dead_ids

def get_case_insensitive(row: dict[str, str], *names: str) -> str:
    normalized = {key.strip().lower(): value for key, value in row.items() if key}
    for name in names:
        value = normalized.get(name.lower())
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def mutual_gaze_image_urls(
    image_id: str, preview_url: str, *, include_flickr: bool = True
) -> list[str]:
    """Return official CVDF endpoints; use Flickr only when explicitly enabled."""
    encoded_id = urllib.parse.quote(image_id, safe="")
    candidates = [
        f"https://open-images-dataset.s3.amazonaws.com/train/{encoded_id}.jpg",
        f"https://open-images-dataset.s3.amazonaws.com/validation/{encoded_id}.jpg",
        f"https://open-images-dataset.s3.amazonaws.com/test/{encoded_id}.jpg",
    ]
    if include_flickr and preview_url.startswith(("http://", "https://")):
        candidates.append(preview_url)
    # Preserve priority while avoiding a duplicate preview URL.
    return list(dict.fromkeys(candidates))


def fetch_first_available_image(
    urls: list[str], timeout: float, preview_url: str = ""
) -> tuple[Image.Image, str]:
    errors: list[str] = []
    unavailable = 0
    rate_limited: RateLimitedError | None = None
    for url in urls:
        try:
            # Never keep retrying a Flickr preview that returned HTTP 429.
            attempts = 1 if url == preview_url else 3
            return fetch_remote_image(url, timeout, attempts=attempts), url
        except RateLimitedError as exc:
            rate_limited = exc
            errors.append(f"{url}: {exc}")
        except ImageHTTPError as exc:
            if exc.status_code in {404, 410}:
                unavailable += 1
            errors.append(f"{url}: {exc}")
        except Exception as exc:
            errors.append(f"{url}: {exc}")
    if rate_limited is not None:
        # A rate-limited host is not evidence that the image is unavailable.
        # Let the caller save its current offset and stop the request burst.
        raise rate_limited
    summary = "; ".join(errors)
    if len(summary) > 1800:
        summary = summary[:1800] + "..."
    if urls and unavailable == len(urls):
        raise ImageLocationsUnavailable(f"all image locations 404/410: {summary}")
    raise RuntimeError(f"all image locations failed: {summary}")


def load_mutual_gaze_rows(
    csv_url: str, cache_path: Path, timeout: float
) -> list[dict[str, str]]:
    if cache_path.is_file():
        payload = cache_path.read_bytes()
    else:
        payload = fetch_bytes(
            csv_url,
            timeout=timeout,
            maximum=25 * 1024 * 1024,
            accept="text/csv,*/*;q=0.8",
        )
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = cache_path.with_suffix(cache_path.suffix + ".part")
        temporary.write_bytes(payload)
        temporary.replace(cache_path)
    text = payload.decode("utf-8-sig")
    return [dict(row) for row in csv.DictReader(StringIO(text))]



def reuse_local_openimages_for_mutual_gaze(
    db: StateDB, output_dir: Path, rows: list[dict[str, str]],
) -> int:
    """Hard-link identical Open Images photos by official ImageID, without GB copies.

    This pass checks the *entire* Mutual Gaze CSV, not only rows after the
    high-water cursor. It can recover previous missing IDs using the user's
    already downloaded Open Images CVDF files. The annotation remains under
    mutual_gaze; only the underlying photograph is reused.
    """
    dataset = "mutual_gaze"
    openimages_root = (output_dir / "openimages").resolve()
    available: dict[str, tuple[Path, int, int, str]] = {}
    for entry in db.connection.execute(
        "SELECT image_id, local_path, width, height, source_ref "
        "FROM downloads WHERE dataset='openimages' AND status='done'"
    ):
        identifier = str(entry["image_id"])
        if not re.fullmatch(r"(?:train|validation|test)/[a-fA-F0-9]{16}", identifier):
            continue
        path = Path(str(entry["local_path"] or "")).resolve()
        if not path.is_file() or not path.is_relative_to(openimages_root):
            continue
        available[identifier.split("/", 1)[1].lower()] = (
            path, int(entry["width"]), int(entry["height"]), identifier,
        )

    if not available:
        return 0
    existing = db.successful_ids(dataset)
    dest_dir = output_dir / dataset
    linked = 0
    for record in rows:
        image_id = get_case_insensitive(record, "ImageID", "image_id").strip()
        if image_id in existing or image_id.lower() not in available:
            continue
        original, width, height, original_id = available[image_id.lower()]
        destination = dest_dir / stable_name(dataset, image_id)
        dest_dir.mkdir(parents=True, exist_ok=True)
        if destination.is_symlink():
            raise RuntimeError(
                f"mutual_gaze: refusing to replace unexpected symlink {destination}"
            )
        if destination.exists():
            if not os.path.samefile(original, destination):
                raise RuntimeError(
                    f"mutual_gaze: managed image path conflict at {destination}"
                )
        else:
            try:
                os.link(original, destination)
            except OSError as exc:
                if exc.errno != errno.EXDEV:
                    raise
                # A cross-device mount cannot hard-link: copy only one image
                # at a time, never an entire dataset.
                temporary = destination.with_suffix(".jpg.part")
                try:
                    shutil.copy2(original, temporary)
                    os.replace(temporary, destination)
                finally:
                    temporary.unlink(missing_ok=True)
        db.record_success(DownloadedImage(
            dataset=dataset,
            image_id=image_id,
            source_ref=f"local-openimages://{original_id}",
            local_path=destination, width=width, height=height,
        ))
        existing.add(image_id)
        linked += 1
    if linked:
        print(
            f"mutual_gaze: reused {linked} existing Open Images photos "
            "via hard links where possible (no repeat downloads)",
            flush=True,
        )
    return linked


def download_mutual_gaze(
    db: StateDB,
    output_dir: Path,
    target: int,
    csv_url: str,
    timeout: float,
    max_errors: int,
    max_consecutive_errors: int,
    retry_failed: bool = False,
    source: str = "cvdf-flickr",
) -> None:
    dataset = "mutual_gaze"
    if db.success_count(dataset) >= target:
        print(f"{dataset}: target already reached ({target})")
        return
    rows = load_mutual_gaze_rows(
        csv_url, output_dir / "_cache" / "mutual_gaze_train.csv", timeout
    )
    if not rows:
        raise RuntimeError("mutual_gaze: CSV contains no rows")
    reuse_local_openimages_for_mutual_gaze(db, output_dir, rows)
    if db.success_count(dataset) >= target:
        return

    if retry_failed:
        offset = scan_offset(db, dataset)
    else:
        offset = db.get_offset(dataset)
        old_failures = db.failed_count(dataset)
        if old_failures and offset:
            print(
                f"mutual_gaze: continuing at saved CSV offset {offset}; "
                f"{old_failures} historical failed IDs remain in SQLite "
                "(not automatically retried, to avoid looping on Flickr 429). "
                "Use --mutual-gaze-retry-failed only for an intentional rescan.",
                flush=True,
            )
    known = db.successful_ids(dataset)
    errors = 0
    consecutive_errors = 0
    cvdf_unavailable = 0
    while offset < len(rows) and db.success_count(dataset) < target:
        row = rows[offset]
        image_id = get_case_insensitive(row, "ImageID", "image_id") or f"row-{offset}"
        preview_url = get_case_insensitive(row, "ImageUrl", "image_url", "url")
        source_ref = f"openimages://{image_id}"
        advance_offset = True
        try:
            if image_id in known:
                continue
            image, source_ref = fetch_first_available_image(
                mutual_gaze_image_urls(
                    image_id, preview_url, include_flickr=(source == "cvdf-flickr")
                ),
                timeout,
                preview_url=preview_url if source == "cvdf-flickr" else "",
            )
            item = save_image(image, dataset, image_id, source_ref, output_dir)
            db.record_success(item)
            known.add(image_id)
            consecutive_errors = 0
            print(f"{dataset}: {db.success_count(dataset)}/{target} {image_id}")
        except RateLimitedError as exc:
            # Do not mark the image as permanently failed and do not advance
            # the cursor. A later invocation can retry this exact CSV record.
            advance_offset = False
            host = urllib.parse.urlsplit(exc.url).hostname or "remote host"
            raise RuntimeError(
                f"mutual_gaze: {host} returned HTTP 429 at CSV offset {offset}; "
                f"paused rather than skipping more images. Retry later. {exc}"
            ) from exc
        except ImageLocationsUnavailable as exc:
            # The official CVDF only mirrors the box-annotated subset; a
            # missing ImageID is not a network failure and should not stop
            # our scan after 15 consecutive genuine 404s.
            db.record_failure(dataset, image_id, source_ref, exc)
            cvdf_unavailable += 1
            consecutive_errors = 0
            if cvdf_unavailable <= 3 or cvdf_unavailable % 100 == 0:
                print(
                    f"mutual_gaze: {cvdf_unavailable} CSV images absent from CVDF "
                    f"(last ID {image_id}); continuing", file=sys.stderr
                )
        except Exception as exc:
            db.record_failure(dataset, image_id, source_ref, exc)
            errors += 1
            consecutive_errors += 1
            print(f"{dataset}: skipped {image_id}: {exc}", file=sys.stderr)
            if errors >= max_errors or consecutive_errors >= max_consecutive_errors:
                raise RuntimeError(
                    f"mutual_gaze: download error threshold reached "
                    f"({errors} total, {consecutive_errors} consecutive)"
                ) from exc
        finally:
            if advance_offset:
                offset += 1
                db.set_offset(dataset, offset)

    if db.success_count(dataset) < target:
        raise RuntimeError(
            f"mutual_gaze: CSV ended before target {target}; "
            f"{db.success_count(dataset)} unique images available locally; "
            f"{cvdf_unavailable} CSV image references missing from CVDF "
            "in this run. The train CSV is not a guaranteed image mirror."
        )


def write_manual_note(dataset: str, output_dir: Path, error: str) -> Path:
    directory = output_dir / dataset
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "_PLACE_IMAGES_HERE.txt"
    source_note = MANUAL_SOURCE_NOTES[dataset]
    content = (
        f"Dataset: {dataset}\n\n"
        "Selective download did not succeed during the latest probe.\n"
        f"Reason: {error}\n\n"
        f"{source_note}\n\n"
        "Supported extensions: .jpg, .jpeg, .png, .webp, .bmp\n"
        "The preparation script may read images directly from this directory.\n"
    )
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)
    return path


def clear_manual_note(dataset: str, output_dir: Path) -> None:
    path = output_dir / dataset / "_PLACE_IMAGES_HERE.txt"
    if path.is_file():
        path.unlink()


def register_manual_images(dataset: str, output_dir: Path, db: StateDB) -> int:
    """Add user-supplied images from a dataset folder to the shared manifest."""
    directory = output_dir / dataset
    known_paths = db.successful_paths(dataset)
    registered = 0
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        resolved = path.resolve()
        if resolved in known_paths:
            continue
        # A file named by stable_name() belongs to a previous downloader.
        # Never silently invent a manual: ID for it: that would count it
        # as another image and allow the same original to be downloaded twice.
        if re.fullmatch(r".+-[0-9a-f]{12}\.jpg", path.name):
            raise RuntimeError(
                f"{dataset}: unregistered managed image {path}. "
                "Restore/migrate download_state.sqlite3 or manifest.jsonl "
                "with scripts/migrate_legacy_dataset.py before downloading."
            )
        relative = path.relative_to(directory).as_posix()
        image_id = f"manual:{relative}"
        if dataset == "hagrid":
            class_name = relative.split("/", 1)[0]
            if class_name in HAGRID_GESTURES:
                image_id = f"{class_name}/manual:{relative}"
        try:
            with Image.open(path) as image:
                image = ImageOps.exif_transpose(image)
                image.load()
                width, height = image.size
            if width < 1 or height < 1:
                raise ValueError(f"invalid image dimensions: {width}x{height}")
            db.record_success(
                DownloadedImage(
                    dataset=dataset,
                    image_id=image_id,
                    source_ref=f"manual://{dataset}/{relative}",
                    local_path=resolved,
                    width=width,
                    height=height,
                )
            )
            known_paths.add(resolved)
            registered += 1
            print(f"{dataset}: registered manual image {relative}")
        except Exception as exc:
            db.record_failure(
                dataset,
                image_id,
                f"manual://{dataset}/{relative}",
                exc,
            )
            print(f"{dataset}: invalid manual image {relative}: {exc}", file=sys.stderr)
    return registered


def export_status(path: Path, statuses: list[SourceStatus]) -> None:
    payload = {
        "generated_at": utc_now(),
        "sources": [status.as_dict() for status in statuses],
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Probe selective access and download a resumable image sample from "
            "seven SVOA sources."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("downloaded_images"),
        help="dataset folders, manifest, report and SQLite output directory",
    )
    parser.add_argument(
        "--limit-per-dataset",
        type=int,
        default=1,
        help="target successful image count for every selected dataset",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=DATASETS,
        default=list(DATASETS),
        help="sources to probe; defaults to all seven",
    )
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--max-errors", type=int, default=1000,
        help="maximum failed images in one source/class (after retries)",
    )
    parser.add_argument(
        "--max-consecutive-errors", type=int, default=15,
        help="stop a source/class after this many consecutive failed images",
    )
    parser.add_argument(
        "--archive-member-retries", type=int, default=3,
        help="extra attempts per failed ZIP member, reconnecting between attempts",
    )
    parser.add_argument(
        "--archive-shuffle-block-size", type=int, default=256,
        help="shuffle physical ZIP blocks of N images; 0 means strictly sequential",
    )
    parser.add_argument("--request-timeout", type=float, default=60.0)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="return a non-zero exit code if any source needs manual images",
    )
    parser.add_argument(
        "--skip-archive-probes",
        action="store_true",
        help="create manual folders for remote-ZIP sources without contacting them",
    )
    parser.add_argument("--swig-url", default=DEFAULT_SWIG_URL)
    parser.add_argument("--gqa-dataset", default=DEFAULT_GQA_DATASET)
    parser.add_argument("--openimages-dataset", default=DEFAULT_OPENIMAGES_DATASET)
    parser.add_argument(
        "--openimages-source", choices=("cvdf", "bitmind"), default="cvdf",
        help="official CVDF image storage (default), or legacy BitMind/Flickr URLs",
    )
    parser.add_argument(
        "--openimages-cvdf-ids-url", default=DEFAULT_OPENIMAGES_CVDF_TRAIN_IDS,
        help="official Open Images train image metadata CSV (for CVDF)",
    )
    parser.add_argument(
        "--openimages-cvdf-s3-url", default=DEFAULT_OPENIMAGES_CVDF_S3,
        help="CVDF train images endpoint (for CVDF)",
    )
    parser.add_argument(
        "--openimages-cvdf-candidate-limit", type=int, default=250000,
        help="cache this many official image IDs (not full metadata); "
             "raise if the initial sample runs out",
    )
    parser.add_argument("--mutual-gaze-csv-url", default=DEFAULT_MUTUAL_GAZE_CSV_URL)
    parser.add_argument(
        "--mutual-gaze-source",
        choices=("cvdf", "cvdf-flickr"),
        default="cvdf",
        help="CVDF only, with local Open Images reuse (default), or CVDF plus "
             "legacy rate-limited Flickr fallback",
    )
    parser.add_argument(
        "--mutual-gaze-retry-failed", action="store_true",
        help="explicitly rescan old failed Mutual Gaze rows; normally continue "
             "from saved high-water mark to avoid revisiting old Flickr 429s",
    )
    parser.add_argument("--easyportrait-url", default=DEFAULT_EASYPORTRAIT_URL)
    parser.add_argument("--widerface-url", default=DEFAULT_WIDERFACE_URL)
    parser.add_argument(
        "--hagrid-gestures",
        nargs="+",
        choices=HAGRID_GESTURES,
        default=["no_gesture"],
        help=(
            "official HaGRID classes to sample; defaults to no_gesture. "
            "Use all 34 names explicitly only when they are really needed"
        ),
    )
    parser.add_argument(
        "--hagrid-limit-per-gesture",
        type=int,
        help="target image count for each selected HaGRID class",
    )
    parser.add_argument(
        "--hagrid-url-template",
        default=DEFAULT_HAGRID_URL_TEMPLATE,
        help="HaGRID class archive URL template containing {gesture}",
    )
    parser.add_argument(
        "--hagrid-url",
        help="custom HaGRID ZIP URL; valid only when one class is selected",
    )
    parser.add_argument(
        "--hagrid-download-annotations",
        action="store_true",
        help="also download and extract the official annotation archive",
    )
    parser.add_argument(
        "--hagrid-annotations-url",
        default=DEFAULT_HAGRID_ANNOTATIONS_URL,
    )
    parser.add_argument(
        "--dataset-viewer-url",
        default=DEFAULT_DATASET_VIEWER_URL,
        help="Hugging Face Dataset Viewer rows endpoint",
    )
    return parser


def run_dataset(
    args: argparse.Namespace,
    dataset: str,
    db: StateDB,
    output_dir: Path,
) -> None:
    target = args.limit_per_dataset
    if dataset == "hagrid":
        # Old manually registered HaGRID images may have no gesture prefix.
        # In that case the new per-gesture quotas cannot recognize them and
        # would silently download duplicate images under gesture/... IDs.
        classless = [
            image_id for image_id in db.successful_ids("hagrid")
            if not any(image_id.startswith(gesture + "/")
                       for gesture in HAGRID_GESTURES)
        ]
        if classless:
            raise RuntimeError(
                f"hagrid: {len(classless)} legacy images have no gesture "
                "prefix in their IDs (example: " + classless[0] + "). "
                "Do not resume HaGRID until original class mapping is "
                "restored in download_state.sqlite3 or manifest.jsonl."
            )
        if args.skip_archive_probes:
            raise RuntimeError("remote ZIP probe skipped by --skip-archive-probes")
        download_hagrid(args, db, output_dir)
        return
    if db.success_count(dataset) >= target:
        print(f"{dataset}: target already reached ({target})")
        return
    if dataset in {"swig", "easyportrait", "widerface"}:
        if args.skip_archive_probes:
            raise RuntimeError("remote ZIP probe skipped by --skip-archive-probes")
        archive_url = {
            "swig": args.swig_url,
            "easyportrait": args.easyportrait_url,
            "widerface": args.widerface_url,
        }[dataset]
        download_remote_zip(
            dataset,
            db,
            output_dir,
            target,
            args.seed,
            archive_url,
            args.max_errors,
            timeout=args.request_timeout,
            shuffle_block_size=args.archive_shuffle_block_size,
            member_retries=args.archive_member_retries,
            max_consecutive_errors=args.max_consecutive_errors,
        )
    elif dataset == "gqa":
        download_gqa(
            db,
            output_dir,
            target,
            args.gqa_dataset,
            args.dataset_viewer_url,
            args.request_timeout,
            args.max_errors,
            args.max_consecutive_errors,
        )
    elif dataset == "openimages":
        if args.openimages_source == "cvdf":
            download_openimages_cvdf(
                db, output_dir, target,
                args.openimages_cvdf_ids_url,
                args.openimages_cvdf_s3_url,
                args.request_timeout,
                args.openimages_cvdf_candidate_limit,
                args.max_errors, args.max_consecutive_errors,
            )
        else:
            download_openimages(
                db,
                output_dir,
                target,
                args.openimages_dataset,
                args.dataset_viewer_url,
                args.request_timeout,
                args.max_errors,
                args.max_consecutive_errors,
            )
    elif dataset == "mutual_gaze":
        download_mutual_gaze(
            db,
            output_dir,
            target,
            args.mutual_gaze_csv_url,
            args.request_timeout,
            args.max_errors,
            args.max_consecutive_errors,
            retry_failed=args.mutual_gaze_retry_failed,
            source=args.mutual_gaze_source,
        )
    else:
        raise AssertionError(f"unsupported dataset: {dataset}")


def main() -> int:
    args = build_parser().parse_args()
    if args.limit_per_dataset < 1:
        raise SystemExit("--limit-per-dataset must be at least 1")
    if (
        args.hagrid_limit_per_gesture is not None
        and args.hagrid_limit_per_gesture < 1
    ):
        raise SystemExit("--hagrid-limit-per-gesture must be at least 1")
    if args.max_errors < 1:
        raise SystemExit("--max-errors must be at least 1")
    if args.max_consecutive_errors < 1:
        raise SystemExit("--max-consecutive-errors must be at least 1")
    if args.archive_member_retries < 0:
        raise SystemExit("--archive-member-retries cannot be negative")
    if args.archive_shuffle_block_size < 0:
        raise SystemExit("--archive-shuffle-block-size cannot be negative")
    if args.request_timeout <= 0:
        raise SystemExit("--request-timeout must be positive")
    if args.openimages_cvdf_candidate_limit < 1:
        raise SystemExit("--openimages-cvdf-candidate-limit must be positive")

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    for dataset in args.datasets:
        (output_dir / dataset).mkdir(parents=True, exist_ok=True)

    db = StateDB(output_dir / "download_state.sqlite3")
    manifest = output_dir / "manifest.jsonl"
    report = output_dir / "source_status.json"
    statuses: list[SourceStatus] = []
    manual_sources: list[str] = []
    try:
        if "hagrid" in args.datasets and args.hagrid_download_annotations:
            download_and_extract_hagrid_annotations(
                args.hagrid_annotations_url,
                output_dir,
                args.request_timeout,
            )
        for dataset in args.datasets:
            db.assert_existing_files(dataset, output_dir)
            if dataset == "mutual_gaze":
                # Recover any hard link created just before a previous process
                # was interrupted, ahead of the generic unregistered-file guard.
                rows = load_mutual_gaze_rows(
                    args.mutual_gaze_csv_url,
                    output_dir / "_cache" / "mutual_gaze_train.csv",
                    args.request_timeout,
                )
                reuse_local_openimages_for_mutual_gaze(db, output_dir, rows)
            register_manual_images(dataset, output_dir, db)
            if dataset == "hagrid":
                before = hagrid_selected_success_count(
                    db, args.hagrid_gestures
                )
            else:
                before = db.success_count(dataset)
            target = args.limit_per_dataset
            if dataset == "hagrid":
                per_gesture = (
                    args.hagrid_limit_per_gesture or args.limit_per_dataset
                )
                target = per_gesture * len(args.hagrid_gestures)
            try:
                run_dataset(args, dataset, db, output_dir)
                if dataset == "hagrid":
                    after = hagrid_selected_success_count(
                        db, args.hagrid_gestures
                    )
                else:
                    after = db.success_count(dataset)
                clear_manual_note(dataset, output_dir)
                state = "cached" if before >= target else "available"
                detail = (
                    "target already existed locally"
                    if state == "cached"
                    else "selective download succeeded"
                )
            except Exception as exc:
                if dataset == "hagrid":
                    after = hagrid_selected_success_count(
                        db, args.hagrid_gestures
                    )
                else:
                    after = db.success_count(dataset)
                detail = f"{type(exc).__name__}: {exc}"
                state = "partial" if after else "failed"
                manual_sources.append(dataset)
                note = write_manual_note(dataset, output_dir, detail)
                print(f"MANUAL: {dataset}: {detail}", file=sys.stderr)
                print(f"        folder: {note.parent}", file=sys.stderr)
            finally:
                db.export_manifest(manifest)

            statuses.append(
                SourceStatus(
                    dataset=dataset,
                    mode=SOURCE_MODES[dataset],
                    status=state,
                    downloaded=after,
                    target=target,
                    directory=str((output_dir / dataset).resolve()),
                    detail=detail,
                )
            )
            export_status(report, statuses)

        print("\nSelective access report:")
        for status in statuses:
            print(
                f"- {status.dataset}: {status.status} "
                f"({status.downloaded}/{status.target}, {status.mode})"
            )
        print(f"manifest: {manifest}")
        print(f"report:   {report}")
        if manual_sources:
            print("manual folders: " + ", ".join(manual_sources))
    finally:
        db.close()

    return 1 if args.strict and manual_sources else 0


if __name__ == "__main__":
    raise SystemExit(main())
