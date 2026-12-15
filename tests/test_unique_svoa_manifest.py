"""All-image deduplication must preserve original sources and paid VLM labels."""
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import svoa
from scripts.build_unique_svoa_manifest import build
from scripts.prepare_svoa_dataset import (
    StateDB, SourceItem, export_jsonl, reuse_previous_teacher_labels,
)


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def write_source_manifest(root, entries):
    download = root / "downloaded"
    download.mkdir()
    manifest = download / "manifest.jsonl"
    with manifest.open("w", encoding="utf-8") as file:
        for index, (dataset, image_id, data, dimensions) in enumerate(entries):
            image = download / dataset / f"photo{index}.jpg"
            image.parent.mkdir(parents=True, exist_ok=True)
            image.write_bytes(data)
            file.write(json.dumps({
                "dataset": dataset,
                "image_id": image_id,
                "image": str(image.resolve()),
                "source_ref": f"test://{dataset}/{image_id}",
                "width": dimensions[0],
                "height": dimensions[1],
            }) + "\n")
    return manifest


class FullManifestDedupTest(unittest.TestCase):
    def make_report(self, root, manifest):
        work = root / "work"
        report = build(
            manifest=manifest,
            output=work / "unique_manifest.jsonl",
            provenance=work / "duplicate_provenance.jsonl",
            report_path=work / "unique_manifest_report.json",
            hash_cache_path=work / "dedup_hash_cache.sqlite3",
            teacher_state_path=work / "state.sqlite3",
        )
        return report, work

    def test_exact_images_and_official_id_merge_but_keep_source_annotations(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            manifest = write_source_manifest(root, [
                ("swig", "act_100.jpg", b"identical", (40, 30)),
                ("hagrid", "like/a.jpg", b"identical", (40, 30)),
                ("openimages", "train/1234567890abcdef", b"image-one", (12, 21)),
                ("mutual_gaze", "1234567890abcdef", b"recompressed", (12, 21)),
                ("gqa", "other", b"genuinely-different", (40, 30)),
            ])
            original_text = manifest.read_text()
            report, work = self.make_report(root, manifest)
            canonical = read_jsonl(work / "unique_manifest.jsonl")
            self.assertEqual(report["input_source_records"], 5)
            self.assertEqual(report["unique_images_for_svoa"], 3)
            self.assertEqual(report["duplicate_source_records"], 2)
            self.assertEqual(report["matched_by_exact_sha256_unions"], 1)
            self.assertEqual(report["matched_by_official_openimages_id_unions"], 1)
            self.assertEqual(report["selected_canonical_by_dataset"], {
                "gqa": 1, "mutual_gaze": 1, "swig": 1,
            })
            records = {r["dataset"] + ":" + r["image_id"]: r for r in canonical}
            self.assertEqual(
                records["swig:act_100.jpg"]["duplicate_aliases"],
                ["hagrid:like/a.jpg"],
            )
            self.assertEqual(
                records["mutual_gaze:1234567890abcdef"]["duplicate_aliases"],
                ["openimages:train/1234567890abcdef"],
            )
            self.assertEqual(
                report["hagrid_source_by_class"], {"like": 1}
            )
            self.assertEqual(
                report["hagrid_canonical_by_class"], {}
            )
            self.assertEqual(len(read_jsonl(work / "duplicate_provenance.jsonl")), 2)
            self.assertEqual(manifest.read_text(), original_text)
            self.assertTrue(all(
                Path(r["image"]).is_file() for r in read_jsonl(manifest)
            ))

            # Subsequent audit reuses hash cache; same result, no content I/O.
            report2, _ = self.make_report(root, manifest)
            self.assertEqual(report2["file_bytes_hashed_this_run"], 0)
            self.assertEqual(report2["unique_images_for_svoa"], 3)
            self.assertEqual(report2["cache_hits"], 5)


    def test_conflicting_hagrid_labels_for_same_photo_are_reported(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            manifest = write_source_manifest(root, [
                ("hagrid", "like/a.jpg", b"one-photo", (24, 24)),
                ("hagrid", "dislike/b.jpg", b"one-photo", (24, 24)),
            ])
            report, _ = self.make_report(root, manifest)
            self.assertEqual(report["unique_images_for_svoa"], 1)
            self.assertEqual(report["groups_with_multiple_hagrid_gestures"], 1)
            self.assertEqual(
                report["multiple_hagrid_gestures_examples"][0]["different_gestures"],
                ["dislike", "like"],
            )

    def test_refuse_to_overwrite_original_download_manifest(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            manifest = write_source_manifest(root, [
                ("gqa", "a", b"one-photo", (10, 10)),
            ])
            original = manifest.read_bytes()
            with self.assertRaisesRegex(ValueError, "refusing to overwrite"):
                build(
                    manifest=manifest, output=manifest,
                    provenance=root / "aliases.jsonl",
                    report_path=root / "report.json",
                    hash_cache_path=root / "hashes.sqlite3",
                )
            self.assertEqual(manifest.read_bytes(), original)

    def test_similar_content_different_bytes_is_not_auto_removed(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            manifest = write_source_manifest(root, [
                ("gqa", "a", b"photo-v1", (11, 12)),
                ("easyportrait", "b", b"photo-v2", (11, 12)),
            ])
            report, _ = self.make_report(root, manifest)
            self.assertEqual(report["unique_images_for_svoa"], 2)
            self.assertEqual(report["duplicate_source_records"], 0)

    def test_duplicate_official_id_with_conflicting_dimensions_is_not_merged(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            manifest = write_source_manifest(root, [
                ("openimages", "train/1234567890abcdef", b"full", (20, 20)),
                ("mutual_gaze", "1234567890abcdef", b"crop", (10, 10)),
            ])
            report, _ = self.make_report(root, manifest)
            self.assertEqual(report["official_image_id_dimension_conflicts"], 1)
            self.assertEqual(report["unique_images_for_svoa"], 2)


class OldTeacherLabelReuseTest(unittest.TestCase):
    def test_alias_label_reuse_preserves_teacher_fields_and_correction_source(self):
        with tempfile.TemporaryDirectory() as name:
            work = Path(name)
            db = StateDB(work / "state.sqlite3")
            try:
                alias = SourceItem(
                    "openimages", "train/1234567890abcdef", "test://old", {},
                    work,
                )
                primary = SourceItem(
                    "mutual_gaze", "1234567890abcdef", "test://new",
                    {"duplicate_aliases": [alias.key]}, work,
                )
                db.register([alias, primary])
                norm = work / "cache" / "normalized" / "openimages" / "old.jpg"
                norm.parent.mkdir(parents=True)
                norm.write_bytes(b"sample")
                db.update(
                    alias.key, status="done", normalized_path=str(norm),
                    subject="person", action="look", object="person",
                    adjuncts="room", teacher_model="teacher-v1",
                    prompt_version="event_roles_v4", raw_response='{"action":"look"}',
                )
                reused = reuse_previous_teacher_labels(
                    [primary], db, "teacher-v1", "event_roles_v4",
                )
                self.assertEqual(reused, 1)
                row = db.get(primary.key)
                self.assertEqual(row["status"], "done")
                self.assertEqual(row["action"], "look")
                self.assertEqual(row["raw_response"], '{"action":"look"}')
                self.assertEqual(row["normalized_path"], str(norm))

                final = work / "unique_labelled.jsonl"
                count = export_jsonl(
                    db, final, work, "teacher-v1", active_keys={primary.key},
                )
                self.assertEqual(count, 1)
                rows = read_jsonl(final)
                self.assertEqual(rows[0]["image_id"], primary.key)
                self.assertEqual(rows[0]["image_path"],
                                 "cache/normalized/openimages/old.jpg")
                self.assertEqual(reuse_previous_teacher_labels(
                    [primary], db, "teacher-v1", "event_roles_v4",
                ), 0)
                self.assertEqual(reuse_previous_teacher_labels(
                    [primary], db, "teacher-v2", "event_roles_v4",
                ), 0)
            finally:
                db.close()

    def test_missing_normalized_label_is_not_reused(self):
        with tempfile.TemporaryDirectory() as name:
            work = Path(name)
            db = StateDB(work / "state.sqlite3")
            try:
                alias = SourceItem("openimages", "train/id", "a", {}, work)
                canonical = SourceItem(
                    "swig", "one.jpg", "b",
                    {"duplicate_aliases": [alias.key]}, work
                )
                db.register([alias, canonical])
                db.update(
                    alias.key, status="done", normalized_path=str(work / "gone.jpg"),
                    subject="person", action="look", object="none",
                    adjuncts="none", teacher_model="model", prompt_version="version"
                )
                self.assertEqual(
                    reuse_previous_teacher_labels(
                        [canonical], db, "model", "version",
                    ), 0
                )
                self.assertEqual(db.get(canonical.key)["status"], "pending")
            finally:
                db.close()

    def test_prepared_ids_that_leave_canonical_manifest_are_not_exported(self):
        with tempfile.TemporaryDirectory() as name:
            work = Path(name)
            db = StateDB(work / "state.sqlite3")
            try:
                a = SourceItem("swig", "s1.jpg", "test://a", {}, work)
                b = SourceItem("gqa", "other", "test://b", {}, work)
                db.register([a, b])
                norm = work / "normalized.jpg"
                norm.write_bytes(b"JPG")
                for item in (a, b):
                    db.update(
                        item.key, status="done", normalized_path=str(norm),
                        subject="man", action="smile", object="none",
                        adjuncts="room", teacher_model="x", prompt_version="v"
                    )
                output = work / "rows.jsonl"
                self.assertEqual(export_jsonl(
                    db, output, work, "x", {a.key}), 1)
                self.assertEqual(read_jsonl(output)[0]["image_id"], a.key)
            finally:
                db.close()


class EntrypointUniqueAllTest(unittest.TestCase):
    def test_prepare_unique_all_uses_full_manifest_and_preserved_cache(self):
        args = svoa.build_parser().parse_args(["prepare", "--unique-all"])
        self.assertTrue(args.unique_all)
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            download = root / "download"
            work = root / "work"
            download.mkdir()
            (download / "manifest.jsonl").write_text("{}\n")
            swig = download / "swig_annotations" / "SWiG_jsons"
            swig.mkdir(parents=True)
            for item in ("train.json", "dev.json", "test.json",
                         "imsitu_space.json"):
                (swig / item).write_text("{}")
            (download / "hagrid_annotations").mkdir()
            args.download_dir = download
            args.work_dir = work
            with patch.object(svoa, "run_script") as run, patch.object(
                svoa, "validate_jsonl"
            ):
                svoa.command_prepare(args, [])
            self.assertEqual(run.call_count, 4)
            self.assertEqual(run.call_args_list[0].args[0],
                             "build_unique_svoa_manifest.py")
            self.assertEqual(run.call_args_list[1].args[0],
                             "prepare_svoa_dataset.py")
            prepare_args = run.call_args_list[1].args[1]
            self.assertIn(str(work / "unique_manifest.jsonl"), list(map(str, prepare_args)))
            self.assertIn("--reuse-duplicate-labels", prepare_args)
            self.assertIn("--active-manifest-only", prepare_args)
            n = prepare_args.index("--limit-per-dataset")
            self.assertEqual(prepare_args[n + 1], "0")


if __name__ == "__main__":
    unittest.main()
