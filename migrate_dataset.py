#!/usr/bin/env python3
"""Move a legacy dataset/ folder into a separate florence2-svoa checkout.

Usage (run from anywhere):
    python /path/to/florence2-svoa/migrate_dataset.py \
        "/path/to/old/dataset" "/path/to/new/florence2-svoa"

This command moves real files, freeing the old paths immediately.
Add --dry-run to inspect what will happen without changing anything.
The old root is left intact so obsolete scripts can be reviewed/deleted later.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from scripts.migrate_legacy_dataset import (
    resolve_directories, run, transfer, transfer_tree, same_file_content,
)


def additional_assets(old_root: Path, new_root: Path) -> list[tuple[Path, Path]]:
    """Include useful legacy *data*, never replace the new repository's code."""
    moves = []
    for folder in sorted(old_root.iterdir()):
        if not folder.is_dir():
            continue
        if folder.name.startswith("florence2_svoa") and folder.name not in {
            "florence2_svoa_src",
        }:
            moves.append((folder, new_root / folder.name))
    for filename in (".env", "example.jpg"):
        original = old_root / filename
        if not original.is_file():
            continue
        target = new_root / filename
        if target.is_file() and not same_file_content(original, target):
            if filename == ".env":
                # Never overwrite the destination's working API credentials.
                target = new_root / ".env.legacy-migration"
            else:
                target = new_root / "legacy_assets" / filename
        moves.append((original, target))
    return moves


def check_extras(extras):
    for source, target in extras:
        if source.is_file():
            if target.is_file() and not same_file_content(source, target):
                raise RuntimeError(f"target file would be overwritten: {target}")
            continue
        if target.is_file():
            raise RuntimeError(f"directory/file collision: {source} -> {target}")
        for path in source.rglob("*"):
            if not path.is_file():
                continue
            destination = target / path.relative_to(source)
            if destination.exists() and not same_file_content(path, destination):
                raise RuntimeError(
                    f"conflicting model/checkpoint file: {destination}"
                )


def migrate(old_root: Path, new_root: Path, dry_run: bool = False,
            skip_work: bool = False):
    old_root = old_root.expanduser().resolve()
    new_root = new_root.expanduser().resolve()
    if not old_root.is_dir():
        raise ValueError(f"the old dataset folder does not exist: {old_root}")
    if old_root == new_root or old_root in new_root.parents or new_root in old_root.parents:
        raise ValueError(
            "old dataset and new florence2-svoa must be distinct, non-nested folders"
        )
    if not new_root.is_dir() or not (new_root / "svoa.py").is_file() or not (
        new_root / "scripts" / "download_svoa_images.py"
    ).is_file():
        raise ValueError(
            f"the destination must be the EXISTING florence2-svoa "
            f"repository root, not its dataset subfolder: {new_root}"
        )
    args = SimpleNamespace(
        from_root=old_root, to_root=new_root,
        from_download=None, to_download=None,
        from_work=None, to_work=None,
        skip_work=skip_work, method="move", apply=False,
    )
    args = resolve_directories(args)
    extra = additional_assets(old_root, new_root)
    check_extras(extra)
    print(
        f"\nOLD dataset folder: {old_root}\n"
        f"NEW GitHub repository: {new_root}\n"
        f"Images: {args.from_download} -> {args.to_download}\n"
        f"VLM cache: {args.from_work or '(not found/disabled)'} -> "
        f"{args.to_work if args.from_work else '(not moved)'}\n"
        f"Other preserved assets: {[path.name for path, _ in extra]}\n",
        flush=True,
    )
    preview = run(args)  # Mandatory consistency check before any moves.
    if dry_run:
        print("\nDRY RUN: no files were moved or deleted.", flush=True)
        return preview
    # Transfer optional model/config files while the old downloader SQLite
    # still exists. If an extra fails, the whole move remains resumable.
    for source, target in extra:
        if source.is_dir():
            transfer_tree(source, target, "move", True)
        elif source.is_file():
            transfer(source, target, "move", True)
    args.apply = True
    result = run(args)
    report = args.to_download / "migration_report.json"
    if report.is_file():
        record = json.loads(report.read_text(encoding="utf-8"))
        record["other_preserved_assets"] = [
            str(target.relative_to(new_root)) for _, target in extra
        ]
        temporary = report.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(record, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(report)
    print(
        "\nMOVE COMPLETE. New files are in florence2-svoa/. "
        "Only old scripts and any unrelated files remain in dataset/.\n"
        "Check the migration report and your model/checkpoints before "
        "deleting the old folder.",
        flush=True,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old_dataset", type=Path, help="path to old dataset/ folder")
    parser.add_argument("new_repo", type=Path, help="path to NEW florence2-svoa/ folder")
    parser.add_argument("--dry-run", action="store_true", help="validate only; move nothing")
    parser.add_argument(
        "--skip-work", action="store_true",
        help="leave old svoa_work/ in place, moving only downloaded images",
    )
    opts = parser.parse_args()
    try:
        migrate(opts.old_dataset, opts.new_repo, opts.dry_run, opts.skip_work)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"MIGRATION BLOCKED: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
