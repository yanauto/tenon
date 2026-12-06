#!/usr/bin/env python3
"""Revision-pinned, disk-guarded, resumable HF model fetcher for Google Colab VMs."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path


def disk_free_gib(path: Path) -> float:
    usage = shutil.disk_usage(path)
    return usage.free / (1024**3)


def verify_files(dest: Path, expected: dict[str, int]) -> list[str]:
    bad: list[str] = []
    for rel, size in expected.items():
        p = dest / rel
        if not p.is_file():
            bad.append(f"missing:{rel}")
        elif p.stat().st_size != size:
            bad.append(f"size_mismatch:{rel}({p.stat().st_size}!={size})")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--max-workers", type=int, default=4)
    ap.add_argument("--min-free-gib", type=float, default=95.0)
    ap.add_argument("--attempts", type=int, default=4)
    ap.add_argument("--ignore-vision-mtp", action="store_true")
    args = ap.parse_args()

    from huggingface_hub import HfApi, snapshot_download

    dest = Path(args.dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    free_gib = disk_free_gib(dest.parent)
    if not dest.exists() and free_gib < args.min_free_gib:
        print(
            f"[fetch] ERROR: {free_gib:.1f} GiB free < min_free_gib={args.min_free_gib:.1f}",
            file=sys.stderr,
        )
        return 2

    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

    api = HfApi()
    last_err: Exception | None = None
    for attempt in range(1, args.attempts + 1):
        try:
            t0 = time.time()
            info = api.model_info(args.repo_id, revision=args.revision, files_metadata=True)
            sha = args.revision or info.sha
            expected = {s.rfilename: s.size for s in (info.siblings or []) if s.size is not None}
            total_gb = sum(expected.values()) / 1e9
            print(
                f"[fetch] attempt {attempt}/{args.attempts}: {args.repo_id}@{sha[:8]} "
                f"({len(expected)} files, {total_gb:.2f} GB, workers={args.max_workers}) -> {dest}",
                flush=True,
            )
            snapshot_download(
                repo_id=args.repo_id,
                revision=sha,
                local_dir=str(dest),
                max_workers=args.max_workers,
            )
            bad = verify_files(dest, expected)
            if bad:
                raise RuntimeError(f"Verification failed: {bad[:5]}")
            # Purge huggingface download metadata cache to reclaim transient disk overhead.
            shutil.rmtree(dest / ".cache", ignore_errors=True)
            meta = {
                "repo_id": args.repo_id,
                "revision_sha": sha,
                "files": len(expected),
                "total_gb": round(total_gb, 2),
                "elapsed_s": round(time.time() - t0, 1),
                "disk_free_gib_after": round(disk_free_gib(dest.parent), 2),
            }
            (dest / ".tenon_fetch_verified.json").write_text(
                json.dumps(meta, indent=2) + "\n", encoding="utf-8"
            )
            print(f"[fetch] OK: {json.dumps(meta)}", flush=True)
            return 0
        except Exception as exc:
            last_err = exc
            print(f"[fetch] attempt {attempt} failed: {type(exc).__name__}: {exc}", flush=True)
            time.sleep(min(30, 5 * attempt))
    print(f"[fetch] FAILED after {args.attempts} attempts: {last_err}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
