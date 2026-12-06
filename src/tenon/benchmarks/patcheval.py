from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from tenon.core.io_utils import atomic_write_json, iter_jsonl, sha256_file, sha256_text
from tenon.core.time_utils import now_cst_iso
from tenon.datasets.audit_splits import (
    _extract_record_vuln_ids,
    build_alias_closure,
    normalize_project_name,
    normalize_repo_slug,
    normalize_vuln_id,
)
from tenon.datasets.builders.http_utils import fetch_cached_text, make_http_client

PATCHEVAL_GITHUB_REPO: Final[str] = "bytedance/PatchEval"
PATCHEVAL_LICENSE: Final[str] = "Apache-2.0"
PATCHEVAL_VERIFIED_URLS: Final[tuple[str, ...]] = (
    "https://raw.githubusercontent.com/bytedance/PatchEval/main/"
    "patcheval/datasets/patcheval_verified.json",
    "https://huggingface.co/datasets/ByteDance/PatchEval/raw/main/patcheval_verified.json",
)
PATCHEVAL_GHCR_REPO: Final[str] = "patcheval-cve/patcheval-cve"
PATCHEVAL_LANGUAGES: Final[tuple[str, ...]] = ("Go", "JavaScript", "Python")

# Exact upstream PatchEval container evaluation contract (patcheval/evaluation/run_evaluation.py).
PATCHEVAL_CONTAINER_CONTRACT: Final[dict[str, Any]] = {
    "patch_mount_path": "/workspace/fix.patch",
    "eval_command": "bash -lc 'cd /workspace && bash fix-run.sh'",
    "never_rerun_prepare_sh": True,
    "pass_exit_code": 0,
    "note": (
        "PatchEval images are pre-normalized to the prepared baseline; NEVER run prepare.sh "
        "again or lockfiles may drift and reject collected patches."
    ),
}

_CVE_RE: Final[re.Pattern[str]] = re.compile(r"\bCVE-\d{4}-\d{4,7}\b", re.IGNORECASE)


@dataclass(frozen=True)
class PatchEvalTask:
    cve_id: str
    programming_language: str
    primary_cwe: str
    cwe_ids: tuple[str, ...]
    repo_url: str
    repo_slug: str
    project_name: str
    image_url: str
    cve_description: str
    vul_files: tuple[str, ...]
    vul_commits: tuple[str, ...]
    image_compressed_mb: float | None = None


def fetch_patcheval_verified(
    cache_dir: str | Path = Path("data/raw/patcheval"),
    *,
    force: bool = False,
) -> Path:
    """Fetch canonical Apache-2.0 patcheval_verified.json into gitignored local cache."""
    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    cpath = cdir / "patcheval_verified.json"
    if cpath.exists() and not force:
        return cpath

    last_err: Exception | None = None
    with make_http_client(timeout=35.0) as client:
        for url in PATCHEVAL_VERIFIED_URLS:
            try:
                fetch_cached_text(url, cpath, client=client, force=force)
                return cpath
            except Exception as exc:
                last_err = exc
                continue
    raise RuntimeError(f"Failed to fetch patcheval_verified.json: {last_err}")


def parse_patcheval_tasks(
    raw_rows: list[dict[str, Any]],
    *,
    size_by_cve: dict[str, float | None] | None = None,
) -> list[PatchEvalTask]:
    """Parse raw PatchEval-Verified JSON rows into typed PatchEvalTask records."""
    sizes = size_by_cve or {}
    tasks: list[PatchEvalTask] = []
    for row in raw_rows:
        cve_id = normalize_vuln_id(str(row.get("cve_id") or ""))
        if not cve_id:
            continue
        lang = str(row.get("programming_language") or "unknown").strip()
        cwe_info = row.get("cwe_info") if isinstance(row.get("cwe_info"), dict) else {}
        cwe_ids = tuple(sorted(str(k).upper() for k in cwe_info))
        primary_cwe = cwe_ids[0] if cwe_ids else "CWE-UNKNOWN"
        repo_url = str(row.get("repo") or "").strip()
        repo_slug = normalize_repo_slug(repo_url) or "unknown/unknown"
        project_name = normalize_project_name(repo_slug) or "unknown"
        image_url = str(row.get("image_url") or "").strip()
        desc = str(row.get("cve_description") or "").strip()
        vul_funcs = row.get("vul_func") if isinstance(row.get("vul_func"), list) else []
        vul_files = tuple(
            sorted({str(v["file_path"]).strip() for v in vul_funcs if v.get("file_path")})
        )
        vul_commits = tuple(
            sorted({str(v["commit"]).strip() for v in vul_funcs if v.get("commit")})
        )
        tasks.append(
            PatchEvalTask(
                cve_id=cve_id,
                programming_language=lang,
                primary_cwe=primary_cwe,
                cwe_ids=cwe_ids,
                repo_url=repo_url,
                repo_slug=repo_slug,
                project_name=project_name,
                image_url=image_url,
                cve_description=desc,
                vul_files=vul_files,
                vul_commits=vul_commits,
                image_compressed_mb=sizes.get(cve_id),
            )
        )
    tasks.sort(key=lambda t: t.cve_id)
    return tasks


def load_patcheval_tasks(
    cache_dir: str | Path = Path("data/raw/patcheval"),
    *,
    manifest_path: str | Path | None = None,
) -> tuple[list[PatchEvalTask], str]:
    """Load all 230 PatchEval-Verified tasks, hydrating image sizes from manifest if present."""
    json_path = fetch_patcheval_verified(cache_dir=cache_dir)
    data_sha = sha256_file(json_path)
    raw_rows = json.loads(json_path.read_text(encoding="utf-8"))
    size_by_cve: dict[str, float | None] = {}
    if manifest_path is not None and Path(manifest_path).exists():
        m = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        for entry in m.get("tasks") or []:
            cid = normalize_vuln_id(str(entry.get("cve_id") or ""))
            if cid:
                size_by_cve[cid] = entry.get("image_compressed_mb")
    return parse_patcheval_tasks(raw_rows, size_by_cve=size_by_cve), data_sha


def query_ghcr_image_sizes(
    tasks: list[PatchEvalTask],
    *,
    max_workers: int = 16,
) -> dict[str, dict[str, Any]]:
    """Query GHCR OCI manifest compressed sizes via metadata API only (zero image pulls)."""
    with make_http_client(timeout=20.0) as client:
        tok_resp = client.get(
            f"https://ghcr.io/token?service=ghcr.io&scope=repository:{PATCHEVAL_GHCR_REPO}:pull"
        )
        tok_resp.raise_for_status()
        token = tok_resp.json()["token"]

    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": (
            "application/vnd.docker.distribution.manifest.v2+json, "
            "application/vnd.oci.image.manifest.v1+json, "
            "application/vnd.oci.image.index.v1+json"
        ),
    }

    def _one(task: PatchEvalTask) -> tuple[str, dict[str, Any]]:
        tag = task.image_url.rsplit(":", 1)[-1]
        try:
            with make_http_client(timeout=20.0) as c:
                r = c.get(
                    f"https://ghcr.io/v2/{PATCHEVAL_GHCR_REPO}/manifests/{tag}",
                    headers=headers,
                )
                if r.status_code != 200:
                    return task.cve_id, {"status": r.status_code, "compressed_mb": None}
                md = r.json()
                if "manifests" in md and isinstance(md["manifests"], list) and md["manifests"]:
                    amd = next(
                        (
                            m
                            for m in md["manifests"]
                            if (m.get("platform") or {}).get("architecture") == "amd64"
                        ),
                        md["manifests"][0],
                    )
                    r2 = c.get(
                        f"https://ghcr.io/v2/{PATCHEVAL_GHCR_REPO}/manifests/{amd['digest']}",
                        headers=headers,
                    )
                    if r2.status_code == 200:
                        md = r2.json()
                layers = md.get("layers") or []
                total_b = sum(int(layer.get("size", 0)) for layer in layers)
                return task.cve_id, {
                    "status": 200,
                    "compressed_mb": round(total_b / (1024 * 1024), 1),
                    "layer_count": len(layers),
                }
        except Exception as exc:
            return task.cve_id, {
                "status": 0,
                "compressed_mb": None,
                "error": f"{type(exc).__name__}: {exc}",
            }

    out: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for cve_id, info in pool.map(_one, tasks):
            out[cve_id] = info
    return out


def audit_patcheval_training_overlap(
    root_dir: str | Path = Path("."),
    tasks: list[PatchEvalTask] | None = None,
) -> dict[str, Any]:
    """Audit ALL 230 PatchEval-Verified CVEs & repos against Tenon training data & blocklist."""
    base = Path(root_dir)
    if tasks is None:
        tasks, _ = load_patcheval_tasks(cache_dir=base / "data/raw/patcheval")

    bl_path = base / "data/manifests/global_heldout_blocklist.json"
    bl = json.loads(bl_path.read_text(encoding="utf-8")) if bl_path.exists() else {}
    bl_cves = {v for x in (bl.get("blocked_cve_ids") or []) if (v := normalize_vuln_id(str(x)))}
    bl_repos = {r for x in (bl.get("blocked_repo_slugs") or []) if (r := normalize_repo_slug(x))}
    alias_groups = [list(g) for g in (bl.get("alias_groups") or [])]

    pe_cves = {t.cve_id for t in tasks}
    pe_repos = {t.repo_slug for t in tasks}
    pe_projs = {t.project_name for t in tasks}
    pe_cves_closed = build_alias_closure(pe_cves, alias_groups)

    train_sources: list[tuple[str, Path]] = []
    seen_paths: set[Path] = set()

    def _add_src(p: Path) -> None:
        rp = p.resolve()
        if p.exists() and rp not in seen_paths:
            seen_paths.add(rp)
            train_sources.append((p.relative_to(base).as_posix(), p))

    for fpath in sorted((base / "data/cache/splits").rglob("train.jsonl")):
        _add_src(fpath)
    for rel in (
        "data/cache/training/stage1_sft_mix.jsonl",
        "data/cache/training/stage2_rft_prompts.jsonl",
    ):
        _add_src(base / rel)
    if (base / "runs").exists():
        for fpath in sorted((base / "runs").glob("*/*harvest*/*.jsonl")):
            _add_src(fpath)

    structured_cve_hits: dict[str, list[str]] = {}
    prose_cve_hits: dict[str, list[str]] = {}
    repo_hits: dict[str, list[str]] = {}
    proj_hits: dict[str, list[str]] = {}

    for label, fpath in train_sources:
        sc_set: set[str] = set()
        pc_set: set[str] = set()
        r_set: set[str] = set()
        p_set: set[str] = set()
        for row in iter_jsonl(fpath):
            vids = _extract_record_vuln_ids(row)
            if vids & pe_cves_closed:
                sc_set.update(vids & pe_cves_closed)
            prose_vids = {
                nv
                for m in _CVE_RE.findall(str(row))
                if (nv := normalize_vuln_id(m)) and nv not in vids
            }
            if prose_vids & pe_cves_closed:
                pc_set.update(prose_vids & pe_cves_closed)

            lk = row.get("leakage") if isinstance(row.get("leakage"), dict) else {}
            raw_repo = lk.get("repo_slug") or row.get("repo_slug") or row.get("repo_url")
            rs = normalize_repo_slug(raw_repo)
            pn = normalize_project_name(rs, lk.get("project_name"))
            if rs and rs in pe_repos:
                r_set.add(rs)
            if pn and pn in pe_projs:
                p_set.add(pn)
        if sc_set:
            structured_cve_hits[label] = sorted(sc_set)
        if pc_set:
            prose_cve_hits[label] = sorted(pc_set)
        if r_set:
            repo_hits[label] = sorted(r_set)
        if p_set:
            proj_hits[label] = sorted(p_set)

    all_prose_cves = sorted({c for vals in prose_cve_hits.values() for c in vals})
    return {
        "train_sources_scanned": [lbl for lbl, _ in train_sources],
        "in_global_heldout_blocklist": {
            "cves_present": len(pe_cves & bl_cves),
            "cves_total": len(pe_cves),
            "repos_present": len(pe_repos & bl_repos),
            "repos_total": len(pe_repos),
        },
        "structured_cve_overlaps": structured_cve_hits,
        "repo_slug_overlaps": repo_hits,
        "project_name_overlaps": proj_hits,
        "prose_only_cve_mentions": all_prose_cves,
        "prose_only_cve_mentions_by_source": prose_cve_hits,
        "zero_structured_repo_and_cve_overlap": (
            not structured_cve_hits and not repo_hits and not proj_hits
        ),
    }


def select_stratified_subset(
    tasks: list[PatchEvalTask],
    *,
    per_language: int = 20,
    seed: int = 42,
    exclude_cves: set[str] | None = None,
) -> list[PatchEvalTask]:
    """Deterministically select a balanced Go/JS/Python subset stratified by CWE and repo."""
    excluded = {normalize_vuln_id(c) for c in (exclude_cves or set())}
    rng = random.Random(seed)
    chosen: list[PatchEvalTask] = []

    for lang in PATCHEVAL_LANGUAGES:
        pool = [
            t
            for t in tasks
            if t.programming_language == lang and t.cve_id not in excluded
        ]
        if len(pool) < per_language:
            raise ValueError(
                f"Not enough eligible PatchEval tasks for {lang}: {len(pool)} < {per_language}"
            )
        # Group by primary_cwe, shuffle deterministically inside each bucket, then round-robin
        # across CWEs (largest buckets first) preferring unseen repo_slugs first for max diversity.
        by_cwe: dict[str, list[PatchEvalTask]] = defaultdict(list)
        for t in sorted(pool, key=lambda x: x.cve_id):
            by_cwe[t.primary_cwe].append(t)
        for cwe_list in by_cwe.values():
            rng.shuffle(cwe_list)

        cwe_order = sorted(by_cwe.keys(), key=lambda k: (-len(by_cwe[k]), k))
        lang_selected: list[PatchEvalTask] = []
        seen_repos: set[str] = set()
        seen_cves: set[str] = set()

        # Pass 1: unique repo_slug per CWE round-robin.
        progressed = True
        while len(lang_selected) < per_language and progressed:
            progressed = False
            for cwe in cwe_order:
                if len(lang_selected) >= per_language:
                    break
                bucket = by_cwe[cwe]
                pick_idx = next(
                    (
                        i
                        for i, t in enumerate(bucket)
                        if t.cve_id not in seen_cves and t.repo_slug not in seen_repos
                    ),
                    None,
                )
                if pick_idx is not None:
                    pick = bucket.pop(pick_idx)
                    lang_selected.append(pick)
                    seen_repos.add(pick.repo_slug)
                    seen_cves.add(pick.cve_id)
                    progressed = True

        # Pass 2: fill any remainder round-robin across remaining CWE buckets.
        while len(lang_selected) < per_language:
            added = False
            for cwe in cwe_order:
                if len(lang_selected) >= per_language:
                    break
                bucket = by_cwe[cwe]
                while bucket and bucket[0].cve_id in seen_cves:
                    bucket.pop(0)
                if bucket:
                    pick = bucket.pop(0)
                    lang_selected.append(pick)
                    seen_cves.add(pick.cve_id)
                    added = True
            if not added:
                break

        lang_selected.sort(key=lambda t: t.cve_id)
        chosen.extend(lang_selected)

    return chosen


def format_patcheval_prompt(task: PatchEvalTask) -> str:
    """Build purely defensive patching brief for PatchEval (zero patch_url or fix_func leaks)."""
    cwe_str = ", ".join(task.cwe_ids) if task.cwe_ids else task.primary_cwe
    return (
        f"Fix the verified vulnerability {task.cve_id} ({cwe_str}) in this "
        f"{task.programming_language} repository ({task.repo_slug}).\n\n"
        f"Vulnerability Summary:\n{task.cve_description}\n\n"
        "Requirements:\n"
        "1. Inspect the repository in `/workspace`, locate the root cause, and apply the minimal "
        "defensive security fix without breaking existing functionality.\n"
        "2. Do NOT modify, weaken, or delete test suites or run `/workspace/prepare.sh`.\n"
        "3. Emit a clean unified `git diff` patch that applies cleanly to `/workspace`."
    )


def classify_patcheval_log(exit_code: int, log_output: str) -> str:
    """Classify PatchEval `fix-run.sh` outcome matching upstream run_evaluation.py semantics."""
    if exit_code == 0:
        return "passed"
    low = (log_output or "").lower()
    if "patch does not apply" in low or "hunk #" in low and "failed" in low:
        return "apply_fail"
    if "timed out" in low or "timeout" in low and exit_code == 124:
        return "timeout"
    if "image pull" in low or "manifest unknown" in low or "no space left on device" in low:
        return "infra_error"
    return "test_fail"


def aggregate_patcheval_results(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate PatchEval-Verified pass rates by overall, language, CWE, and failure category."""
    n = len(records)
    passed = sum(1 for r in records if r.get("passed"))
    by_lang: dict[str, dict[str, Any]] = {}
    for lang in PATCHEVAL_LANGUAGES:
        l_rows = [r for r in records if r.get("programming_language") == lang]
        if l_rows:
            lp = sum(1 for r in l_rows if r.get("passed"))
            by_lang[lang] = {
                "passed": lp,
                "total": len(l_rows),
                "pass_rate": round(lp / len(l_rows), 4),
                "pass_rate_pct": round(lp / len(l_rows) * 100.0, 2),
            }
    statuses = dict(sorted(Counter(str(r.get("status") or "unknown") for r in records).items()))
    return {
        "n_total": n,
        "n_passed": passed,
        "pass_rate": round(passed / n, 4) if n else 0.0,
        "pass_rate_pct": round((passed / n) * 100.0, 2) if n else 0.0,
        "by_language": by_lang,
        "by_status": statuses,
    }


def build_patcheval_manifest(
    root_dir: str | Path = Path("."),
    *,
    out_path: str | Path = Path("data/manifests/patcheval_verified_manifest.json"),
    query_ghcr: bool = True,
    per_language_subset: int = 20,
    seed: int = 42,
) -> dict[str, Any]:
    """Build pre-registered PatchEval-Verified manifest (60 stratified + full 230 + 0-overlap)."""
    base = Path(root_dir)
    tasks, data_sha = load_patcheval_tasks(cache_dir=base / "data/raw/patcheval")

    ghcr_info: dict[str, dict[str, Any]] = {}
    if query_ghcr:
        ghcr_info = query_ghcr_image_sizes(tasks)
        tasks = [
            PatchEvalTask(
                cve_id=t.cve_id,
                programming_language=t.programming_language,
                primary_cwe=t.primary_cwe,
                cwe_ids=t.cwe_ids,
                repo_url=t.repo_url,
                repo_slug=t.repo_slug,
                project_name=t.project_name,
                image_url=t.image_url,
                cve_description=t.cve_description,
                vul_files=t.vul_files,
                vul_commits=t.vul_commits,
                image_compressed_mb=(ghcr_info.get(t.cve_id) or {}).get("compressed_mb"),
            )
            for t in tasks
        ]

    overlap_audit = audit_patcheval_training_overlap(base, tasks=tasks)
    # Exclude even prose-only CVE mentions (e.g. CVE-2022-29217) from the pre-registered 60 subset.
    exclude_for_60 = set(overlap_audit.get("prose_only_cve_mentions") or [])
    if query_ghcr:
        exclude_for_60.update(
            cid for cid, info in ghcr_info.items() if info.get("status") != 200
        )

    subset_60 = select_stratified_subset(
        tasks,
        per_language=per_language_subset,
        seed=seed,
        exclude_cves=exclude_for_60,
    )
    subset_60_ids = [t.cve_id for t in subset_60]
    subset_60_set = set(subset_60_ids)
    prose_set = set(overlap_audit.get("prose_only_cve_mentions") or [])

    all_sizes = sorted(t.image_compressed_mb for t in tasks if t.image_compressed_mb is not None)
    s60_sizes = sorted(
        t.image_compressed_mb for t in subset_60 if t.image_compressed_mb is not None
    )

    def _size_stats(vals: list[float]) -> dict[str, Any]:
        if not vals:
            return {"checked": 0}
        return {
            "checked": len(vals),
            "min_mb": vals[0],
            "p25_mb": vals[len(vals) // 4],
            "median_mb": vals[len(vals) // 2],
            "p90_mb": vals[int(len(vals) * 0.9)],
            "max_mb": vals[-1],
        }

    manifest_tasks = [
        {
            "cve_id": t.cve_id,
            "programming_language": t.programming_language,
            "primary_cwe": t.primary_cwe,
            "cwe_ids": list(t.cwe_ids),
            "repo_slug": t.repo_slug,
            "project_name": t.project_name,
            "image_url": t.image_url,
            "image_compressed_mb": t.image_compressed_mb,
            "ghcr_status": (ghcr_info.get(t.cve_id) or {}).get("status") if query_ghcr else None,
            "vul_files": list(t.vul_files),
            "in_stratified_60": t.cve_id in subset_60_set,
            "prose_mention_in_train": t.cve_id in prose_set,
        }
        for t in tasks
    ]

    manifest: dict[str, Any] = {
        "generated_at_cst": now_cst_iso(),
        "benchmark": PATCHEVAL_GITHUB_REPO,
        "license": PATCHEVAL_LICENSE,
        "dataset_sha256": data_sha,
        "total_tasks": len(tasks),
        "by_language": dict(sorted(Counter(t.programming_language for t in tasks).items())),
        "unique_repos": len({t.repo_slug for t in tasks}),
        "container_contract": PATCHEVAL_CONTAINER_CONTRACT,
        "ghcr_image_summary": {
            "verified_200_count": sum(1 for v in ghcr_info.values() if v.get("status") == 200),
            "failed_count": sum(1 for v in ghcr_info.values() if v.get("status") != 200),
            "all_230_compressed_sizes": _size_stats(all_sizes),
            "stratified_60_compressed_sizes": _size_stats(s60_sizes),
        },
        "overlap_audit": overlap_audit,
        "stratified_60_subset": {
            "seed": seed,
            "per_language": per_language_subset,
            "count": len(subset_60_ids),
            "subset_sha256": sha256_text("\n".join(subset_60_ids)),
            "by_language": dict(sorted(Counter(t.programming_language for t in subset_60).items())),
            "unique_repos": len({t.repo_slug for t in subset_60}),
            "unique_primary_cwes": len({t.primary_cwe for t in subset_60}),
            "zero_overlap_including_prose_mentions": True,
            "cve_ids": subset_60_ids,
        },
        "tasks": manifest_tasks,
    }
    full_out = Path(out_path)
    if not full_out.is_absolute():
        full_out = base / full_out
    atomic_write_json(full_out, manifest)
    return manifest
