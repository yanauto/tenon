from __future__ import annotations

import gzip
import json
import random
from pathlib import Path
from typing import Any

from tenon.core.io_utils import sha256_text
from tenon.core.schemas import (
    CodeSpan,
    LeakageKeys,
    SastTriageSample,
    SastVerdict,
    SplitName,
)
from tenon.datasets.audit_splits import (
    extract_date_prefix,
    normalize_project_name,
    normalize_repo_slug,
    normalize_vuln_id,
)
from tenon.datasets.builders.http_utils import (
    fetch_cached_bytes,
    fetch_cached_text,
    make_http_client,
)

GHSA_SEMGREP_V2_URL = (
    "https://huggingface.co/datasets/moayadterro/ghsa-semgrep-alerts-2023-2025/"
    "resolve/main/v2/alerts_clean.jsonl.gz"
)
SASTBENCH_JSON_URL = (
    "https://raw.githubusercontent.com/RivalSecurity/sastbench/main/"
    "data/sastbench-v0.1-original.json"
)


def _extract_cwe(raw: Any) -> str | None:
    if isinstance(raw, list) and raw:
        raw = raw[0]
    if not raw:
        return None
    text = str(raw).strip()
    if ":" in text:
        text = text.split(":", 1)[0].strip()
    return text.upper() if text.upper().startswith("CWE-") else None


def _ghsa_row_to_sample(row: dict[str, Any], split: SplitName) -> SastTriageSample | None:
    label = str(row.get("label") or "").strip().lower()
    if label == "real":
        verdict = SastVerdict.TP
    elif label == "false_alarm":
        verdict = SastVerdict.FP
    else:
        return None

    pub = extract_date_prefix(row.get("advisory_published"))
    rule_seen = extract_date_prefix(row.get("rule_first_seen"))
    if rule_seen and pub and rule_seen > pub:
        return None

    repo_slug = normalize_repo_slug(row.get("repo"))
    project = normalize_project_name(repo_slug, row.get("project"))
    file_path = str(row.get("file_path") or "unknown.txt").lstrip("/")
    context = str(row.get("context") or "")
    matched = str(row.get("matched_text") or "")
    ctx_start = max(1, int(row.get("context_start_line") or 1))
    orig_start = max(1, int(row.get("start_line") or ctx_start))
    # Map alert line into the 1-indexed context slice so grounding checks operate on `files`.
    rel_line = max(1, orig_start - ctx_start + 1)
    ctx_lines = context.splitlines() or [matched or "# empty"]
    rel_line = min(rel_line, len(ctx_lines))

    cwe_id = _extract_cwe(row.get("rule_cwe")) or _extract_cwe(row.get("advisory_cwe"))
    ghsa_id = normalize_vuln_id(row.get("ghsa_id"))
    alert_id = str(row.get("alert_id") or sha256_text(f"{repo_slug}:{file_path}:{orig_start}"))
    sample_id = f"ghsa_v2_{sha256_text(alert_id)[:16]}"

    rule_id = str(row.get("rule_id") or "semgrep.unknown")
    severity = str(row.get("rule_severity") or "WARNING")
    msg = (
        f"Semgrep rule `{rule_id}` ({severity}, {cwe_id or 'CWE-unknown'}) flagged line {rel_line} "
        f"of `{file_path}`: {matched.strip()[:200]}"
    )

    # Deliberately omit fix-derived keys (`alert_within_2_lines_of_fix`, `persists_after_fix`).
    return SastTriageSample(
        sample_id=sample_id,
        split=split,
        source_dataset="moayadterro/ghsa-semgrep-alerts-2023-2025",
        language=str(row.get("language") or "unknown").lower(),
        rule_id=rule_id,
        cwe_id=cwe_id,
        alert_message=msg,
        alert_file=file_path,
        alert_line=rel_line,
        files={file_path: "\n".join(ctx_lines)},
        gold_verdict=verdict,
        gold_evidence_spans=[
            CodeSpan(
                file=file_path,
                start_line=rel_line,
                end_line=rel_line,
                snippet=matched.strip()[:120] or None,
            )
        ],
        leakage=LeakageKeys(
            repo_slug=repo_slug,
            project_name=project,
            cve_ids=[],
            advisory_ids=[ghsa_id] if ghsa_id else [],
            published_date=pub,
            source_license="CC-BY-4.0",
            content_sha256=sha256_text(context),
        ),
        metadata={
            "fix_commit": row.get("fix_commit"),
            "rule_first_seen": rule_seen,
            "rule_severity": severity,
            "context_start_line": ctx_start,
        },
    )


def _stratified_sample(
    items: list[SastTriageSample],
    *,
    max_tp: int,
    max_fp: int,
    seed: int,
) -> list[SastTriageSample]:
    rng = random.Random(seed)
    tps = [x for x in items if x.gold_verdict == SastVerdict.TP]
    fps = [x for x in items if x.gold_verdict == SastVerdict.FP]
    rng.shuffle(tps)
    rng.shuffle(fps)
    out = tps[:max_tp] + fps[:max_fp]
    out.sort(key=lambda x: x.sample_id)
    return out


def _fetch_sastbench_heldout(
    raw_dir: Path,
    *,
    max_tp: int = 40,
    max_fp: int = 60,
    seed: int = 42,
) -> list[SastTriageSample]:
    """Fetch real RivalSecurity/sastbench findings + raw source files at exact commit_hash."""
    cache = raw_dir / "sastbench"
    cache.mkdir(parents=True, exist_ok=True)
    files_cache = cache / "src_files"
    files_cache.mkdir(parents=True, exist_ok=True)

    with make_http_client(timeout=30.0) as client:
        raw_text = fetch_cached_text(
            SASTBENCH_JSON_URL, cache / "sastbench-v0.1-original.json", client=client
        )
        all_rows = json.loads(raw_text)

        # Prioritize Python / JS / TS / Go / PHP / Java files that have clean single-file locations.
        preferred_exts = (".py", ".js", ".ts", ".go", ".java", ".php", ".rb", ".c")
        tp_pool: list[dict[str, Any]] = []
        fp_pool: list[dict[str, Any]] = []
        for row in all_rows:
            locs = (row.get("to_analyzer") or {}).get("locations") or []
            if not locs or not isinstance(locs[0], dict):
                continue
            fpath = str(locs[0].get("file") or "")
            if not fpath or not fpath.lower().endswith(preferred_exts):
                continue
            gt = str(row.get("ground_truth") or "").lower()
            if gt == "true_positive":
                tp_pool.append(row)
            elif gt == "false_positive":
                fp_pool.append(row)

        rng = random.Random(seed)
        rng.shuffle(tp_pool)
        rng.shuffle(fp_pool)

        samples: list[SastTriageSample] = []

        def hydrate(pool: list[dict[str, Any]], verdict: SastVerdict, limit: int) -> None:
            collected = 0
            seen_keys: set[tuple[str, str, str]] = set()
            for row in pool:
                if collected >= limit:
                    break
                repo_slug = normalize_repo_slug(row.get("repo_url"))
                commit = str(row.get("commit_hash") or "").strip()
                loc = (row.get("to_analyzer") or {}).get("locations")[0]
                fpath = str(loc.get("file") or "").lstrip("/")
                if not repo_slug or not commit or not fpath:
                    continue
                dedup_k = (repo_slug, commit, fpath)
                if dedup_k in seen_keys:
                    continue
                seen_keys.add(dedup_k)

                raw_url = f"https://raw.githubusercontent.com/{repo_slug}/{commit}/{fpath}"
                fkey = sha256_text(raw_url)[:20]
                cpath = files_cache / f"{fkey}.txt"
                try:
                    src_text = fetch_cached_text(raw_url, cpath, client=client)
                except Exception:
                    continue
                if not src_text.strip() or len(src_text) > 250_000:
                    continue

                lines = src_text.splitlines()
                lstart = max(1, int(loc.get("line_start") or 1))
                lend = max(lstart, int(loc.get("line_end") or lstart))
                # Slice a generous +/- 60 line window around alert so 30B context stays bounded.
                win_start = max(1, lstart - 60)
                win_end = min(len(lines), lend + 60)
                snippet_lines = lines[win_start - 1 : win_end]
                rel_line = max(1, min(len(snippet_lines), lstart - win_start + 1))

                meta = row.get("metadata") or {}
                ta = row.get("to_analyzer") or {}
                cwe_id = _extract_cwe(meta.get("cwe_id") or ta.get("vulnerability_type"))
                cves = [v for c in (meta.get("cve_ids") or []) if (v := normalize_vuln_id(str(c)))]
                ext = Path(fpath).suffix.lstrip(".").lower()
                lang_map = {"py": "python", "js": "javascript", "ts": "typescript", "rb": "ruby"}
                lang = lang_map.get(ext, ext or "unknown")
                fid = str(row.get("finding_id") or f"{repo_slug}:{commit}:{fpath}")
                sid = f"sastbench_{sha256_text(fid)[:16]}"

                samples.append(
                    SastTriageSample(
                        sample_id=sid,
                        split=SplitName.HELDOUT_TEST,
                        source_dataset="RivalSecurity/sastbench",
                        language=lang,
                        rule_id=str(ta.get("vulnerability_type") or cwe_id or "sastbench.finding"),
                        cwe_id=cwe_id,
                        alert_message=str(
                            ta.get("description")
                            or (
                                f"Reported {ta.get('vulnerability_name') or cwe_id} "
                                f"at {fpath}:{rel_line}"
                            )
                        ),
                        alert_file=fpath,
                        alert_line=rel_line,
                        files={fpath: "\n".join(snippet_lines)},
                        gold_verdict=verdict,
                        gold_evidence_spans=[
                            CodeSpan(
                                file=fpath,
                                start_line=rel_line,
                                end_line=min(len(snippet_lines), rel_line + (lend - lstart)),
                            )
                        ],
                        leakage=LeakageKeys(
                            repo_slug=repo_slug,
                            project_name=normalize_project_name(repo_slug),
                            cve_ids=cves,
                            source_license="Apache-2.0",
                            content_sha256=sha256_text("\n".join(snippet_lines)),
                        ),
                        metadata={
                            "commit_hash": commit,
                            "window_start_line": win_start,
                            "external_fixed_benchmark": True,
                        },
                    )
                )
                collected += 1

        hydrate(tp_pool, SastVerdict.TP, max_tp)
        hydrate(fp_pool, SastVerdict.FP, max_fp)
    return samples


def build_track_a_splits(
    raw_dir: Path,
    *,
    blocked_repos: set[str],
    blocked_projects: set[str],
    train_max_tp: int = 350,
    train_max_fp: int = 1050,
    calib_max_tp: int = 80,
    calib_max_fp: int = 240,
    ghsa_heldout_max_tp: int = 80,
    ghsa_heldout_max_fp: int = 160,
    sastbench_max_tp: int = 40,
    sastbench_max_fp: int = 60,
    seed: int = 42,
) -> dict[SplitName, list[SastTriageSample]]:
    """Build real zero-leakage Track A splits from GHSA-Semgrep v2 + RivalSecurity/sastbench."""
    ghsa_dir = raw_dir / "ghsa_semgrep"
    ghsa_dir.mkdir(parents=True, exist_ok=True)
    gz_bytes = fetch_cached_bytes(GHSA_SEMGREP_V2_URL, ghsa_dir / "alerts_clean.jsonl.gz")

    raw_train: list[SastTriageSample] = []
    raw_calib: list[SastTriageSample] = []
    raw_heldout_ghsa: list[SastTriageSample] = []

    heldout_ghsa_projects: set[str] = set()
    calib_ghsa_projects: set[str] = set()

    # Pass 1: Read all clean GHSA alerts and bin strictly by advisory_published date.
    parsed_rows: list[dict[str, Any]] = []
    for line in gzip.decompress(gz_bytes).decode("utf-8").splitlines():
        if line.strip():
            parsed_rows.append(json.loads(line))

    for row in parsed_rows:
        pub = extract_date_prefix(row.get("advisory_published"))
        if not pub:
            continue
        repo_slug = normalize_repo_slug(row.get("repo"))
        proj = normalize_project_name(repo_slug, row.get("project"))
        if pub >= "2025-07-01":
            # Keep 2025H2 GHSA alerts for internal temporal held-out (exclude external benchmarks).
            if (repo_slug and repo_slug in blocked_repos) or (proj and proj in blocked_projects):
                continue
            sample = _ghsa_row_to_sample(row, SplitName.HELDOUT_TEST)
            if sample is not None:
                raw_heldout_ghsa.append(sample)
                if proj:
                    heldout_ghsa_projects.add(proj)

    for row in parsed_rows:
        pub = extract_date_prefix(row.get("advisory_published"))
        if not pub or not ("2025-01-01" <= pub <= "2025-06-30"):
            continue
        repo_slug = normalize_repo_slug(row.get("repo"))
        proj = normalize_project_name(repo_slug, row.get("project"))
        if (repo_slug and repo_slug in blocked_repos) or (
            proj and (proj in blocked_projects or proj in heldout_ghsa_projects)
        ):
            continue
        sample = _ghsa_row_to_sample(row, SplitName.CALIBRATION)
        if sample is not None:
            raw_calib.append(sample)
            if proj:
                calib_ghsa_projects.add(proj)

    for row in parsed_rows:
        pub = extract_date_prefix(row.get("advisory_published"))
        if not pub or pub > "2024-12-31":
            continue
        repo_slug = normalize_repo_slug(row.get("repo"))
        proj = normalize_project_name(repo_slug, row.get("project"))
        if (repo_slug and repo_slug in blocked_repos) or (
            proj
            and (
                proj in blocked_projects
                or proj in heldout_ghsa_projects
                or proj in calib_ghsa_projects
            )
        ):
            continue
        sample = _ghsa_row_to_sample(row, SplitName.TRAIN)
        if sample is not None:
            raw_train.append(sample)

    sastbench_heldout = _fetch_sastbench_heldout(
        raw_dir, max_tp=sastbench_max_tp, max_fp=sastbench_max_fp, seed=seed
    )

    heldout_ghsa_sel = _stratified_sample(
        raw_heldout_ghsa, max_tp=ghsa_heldout_max_tp, max_fp=ghsa_heldout_max_fp, seed=seed
    )
    calib_sel = _stratified_sample(
        raw_calib, max_tp=calib_max_tp, max_fp=calib_max_fp, seed=seed + 1
    )
    train_sel = _stratified_sample(
        raw_train, max_tp=train_max_tp, max_fp=train_max_fp, seed=seed + 2
    )

    return {
        SplitName.TRAIN: train_sel,
        SplitName.CALIBRATION: calib_sel,
        SplitName.HELDOUT_TEST: sastbench_heldout + heldout_ghsa_sel,
    }
