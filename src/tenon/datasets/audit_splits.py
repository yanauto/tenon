from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Final

from datasketch import MinHash, MinHashLSH

from tenon.core.io_utils import atomic_write_json, iter_jsonl, sha256_file, sha256_text
from tenon.core.schemas import (
    PERMISSIVE_SPDX_ALLOWLIST,
    SplitFileEntry,
    SplitManifest,
    SplitName,
    TrackName,
)
from tenon.core.time_utils import now_cst_iso

# Metadata-only public datasets (no redistributed GPL source code) may use CC-BY-4.0.
METADATA_LICENSE_ALLOWLIST: Final[frozenset[str]] = PERMISSIVE_SPDX_ALLOWLIST | frozenset(
    {"CC-BY-4.0", "CC0-1.0"}
)

# Short or ubiquitous repo names that can over-block unrelated repositories when fork-merged.
GENERIC_PROJECT_SLUGS: Final[frozenset[str]] = frozenset(
    {"core", "server", "panel", "app", "api", "web", "client", "cli", "common", "utils", "docs"}
)

# Sources rejected in Phase 1 recon due to licensing, pickle RCE, name collision, or severe bias.
REJECTED_SOURCE_PATTERNS: Final[tuple[str, ...]] = (
    "anonymouous0/contextvul",
    "anonymous0/contextvul",
    "contextvul.pkl",
    "cybernative/code_vulnerability_security_dpo",
    "sibivasanm/codesec-sast-dataset",
    "suriya7/vulnerability-classify-tp-fp",
    "hanxunh/vex-bench",
    "kamalikasene/d-vex",
    "opengrep/opengrep-rules",
    "trailofbits/semgrep-rules",
)

# Fix-derived columns from ghsa-semgrep-alerts that leak ground truth if exposed to models.
FORBIDDEN_LEAK_METADATA_KEYS: Final[frozenset[str]] = frozenset(
    {"alert_within_2_lines_of_fix", "persists_after_fix"}
)

_HOST_PATH_RE = re.compile(r"(/Users/[A-Za-z0-9._-]+/|/home/[A-Za-z0-9._-]+/|C:\\Users\\[^\\]+\\)")
_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+|==|!=|<=|>=|->|::|\S")
_LINE_COMMENT_RE = re.compile(r"(?m)(//.*$|#.*$)")
_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_DATE_PREFIX_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})")


class SplitAuditError(RuntimeError):
    """Raised when anti-leakage or licensing hygiene gates fail."""

    def __init__(self, findings: list[str], report: dict[str, Any] | None = None) -> None:
        super().__init__(f"Split audit failed with {len(findings)} finding(s): {findings[:5]}")
        self.findings = findings
        self.report = report or {}


def normalize_repo_slug(raw: str | None) -> str | None:
    if not raw:
        return None
    text = raw.strip().lower().rstrip("/")
    if not text:
        return None
    if text.endswith(".git"):
        text = text[:-4]
    for host in ("https://github.com/", "http://github.com/", "github.com/", "git@github.com:"):
        if host in text:
            text = text.split(host, 1)[1]
            break
    parts = [p for p in text.split("/") if p]
    if len(parts) >= 2:
        return f"{parts[0]}/{parts[1]}"
    return parts[0] if parts else None


def normalize_project_name(
    repo_slug: str | None, explicit_project: str | None = None
) -> str | None:
    if explicit_project and explicit_project.strip():
        return explicit_project.strip().lower()
    norm = normalize_repo_slug(repo_slug)
    if not norm:
        return None
    return norm.split("/")[-1]


def normalize_vuln_id(raw: str | None) -> str | None:
    if not raw:
        return None
    cleaned = raw.strip().upper()
    return cleaned if cleaned else None


def extract_date_prefix(raw: str | None) -> str | None:
    if not raw:
        return None
    match = _DATE_PREFIX_RE.match(raw.strip())
    return match.group(1) if match else None


def canonicalize_code(text: str) -> str:
    # Strip comments and collapse whitespace so formatting-only edits cannot evade exact dedup.
    no_block = _BLOCK_COMMENT_RE.sub(" ", text)
    no_line = _LINE_COMMENT_RE.sub(" ", no_block)
    return " ".join(no_line.lower().split())


def compute_minhash(text: str, *, num_perm: int = 128, shingle_size: int = 5) -> MinHash:
    mh = MinHash(num_perm=num_perm)
    tokens = _TOKEN_RE.findall(canonicalize_code(text))
    if not tokens:
        mh.update(b"__empty__")
        return mh
    if len(tokens) < shingle_size:
        mh.update(" ".join(tokens).encode("utf-8"))
        return mh
    for i in range(len(tokens) - shingle_size + 1):
        shingle = " ".join(tokens[i : i + shingle_size])
        mh.update(shingle.encode("utf-8"))
    return mh


def build_alias_closure(
    seed_ids: Iterable[str],
    alias_groups: Iterable[Iterable[str]] = (),
) -> set[str]:
    """Compute transitive closure over CVE/GHSA/PYSEC/GO alias equivalence classes."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for group in alias_groups:
        norm_group = [v for g in group if (v := normalize_vuln_id(g))]
        if len(norm_group) >= 2:
            head = norm_group[0]
            for item in norm_group[1:]:
                union(head, item)
        elif len(norm_group) == 1:
            find(norm_group[0])

    seed_norm = {v for s in seed_ids if (v := normalize_vuln_id(s))}
    for s in seed_norm:
        find(s)

    by_root: dict[str, set[str]] = defaultdict(set)
    for node in parent:
        by_root[find(node)].add(node)

    closed: set[str] = set()
    for s in seed_norm:
        closed.update(by_root[find(s)])
    return closed


def extract_record_text_for_dedup(record: Mapping[str, Any]) -> str:
    """Extract primary code/content payload from any Track A-E JSON record for hashing/MinHash."""
    chunks: list[str] = []
    files = record.get("files")
    if isinstance(files, Mapping):
        for fname in sorted(files):
            chunks.append(f"{fname}\n{files[fname]}")
    ws = record.get("workspace_files")
    if isinstance(ws, Mapping):
        for fname in sorted(ws):
            chunks.append(f"{fname}\n{ws[fname]}")
    for key in (
        "test_fixture_content",
        "rule_spec",
        "example_vulnerable",
        "issue_summary",
        "alert_message",
        "advisory_text",
        "prompt",
        "canonical_solution",
        "code",
    ):
        val = record.get(key)
        if isinstance(val, str) and val.strip():
            chunks.append(val)
    return "\n".join(chunks)


def _extract_leakage_dict(record: Mapping[str, Any]) -> dict[str, Any]:
    lk = record.get("leakage")
    return dict(lk) if isinstance(lk, Mapping) else {}


def _extract_record_vuln_ids(record: Mapping[str, Any]) -> set[str]:
    lk = _extract_leakage_dict(record)
    ids: set[str] = set()
    for field in ("cve_ids", "advisory_ids"):
        for v in lk.get(field) or []:
            nv = normalize_vuln_id(str(v))
            if nv:
                ids.add(nv)
    for field in ("cve_id", "ghsa_id"):
        if record.get(field):
            nv = normalize_vuln_id(str(record[field]))
            if nv:
                ids.add(nv)
    return ids


def _find_host_path_leaks(obj: Any, path: str = "", *, limit: int = 5) -> list[str]:
    """Recursively detect host-private filesystem paths anywhere in a serialized record."""
    hits: list[str] = []

    def _walk(node: Any, cur_path: str) -> None:
        if len(hits) >= limit:
            return
        if isinstance(node, str):
            if _HOST_PATH_RE.search(node):
                hits.append(cur_path or "<root>")
        elif isinstance(node, Mapping):
            for k, v in node.items():
                if len(hits) >= limit:
                    return
                ks = str(k)
                child = f"{cur_path}.{ks}" if cur_path else ks
                if _HOST_PATH_RE.search(ks):
                    hits.append(f"{child}[key]")
                _walk(v, child)
        elif isinstance(node, (list, tuple)):
            for i, item in enumerate(node):
                if len(hits) >= limit:
                    return
                _walk(item, f"{cur_path}[{i}]")

    _walk(obj, path)
    return hits


def _check_source_and_license(
    record: Mapping[str, Any],
    *,
    sample_id: str,
    track: str,
    findings: list[str],
) -> None:
    source = str(record.get("source_dataset") or "").lower()
    for bad in REJECTED_SOURCE_PATTERNS:
        if bad in source:
            findings.append(
                f"[L5:rejected_source] {track}:{sample_id} uses rejected source '{source}'"
            )
    if ".pkl" in source or str(record.get("repo_relpath") or "").lower().endswith(".pkl"):
        findings.append(
            f"[L5:unsafe_pickle] {track}:{sample_id} references untrusted .pkl artifact"
        )

    lk = _extract_leakage_dict(record)
    lic = (
        record.get("upstream_repo_license")
        or record.get("rule_license")
        or lk.get("source_license")
        or record.get("source_license")
    )
    lic_str = str(lic).strip() if lic is not None else ""
    redacted = bool(record.get("redacted_upstream", False))

    if track == TrackName.REPO_PATCH.value:
        if not lic_str or lic_str not in PERMISSIVE_SPDX_ALLOWLIST:
            findings.append(
                f"[L5:non_permissive_code_license] {track}:{sample_id} "
                f"has missing or non-permissive upstream license '{lic_str or 'MISSING'}' "
                f"(allowed: {sorted(PERMISSIVE_SPDX_ALLOWLIST)})"
            )
    elif track == TrackName.SEMGREP_RULES.value:
        if not redacted:
            if not lic_str or lic_str not in PERMISSIVE_SPDX_ALLOWLIST:
                findings.append(
                    f"[L5:semgrep_rule_license] {track}:{sample_id} has missing or non-permissive "
                    f"license '{lic_str or 'MISSING'}' without redacted_upstream=True"
                )
        else:
            # Non-redistributable auxiliary rules must never persist verbatim upstream text.
            if str(record.get("test_fixture_content") or "").strip():
                findings.append(
                    f"[L5:semgrep_redaction_violation] {track}:{sample_id} "
                    "has redacted_upstream=True "
                    "but retains non-empty test_fixture_content"
                )
    elif lic_str and lic_str not in METADATA_LICENSE_ALLOWLIST:
        findings.append(f"[L5:unapproved_license] {track}:{sample_id} has license '{lic_str}'")

    meta = record.get("metadata")
    if isinstance(meta, Mapping):
        for bad_k in FORBIDDEN_LEAK_METADATA_KEYS:
            if bad_k in meta:
                findings.append(
                    f"[L5:fix_derived_feature_leak] {track}:{sample_id} "
                    f"exposes forbidden key '{bad_k}'"
                )

    # Guard against accidental local macOS/Linux/Windows host-path privacy leaks anywhere in record.
    for leak_field in _find_host_path_leaks(record):
        findings.append(
            f"[L5:host_path_leak] {track}:{sample_id} field '{leak_field}' contains host path"
        )


def scrub_against_heldout(
    candidates: list[dict[str, Any]],
    *,
    blocked_repo_slugs: set[str],
    blocked_project_names: set[str],
    blocked_vuln_ids: set[str],
    heldout_sha256s: set[str] | None = None,
    heldout_minhashes: list[tuple[str, MinHash]] | None = None,
    split: SplitName = SplitName.TRAIN,
    train_date_max: str = "2024-12-31",
    calib_date_min: str = "2025-01-01",
    calib_date_max: str = "2025-06-30",
    num_perm: int = 128,
    jaccard_threshold: float = 0.80,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Deterministically drop any candidate sample violating Layers 1-5 against held-out sets."""
    kept: list[dict[str, Any]] = []
    dropped: dict[str, int] = defaultdict(int)
    seen_sha: set[str] = set()
    held_sha = heldout_sha256s or set()

    lsh: MinHashLSH | None = None
    if heldout_minhashes:
        lsh = MinHashLSH(threshold=jaccard_threshold, num_perm=num_perm)
        for hid, hmh in heldout_minhashes:
            try:
                lsh.insert(hid, hmh)
            except ValueError:
                pass

    for rec in candidates:
        lk = _extract_leakage_dict(rec)
        repo_slug = normalize_repo_slug(lk.get("repo_slug") or rec.get("repo_url"))
        proj = normalize_project_name(repo_slug, lk.get("project_name"))
        vids = _extract_record_vuln_ids(rec)

        if repo_slug and repo_slug in blocked_repo_slugs:
            dropped["blocked_repo_slug"] += 1
            continue
        if proj and proj in blocked_project_names:
            dropped["blocked_project_name"] += 1
            continue
        if vids & blocked_vuln_ids:
            dropped["blocked_vuln_id"] += 1
            continue

        pub_date = extract_date_prefix(lk.get("published_date"))
        if pub_date:
            if split == SplitName.TRAIN and pub_date > train_date_max:
                dropped["temporal_after_train_cutoff"] += 1
                continue
            if split == SplitName.CALIBRATION and not (
                calib_date_min <= pub_date <= calib_date_max
            ):
                dropped["temporal_outside_calib_window"] += 1
                continue

        # Rule-date monotonicity check when present in metadata.
        meta = rec.get("metadata") if isinstance(rec.get("metadata"), Mapping) else {}
        rule_date = extract_date_prefix(meta.get("rule_first_seen"))
        if rule_date and pub_date and rule_date > pub_date:
            dropped["rule_postdates_advisory"] += 1
            continue

        text = extract_record_text_for_dedup(rec)
        canon = canonicalize_code(text)
        c_sha = sha256_text(canon) if canon else ""
        if c_sha and (c_sha in held_sha or c_sha in seen_sha):
            dropped["exact_sha256_dup"] += 1
            continue

        if lsh is not None and canon:
            mh = compute_minhash(text, num_perm=num_perm)
            if lsh.query(mh):
                dropped["minhash_near_dup"] += 1
                continue

        if c_sha:
            seen_sha.add(c_sha)
        kept.append(rec)

    return kept, dict(dropped)


def audit_splits(
    split_records: Mapping[tuple[TrackName, SplitName], list[dict[str, Any]]],
    *,
    external_blocked_repos: Iterable[str] = (),
    external_blocked_cves: Iterable[str] = (),
    alias_groups: Iterable[Iterable[str]] = (),
    file_entries: list[SplitFileEntry] | None = None,
    temporal_cutoff_train_max: str = "2024-12-31",
    temporal_cutoff_calib_max: str = "2025-06-30",
    minhash_num_perm: int = 128,
    minhash_jaccard_threshold: float = 0.80,
    enforce_strict_temporal: bool = True,
    raise_on_fail: bool = True,
) -> tuple[SplitManifest, dict[str, Any]]:
    """Run all 5 anti-leakage + licensing gates across all tracks and splits."""
    findings: list[str] = []
    generic_slug_warnings: set[str] = set()

    # Collect global held-out sets across ALL tracks simultaneously.
    heldout_repos: set[str] = {
        r for raw in external_blocked_repos if (r := normalize_repo_slug(raw))
    }
    heldout_projects: set[str] = set()
    heldout_seed_vulns: set[str] = {
        v for raw in external_blocked_cves if (v := normalize_vuln_id(raw))
    }

    calib_repos: set[str] = set()
    calib_projects: set[str] = set()
    calib_seed_vulns: set[str] = set()

    heldout_sha_map: dict[str, str] = {}
    calib_sha_map: dict[str, str] = {}

    lsh_heldout = MinHashLSH(threshold=minhash_jaccard_threshold, num_perm=minhash_num_perm)
    lsh_calib = MinHashLSH(threshold=minhash_jaccard_threshold, num_perm=minhash_num_perm)

    per_track_counts: dict[str, dict[str, int]] = defaultdict(dict)
    rule_monotonicity_violations = 0
    temporal_violations = 0
    repo_overlaps = 0
    project_overlaps = 0
    vuln_overlaps = 0
    exact_sha_overlaps = 0
    minhash_overlaps = 0
    combined_alias_groups: list[list[str]] = [list(g) for g in alias_groups]

    # Pass 1: Index heldout_test and calibration globally & run Layer 5 compliance on all rows.
    for (track, split), records in split_records.items():
        per_track_counts[track.value][split.value] = len(records)
        for idx, rec in enumerate(records):
            sid = str(rec.get("sample_id") or f"{track.value}:{split.value}:{idx}")
            _check_source_and_license(rec, sample_id=sid, track=track.value, findings=findings)

            lk = _extract_leakage_dict(rec)
            repo_slug = normalize_repo_slug(lk.get("repo_slug") or rec.get("repo_url"))
            proj = normalize_project_name(repo_slug, lk.get("project_name"))
            vids = _extract_record_vuln_ids(rec)
            if len(vids) >= 2:
                combined_alias_groups.append(sorted(vids))
            pub_date = extract_date_prefix(lk.get("published_date"))
            meta = rec.get("metadata") if isinstance(rec.get("metadata"), Mapping) else {}
            rule_date = extract_date_prefix(meta.get("rule_first_seen"))

            if rule_date and pub_date and rule_date > pub_date:
                rule_monotonicity_violations += 1
                findings.append(
                    f"[L3:rule_postdates_advisory] {track.value}:{split.value}:{sid} "
                    f"rule_first_seen={rule_date} > advisory_published={pub_date}"
                )

            if enforce_strict_temporal and pub_date and not meta.get("external_fixed_benchmark"):
                if split == SplitName.TRAIN and pub_date > temporal_cutoff_train_max:
                    temporal_violations += 1
                    findings.append(
                        f"[L3:temporal_train] {track.value}:{sid} "
                        f"date={pub_date} > {temporal_cutoff_train_max}"
                    )
                elif split == SplitName.CALIBRATION and (
                    pub_date <= temporal_cutoff_train_max or pub_date > temporal_cutoff_calib_max
                ):
                    temporal_violations += 1
                    findings.append(
                        f"[L3:temporal_calib] {track.value}:{sid} date={pub_date} outside "
                        f"({temporal_cutoff_train_max}, {temporal_cutoff_calib_max}]"
                    )
                elif split == SplitName.HELDOUT_TEST and pub_date <= temporal_cutoff_calib_max:
                    temporal_violations += 1
                    findings.append(
                        f"[L3:temporal_heldout] {track.value}:{sid} "
                        f"date={pub_date} <= {temporal_cutoff_calib_max}"
                    )

            text = extract_record_text_for_dedup(rec)
            canon = canonicalize_code(text)
            c_sha = sha256_text(canon) if canon else ""
            key_tag = f"{track.value}:{split.value}:{sid}"

            if split == SplitName.HELDOUT_TEST:
                if repo_slug:
                    heldout_repos.add(repo_slug)
                if proj:
                    heldout_projects.add(proj)
                    if proj in GENERIC_PROJECT_SLUGS:
                        generic_slug_warnings.add(proj)
                heldout_seed_vulns.update(vids)
                if c_sha:
                    heldout_sha_map.setdefault(c_sha, key_tag)
                if canon:
                    try:
                        lsh_heldout.insert(
                            key_tag, compute_minhash(text, num_perm=minhash_num_perm)
                        )
                    except ValueError:
                        pass
            elif split == SplitName.CALIBRATION:
                if repo_slug:
                    calib_repos.add(repo_slug)
                if proj:
                    calib_projects.add(proj)
                    if proj in GENERIC_PROJECT_SLUGS:
                        generic_slug_warnings.add(proj)
                calib_seed_vulns.update(vids)
                if c_sha:
                    calib_sha_map.setdefault(c_sha, key_tag)
                if canon:
                    try:
                        lsh_calib.insert(key_tag, compute_minhash(text, num_perm=minhash_num_perm))
                    except ValueError:
                        pass

    for raw_r in heldout_repos:
        p = normalize_project_name(raw_r)
        if p:
            heldout_projects.add(p)
            if p in GENERIC_PROJECT_SLUGS:
                generic_slug_warnings.add(p)

    heldout_vulns = build_alias_closure(heldout_seed_vulns, combined_alias_groups)
    calib_vulns = build_alias_closure(calib_seed_vulns, combined_alias_groups)

    # Pass 2: Check train against (calib U heldout) AND calib against heldout.
    for (track, split), records in split_records.items():
        if split == SplitName.HELDOUT_TEST:
            continue
        target_repos = heldout_repos | (calib_repos if split == SplitName.TRAIN else set())
        target_projects = heldout_projects | (calib_projects if split == SplitName.TRAIN else set())
        target_vulns = heldout_vulns | (calib_vulns if split == SplitName.TRAIN else set())
        target_sha_maps = [heldout_sha_map] + ([calib_sha_map] if split == SplitName.TRAIN else [])
        target_lshs = [("heldout", lsh_heldout)] + (
            [("calib", lsh_calib)] if split == SplitName.TRAIN else []
        )

        for idx, rec in enumerate(records):
            sid = str(rec.get("sample_id") or f"{track.value}:{split.value}:{idx}")
            lk = _extract_leakage_dict(rec)
            repo_slug = normalize_repo_slug(lk.get("repo_slug") or rec.get("repo_url"))
            proj = normalize_project_name(repo_slug, lk.get("project_name"))
            vids = _extract_record_vuln_ids(rec)

            if repo_slug and repo_slug in target_repos:
                repo_overlaps += 1
                findings.append(
                    f"[L1:repo_overlap] {track.value}:{split.value}:{sid} repo='{repo_slug}'"
                )
            elif proj and proj in target_projects:
                project_overlaps += 1
                findings.append(
                    f"[L1:project_overlap] {track.value}:{split.value}:{sid} project='{proj}'"
                )

            hit_vulns = sorted(vids & target_vulns)
            if hit_vulns:
                vuln_overlaps += 1
                findings.append(
                    f"[L2:cve_alias_overlap] {track.value}:{split.value}:{sid} vulns={hit_vulns}"
                )

            text = extract_record_text_for_dedup(rec)
            canon = canonicalize_code(text)
            c_sha = sha256_text(canon) if canon else ""
            if c_sha:
                matched_exact = next((m[c_sha] for m in target_sha_maps if c_sha in m), None)
                if matched_exact:
                    exact_sha_overlaps += 1
                    findings.append(
                        f"[L4:exact_sha256_overlap] {track.value}:{split.value}:{sid} "
                        f"== {matched_exact}"
                    )
                    continue
            if canon:
                mh = compute_minhash(text, num_perm=minhash_num_perm)
                for lbl, lsh in target_lshs:
                    hits = lsh.query(mh)
                    if hits:
                        minhash_overlaps += 1
                        findings.append(
                            f"[L4:minhash_near_dup] {track.value}:{split.value}:{sid} "
                            f"~ ({lbl}) {hits[:2]}"
                        )
                        break

    passed = len(findings) == 0
    manifest = SplitManifest(
        created_at_cst=now_cst_iso(),
        temporal_cutoff_train_max=temporal_cutoff_train_max,
        temporal_cutoff_calib_max=temporal_cutoff_calib_max,
        minhash_num_perm=minhash_num_perm,
        minhash_jaccard_threshold=minhash_jaccard_threshold,
        blocked_repo_slugs=sorted(heldout_repos),
        blocked_project_names=sorted(heldout_projects),
        blocked_cve_ids=sorted(heldout_vulns),
        generic_slug_warnings=sorted(generic_slug_warnings),
        files=file_entries or [],
        audit_passed=passed,
        audit_findings=findings,
    )
    report: dict[str, Any] = {
        "audited_at_cst": now_cst_iso(),
        "audit_passed": passed,
        "per_track_counts": dict(per_track_counts),
        "assertions": {
            "repo_overlaps": repo_overlaps,
            "project_overlaps": project_overlaps,
            "cve_alias_overlaps": vuln_overlaps,
            "temporal_violations": temporal_violations,
            "rule_monotonicity_violations": rule_monotonicity_violations,
            "exact_sha256_overlaps": exact_sha_overlaps,
            "minhash_near_dup_overlaps": minhash_overlaps,
            "total_findings": len(findings),
        },
        "global_blocklist_sizes": {
            "blocked_repo_slugs": len(heldout_repos),
            "blocked_project_names": len(heldout_projects),
            "blocked_cve_ids": len(heldout_vulns),
        },
        "generic_slug_warnings": sorted(generic_slug_warnings),
        "findings_preview": findings[:50],
    }

    if raise_on_fail and not passed:
        raise SplitAuditError(findings, report)
    return manifest, report


def audit_splits_manifest(
    root_dir: str | Path,
    manifest_entries: list[SplitFileEntry],
    *,
    external_blocked_repos: Iterable[str] = (),
    external_blocked_cves: Iterable[str] = (),
    alias_groups: Iterable[Iterable[str]] = (),
    out_manifest_path: str | Path | None = None,
    out_report_path: str | Path | None = None,
    raise_on_fail: bool = True,
) -> tuple[SplitManifest, dict[str, Any]]:
    """Load split JSONL files from disk, recompute SHA-256 checksums, audit, and persist reports."""
    base = Path(root_dir)
    split_records: dict[tuple[TrackName, SplitName], list[dict[str, Any]]] = {}
    verified_entries: list[SplitFileEntry] = []

    for entry in manifest_entries:
        rel = Path(entry.relpath)
        if rel.is_absolute():
            raise SplitAuditError([f"[L5:absolute_relpath] SplitFileEntry must be relative: {rel}"])
        full_path = base / rel
        if not full_path.exists():
            raise SplitAuditError([f"[L5:missing_split_file] Missing file: {entry.relpath}"])
        rows = list(iter_jsonl(full_path))
        actual_sha = sha256_file(full_path)
        split_records[(entry.track, entry.split)] = rows
        verified_entries.append(
            entry.model_copy(update={"row_count": len(rows), "sha256": actual_sha})
        )

    manifest, report = audit_splits(
        split_records,
        external_blocked_repos=external_blocked_repos,
        external_blocked_cves=external_blocked_cves,
        alias_groups=alias_groups,
        file_entries=verified_entries,
        raise_on_fail=False,
    )

    if out_manifest_path is not None:
        atomic_write_json(out_manifest_path, manifest)
    if out_report_path is not None:
        atomic_write_json(out_report_path, report)

    if raise_on_fail and not manifest.audit_passed:
        raise SplitAuditError(manifest.audit_findings, report)
    return manifest, report


def run_split_audit(
    data_dir: str | Path = Path("data/cache/splits"),
    out_manifest: str | Path = Path("data/manifests/splits_manifest.json"),
    jaccard_threshold: float = 0.80,
    *,
    root_dir: str | Path | None = None,
    blocklist_path: str | Path | None = None,
) -> SplitManifest:
    """CLI entrypoint for `tenon audit-splits`: scan `<data_dir>/<track>/<split>.jsonl`."""
    import json

    base = Path(root_dir) if root_dir is not None else Path.cwd()
    ddir = Path(data_dir)
    if not ddir.is_absolute():
        ddir = base / ddir
    out_m = Path(out_manifest)
    if not out_m.is_absolute():
        out_m = base / out_m
    out_r = out_m.parent / "audit_report.json"

    ext_repos: list[str] = []
    ext_cves: list[str] = []
    ext_alias_groups: list[list[str]] = []
    bl_path = (
        Path(blocklist_path)
        if blocklist_path
        else (base / "data/manifests/global_heldout_blocklist.json")
    )
    if bl_path.exists():
        bl = json.loads(bl_path.read_text(encoding="utf-8"))
        ext_repos = list(bl.get("blocked_repo_slugs") or [])
        ext_cves = list(bl.get("blocked_cve_ids") or [])
        ext_alias_groups = [
            list(g) for g in (bl.get("alias_groups") or []) if isinstance(g, list) and len(g) >= 2
        ]

    entries: list[SplitFileEntry] = []
    for track in TrackName:
        for split in SplitName:
            fpath = ddir / track.value / f"{split.value}.jsonl"
            if not fpath.exists():
                continue
            relpath = fpath.relative_to(base).as_posix()
            rows = list(iter_jsonl(fpath))
            sources = sorted({str(r["source_dataset"]) for r in rows if r.get("source_dataset")})
            licenses: set[str] = set()
            for r in rows:
                lk = r.get("leakage") if isinstance(r.get("leakage"), dict) else {}
                lic = (
                    r.get("upstream_repo_license")
                    or r.get("rule_license")
                    or lk.get("source_license")
                    or r.get("source_license")
                )
                if lic:
                    licenses.add(str(lic))
            entries.append(
                SplitFileEntry(
                    track=track,
                    split=split,
                    relpath=relpath,
                    row_count=len(rows),
                    sha256=sha256_file(fpath),
                    source_datasets=sources,
                    licenses=sorted(licenses),
                )
            )

    split_records: dict[tuple[TrackName, SplitName], list[dict[str, Any]]] = {
        (e.track, e.split): list(iter_jsonl(base / e.relpath)) for e in entries
    }
    manifest, report = audit_splits(
        split_records,
        external_blocked_repos=ext_repos,
        external_blocked_cves=ext_cves,
        alias_groups=ext_alias_groups,
        file_entries=entries,
        minhash_jaccard_threshold=jaccard_threshold,
        raise_on_fail=False,
    )
    atomic_write_json(out_m, manifest)
    atomic_write_json(out_r, report)
    return manifest
