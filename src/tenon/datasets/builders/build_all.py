from __future__ import annotations

from pathlib import Path
from typing import Any

from tenon.core.io_utils import atomic_write_json, atomic_write_jsonl, sha256_file
from tenon.core.schemas import SplitFileEntry, SplitName, TrackName
from tenon.core.time_utils import now_cst_iso
from tenon.datasets.audit_splits import (
    audit_splits_manifest,
    build_alias_closure,
    canonicalize_code,
    compute_minhash,
    extract_record_text_for_dedup,
    scrub_against_heldout,
)
from tenon.datasets.builders.blocklist_builder import build_global_blocklist
from tenon.datasets.builders.track_a_sast import build_track_a_splits
from tenon.datasets.builders.track_b_vex import build_track_b_splits
from tenon.datasets.builders.track_c_patch import build_track_c_splits
from tenon.datasets.builders.track_d1_semgrep import build_track_d1_splits
from tenon.datasets.builders.track_d2_agent import build_track_d2_splits
from tenon.datasets.builders.track_e_guardrails import (
    build_track_e1_coding_guardrail,
    build_track_e2_safety_guardrail,
)


def _to_dicts(items: list[Any]) -> list[dict[str, Any]]:
    return [x.model_dump(mode="json") if hasattr(x, "model_dump") else dict(x) for x in items]


def _collect_sources_and_licenses(rows: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
    sources: set[str] = set()
    licenses: set[str] = set()
    for r in rows:
        if r.get("source_dataset"):
            sources.add(str(r["source_dataset"]))
        lk = r.get("leakage") if isinstance(r.get("leakage"), dict) else {}
        lic = (
            r.get("upstream_repo_license")
            or r.get("rule_license")
            or lk.get("source_license")
            or r.get("source_license")
        )
        if lic:
            licenses.add(str(lic))
    return sorted(sources), sorted(licenses)


def build_all_datasets(root_dir: str | Path | None = None) -> dict[str, Any]:
    """Fetch, build, reference-verify, scrub, and 5-layer audit ALL Tracks A-E."""
    base = Path(root_dir) if root_dir is not None else Path.cwd()
    raw_dir = base / "data/raw"
    splits_dir = base / "data/cache/splits"
    manifests_dir = base / "data/manifests"
    raw_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)

    # 1. Global external held-out blocklist (VEX-Bench + SastBench + CWE-Bench-Java + PatchEval).
    print("[build_all] 1/7 Building global external held-out blocklist...", flush=True)
    blocklist = build_global_blocklist(raw_dir, manifests_dir / "global_heldout_blocklist.json")
    ext_repos = set(blocklist["blocked_repo_slugs"])
    ext_projects = set(blocklist["blocked_project_names"])
    ext_cves = set(blocklist["blocked_cve_ids"])

    # 2. Build all 7 tracks from real verified sources.
    print("[build_all] 2/7 Building Track A (SAST triage)...", flush=True)
    track_a = build_track_a_splits(raw_dir, blocked_repos=ext_repos, blocked_projects=ext_projects)
    print("[build_all] 3/7 Building Track B (VEX reachability)...", flush=True)
    track_b, alias_groups = build_track_b_splits(raw_dir, blocked_cves=ext_cves)
    # Persist CVE/GHSA/GO/PYSEC alias groups into global blocklist for standalone CLI audit.
    dedup_aliases = sorted({tuple(sorted(set(g))) for g in alias_groups if len(g) >= 2})
    blocklist["alias_groups"] = [list(g) for g in dedup_aliases]
    atomic_write_json(manifests_dir / "global_heldout_blocklist.json", blocklist)
    print("[build_all] 4/7 Building Track C (RepoPatch 2-way execution verified)...", flush=True)
    track_c, track_c_refs = build_track_c_splits(raw_dir)
    print("[build_all] 5/7 Building Track D1 (Semgrep rules live verified)...", flush=True)
    track_d1, track_d1_refs = build_track_d1_splits(raw_dir)
    print("[build_all] 6/7 Building Track D2 (AuditAgent 84-tool bench)...", flush=True)
    track_d2 = build_track_d2_splits()
    print("[build_all] 7/7 Building Track E1 & E2 (EvalPlus + JBB/XSTest)...", flush=True)
    track_e1 = build_track_e1_coding_guardrail(raw_dir)
    track_e2 = build_track_e2_safety_guardrail(raw_dir)

    all_tracks: dict[TrackName, dict[SplitName, list[dict[str, Any]]]] = {
        TrackName.SAST_TRIAGE: {s: _to_dicts(v) for s, v in track_a.items()},
        TrackName.VEX_REACHABILITY: {s: _to_dicts(v) for s, v in track_b.items()},
        TrackName.REPO_PATCH: {s: _to_dicts(v) for s, v in track_c.items()},
        TrackName.SEMGREP_RULES: {s: _to_dicts(v) for s, v in track_d1.items()},
        TrackName.AGENT_STABILITY: {s: _to_dicts(v) for s, v in track_d2.items()},
        TrackName.CODING_GUARDRAIL: {s: _to_dicts(v) for s, v in track_e1.items()},
        TrackName.SAFETY_GUARDRAIL: {s: _to_dicts(v) for s, v in track_e2.items()},
    }

    # 3. Cross-track exact + MinHash scrub of train/calib against ALL heldout_test records.
    heldout_shas: set[str] = set()
    heldout_mhs = []
    heldout_vulns = build_alias_closure(ext_cves, alias_groups)
    for tname, tsplits in all_tracks.items():
        for rec in tsplits.get(SplitName.HELDOUT_TEST, []):
            txt = extract_record_text_for_dedup(rec)
            canon = canonicalize_code(txt)
            if canon:
                from tenon.core.io_utils import sha256_text

                heldout_shas.add(sha256_text(canon))
                heldout_mhs.append((f"{tname.value}:{rec.get('sample_id')}", compute_minhash(txt)))

    scrub_stats: dict[str, dict[str, int]] = {}
    for tname, tsplits in all_tracks.items():
        if SplitName.CALIBRATION in tsplits:
            kept_c, drop_c = scrub_against_heldout(
                tsplits[SplitName.CALIBRATION],
                blocked_repo_slugs=ext_repos,
                blocked_project_names=ext_projects,
                blocked_vuln_ids=heldout_vulns,
                heldout_sha256s=heldout_shas,
                heldout_minhashes=heldout_mhs,
                split=SplitName.CALIBRATION,
            )
            tsplits[SplitName.CALIBRATION] = kept_c
            if drop_c:
                scrub_stats[f"{tname.value}:calibration"] = drop_c

        if SplitName.TRAIN in tsplits:
            # Also dedup train against calibration.
            calib_shas = set(heldout_shas)
            calib_mhs = list(heldout_mhs)
            for rec in tsplits.get(SplitName.CALIBRATION, []):
                txt = extract_record_text_for_dedup(rec)
                canon = canonicalize_code(txt)
                if canon:
                    from tenon.core.io_utils import sha256_text

                    calib_shas.add(sha256_text(canon))
                    calib_mhs.append(
                        (f"calib:{tname.value}:{rec.get('sample_id')}", compute_minhash(txt))
                    )
            kept_t, drop_t = scrub_against_heldout(
                tsplits[SplitName.TRAIN],
                blocked_repo_slugs=ext_repos,
                blocked_project_names=ext_projects,
                blocked_vuln_ids=heldout_vulns,
                heldout_sha256s=calib_shas,
                heldout_minhashes=calib_mhs,
                split=SplitName.TRAIN,
            )
            tsplits[SplitName.TRAIN] = kept_t
            if drop_t:
                scrub_stats[f"{tname.value}:train"] = drop_t

    # 4. Write all JSONL splits under gitignored `data/cache/splits/` with relative manifest paths.
    entries: list[SplitFileEntry] = []
    for tname, tsplits in all_tracks.items():
        for sname, rows in tsplits.items():
            if not rows:
                continue
            relpath = f"data/cache/splits/{tname.value}/{sname.value}.jsonl"
            full_path = base / relpath
            atomic_write_jsonl(full_path, rows)
            sources, licenses = _collect_sources_and_licenses(rows)
            entries.append(
                SplitFileEntry(
                    track=tname,
                    split=sname,
                    relpath=relpath,
                    row_count=len(rows),
                    sha256=sha256_file(full_path),
                    source_datasets=sources,
                    licenses=licenses,
                )
            )

    # Persist lightweight reference oracle metadata (gitignored under data/cache/).
    atomic_write_json(
        base / "data/cache/reference_oracles.json",
        {
            "generated_at_cst": now_cst_iso(),
            "track_c_verified_count": len(track_c_refs),
            "track_d1_verified_count": len(track_d1_refs),
            "track_c_ref_diffs": track_c_refs,
            "track_d1_ref_rules": track_d1_refs,
        },
    )

    # 5. Run strict 5-layer anti-leakage + licensing audit gate!
    manifest, audit_report = audit_splits_manifest(
        base,
        entries,
        external_blocked_repos=ext_repos,
        external_blocked_cves=ext_cves,
        alias_groups=alias_groups,
        out_manifest_path=manifests_dir / "splits_manifest.json",
        out_report_path=manifests_dir / "audit_report.json",
        raise_on_fail=True,
    )

    summary = {
        "built_at_cst": now_cst_iso(),
        "audit_passed": manifest.audit_passed,
        "scrub_stats": scrub_stats,
        "reference_oracle_sanity": {
            "track_c_repo_patch_2way_verified": len(track_c_refs),
            "track_d1_semgrep_rules_verified": len(track_d1_refs),
        },
        "counts": audit_report["per_track_counts"],
        "assertions": audit_report["assertions"],
    }
    atomic_write_json(manifests_dir / "build_summary.json", summary)
    return summary


if __name__ == "__main__":
    import json

    result = build_all_datasets()
    print(json.dumps(result, indent=2, ensure_ascii=False))
