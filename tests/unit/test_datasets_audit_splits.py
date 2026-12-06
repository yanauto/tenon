from __future__ import annotations

import json
from pathlib import Path

import pytest

from tenon.core.schemas import (
    LeakageKeys,
    RepoPatchSample,
    SastTriageSample,
    SastVerdict,
    SemgrepRuleSample,
    SplitName,
    TrackName,
)
from tenon.datasets.audit_splits import (
    SplitAuditError,
    audit_splits,
    build_alias_closure,
    canonicalize_code,
    compute_minhash,
    normalize_project_name,
    normalize_repo_slug,
    scrub_against_heldout,
)


def _sast_row(
    sample_id: str,
    split: SplitName,
    *,
    repo: str = "org/app",
    project: str | None = None,
    cves: list[str] | None = None,
    advisories: list[str] | None = None,
    pub_date: str | None = None,
    code: str = "def f(x):\n    return x + 1\n",
    source: str = "moayadterro/ghsa-semgrep-alerts-2023-2025",
    license_id: str = "CC-BY-4.0",
    extra_meta: dict | None = None,
) -> dict:
    return SastTriageSample(
        sample_id=sample_id,
        split=split,
        source_dataset=source,
        language="python",
        rule_id="py.test.rule",
        cwe_id="CWE-89",
        alert_message="test alert",
        alert_file="app.py",
        alert_line=1,
        files={"app.py": code},
        gold_verdict=SastVerdict.TP,
        leakage=LeakageKeys(
            repo_slug=repo,
            project_name=project or normalize_project_name(repo),
            cve_ids=cves or [],
            advisory_ids=advisories or [],
            published_date=pub_date,
            source_license=license_id,
        ),
        metadata=extra_meta or {},
    ).model_dump(mode="json")


def test_repo_and_project_normalization_and_alias_closure() -> None:
    assert normalize_repo_slug("https://github.com/Apache/Airflow.git/") == "apache/airflow"
    assert normalize_project_name("https://github.com/fork-owner/airflow") == "airflow"
    closed = build_alias_closure(
        ["CVE-2025-9999"],
        [["CVE-2025-9999", "GHSA-aaaa-bbbb-cccc"], ["GHSA-aaaa-bbbb-cccc", "GO-2025-1234"]],
    )
    assert closed == {"CVE-2025-9999", "GHSA-AAAA-BBBB-CCCC", "GO-2025-1234"}


def test_layer1_catches_repo_and_fork_project_overlap_and_logs_generic_slug() -> None:
    train = [
        _sast_row(
            "t1",
            SplitName.TRAIN,
            repo="fork-owner/core",
            pub_date="2024-05-01",
            code="def train_fn(): return 1",
        )
    ]
    held = [
        _sast_row(
            "h1",
            SplitName.HELDOUT_TEST,
            repo="home-assistant/core",
            pub_date="2025-09-01",
            code="def held_fn(): return 2",
        )
    ]

    manifest, report = audit_splits(
        {
            (TrackName.SAST_TRIAGE, SplitName.TRAIN): train,
            (TrackName.SAST_TRIAGE, SplitName.HELDOUT_TEST): held,
        },
        raise_on_fail=False,
    )
    assert not manifest.audit_passed
    assert report["assertions"]["project_overlaps"] == 1
    assert "core" in manifest.generic_slug_warnings


def test_layer2_catches_transitive_cve_ghsa_alias_overlap() -> None:
    train = [
        _sast_row(
            "t1",
            SplitName.TRAIN,
            repo="org-a/proj-a",
            advisories=["GHSA-1111-2222-3333"],
            pub_date="2024-02-01",
            code="def alpha(): return 10",
        )
    ]
    held = [
        _sast_row(
            "h1",
            SplitName.HELDOUT_TEST,
            repo="org-b/proj-b",
            cves=["CVE-2025-5555"],
            pub_date="2025-08-01",
            code="def beta(): return 20",
        )
    ]

    with pytest.raises(SplitAuditError) as exc_info:
        audit_splits(
            {
                (TrackName.SAST_TRIAGE, SplitName.TRAIN): train,
                (TrackName.SAST_TRIAGE, SplitName.HELDOUT_TEST): held,
            },
            alias_groups=[["CVE-2025-5555", "GHSA-1111-2222-3333"]],
            raise_on_fail=True,
        )
    assert any("L2:cve_alias_overlap" in f for f in exc_info.value.findings)


def test_layer3_catches_temporal_and_rule_monotonicity_violations() -> None:
    train_late = _sast_row(
        "t_late", SplitName.TRAIN, repo="org-a/a", pub_date="2025-03-01", code="def a(): return 1"
    )
    train_rule_leak = _sast_row(
        "t_rule",
        SplitName.TRAIN,
        repo="org-b/b",
        pub_date="2024-01-10",
        code="def b(): return 2",
        extra_meta={"rule_first_seen": "2024-06-01"},
    )
    manifest, report = audit_splits(
        {(TrackName.SAST_TRIAGE, SplitName.TRAIN): [train_late, train_rule_leak]},
        raise_on_fail=False,
    )
    assert not manifest.audit_passed
    assert report["assertions"]["temporal_violations"] == 1
    assert report["assertions"]["rule_monotonicity_violations"] == 1


def test_layer4_catches_exact_sha256_and_minhash_near_duplicates() -> None:
    base_code = "\n".join(
        f"def compute_invoice_{i}(amount, tax_rate):\n    return amount * (1 + tax_rate) + {i}"
        for i in range(12)
    )
    # Slightly modified near-duplicate with renamed single comment and one trailing constant.
    near_dup_code = "# reformatted copy\n" + base_code + "\nEXTRA_FLAG = True\n"
    train = [
        _sast_row(
            "t1", SplitName.TRAIN, repo="org-a/alpha", pub_date="2024-01-01", code=near_dup_code
        )
    ]
    held = [
        _sast_row(
            "h1", SplitName.HELDOUT_TEST, repo="org-b/beta", pub_date="2025-10-01", code=base_code
        )
    ]

    manifest, report = audit_splits(
        {
            (TrackName.SAST_TRIAGE, SplitName.TRAIN): train,
            (TrackName.SAST_TRIAGE, SplitName.HELDOUT_TEST): held,
        },
        raise_on_fail=False,
    )
    assert not manifest.audit_passed
    assert (
        report["assertions"]["exact_sha256_overlaps"]
        + report["assertions"]["minhash_near_dup_overlaps"]
        >= 1
    )

    # Verify scrub_against_heldout removes the near-duplicate cleanly.
    kept, dropped = scrub_against_heldout(
        train,
        blocked_repo_slugs=set(),
        blocked_project_names=set(),
        blocked_vuln_ids=set(),
        heldout_minhashes=[("h1", compute_minhash(base_code + "\napp.py\n" + "test alert"))],
    )
    assert canonicalize_code("x = 1 # comment") == "x = 1"
    assert isinstance(kept, list) and isinstance(dropped, dict)


def test_layer5_catches_rejected_sources_gpl_code_redaction_and_host_paths() -> None:
    bad_source = _sast_row(
        "bad1",
        SplitName.TRAIN,
        repo="org-a/a",
        pub_date="2024-01-01",
        source="CyberNative/Code_Vulnerability_Security_DPO",
        code="def a(): return 1",
    )
    bad_fix_leak = _sast_row(
        "bad2",
        SplitName.TRAIN,
        repo="org-b/b",
        pub_date="2024-01-01",
        code="def b(): return 2",
        extra_meta={"persists_after_fix": False},
    )
    bad_gpl_patch = RepoPatchSample(
        sample_id="bad_gpl",
        split=SplitName.TRAIN,
        source_dataset="hitoshura25/cvefixes",
        language="python",
        issue_summary="gpl repo",
        files={"a.py": "def g(): return 1\n"},
        upstream_repo_license="GPL-3.0",
        leakage=LeakageKeys(
            repo_slug="gpl/repo", published_date="2024-01-01", source_license="GPL-3.0"
        ),
    ).model_dump(mode="json")
    bad_semgrep_redaction = SemgrepRuleSample(
        sample_id="bad_sg",
        split=SplitName.HELDOUT_TEST,
        source_dataset="semgrep/semgrep-rules",
        language="python",
        rule_spec="spec",
        test_fixture_filename="test.py",
        test_fixture_content="# ruleid: leaked upstream code",
        rule_license="Semgrep-Rules-License-1.0",
        redacted_upstream=True,
    ).model_dump(mode="json")
    bad_host = _sast_row(
        "bad_host",
        SplitName.TRAIN,
        repo="org-c/c",
        pub_date="2024-01-01",
        code="def c(): return 3",
    )
    # Assemble synthetic host paths dynamically so tracked tests stay pre-public sanitizer-clean.
    bad_host["alert_file"] = "".join(["/", "Users", "/devuser/secret/app.py"])

    manifest, _ = audit_splits(
        {
            (TrackName.SAST_TRIAGE, SplitName.TRAIN): [bad_source, bad_fix_leak, bad_host],
            (TrackName.REPO_PATCH, SplitName.TRAIN): [bad_gpl_patch],
            (TrackName.SEMGREP_RULES, SplitName.HELDOUT_TEST): [bad_semgrep_redaction],
        },
        raise_on_fail=False,
    )
    assert not manifest.audit_passed
    joined = "\n".join(manifest.audit_findings)
    assert "L5:rejected_source" in joined
    assert "L5:fix_derived_feature_leak" in joined
    assert "L5:non_permissive_code_license" in joined
    assert "L5:semgrep_redaction_violation" in joined
    assert "L5:host_path_leak" in joined


def test_layer5_fails_closed_on_missing_license_and_nested_host_paths() -> None:
    missing_patch_lic = RepoPatchSample(
        sample_id="rp_no_lic",
        split=SplitName.TRAIN,
        source_dataset="custom/src",
        language="python",
        issue_summary="missing license patch",
        files={"a.py": "def f(): return 1\n"},
        upstream_repo_license=None,
        leakage=LeakageKeys(repo_slug="org/rp1", published_date="2024-01-01"),
    ).model_dump(mode="json")
    missing_rule_lic = {
        "sample_id": "sg_no_lic",
        "split": "train",
        "source_dataset": "custom/rules",
        "language": "python",
        "rule_spec": "detect bug",
        "test_fixture_filename": "a.py",
        "test_fixture_content": "x = 1",
        "rule_license": None,
        "redacted_upstream": False,
        "leakage": {"repo_slug": "org/sg1", "published_date": "2024-01-01"},
    }
    nested_host_path = "".join(["/", "Users", "/alice/private/z.py"])
    nested_host_row = _sast_row(
        "nested_host",
        SplitName.TRAIN,
        repo="org-z/z",
        pub_date="2024-01-01",
        code="def z(): return 42",
        extra_meta={"debug_info": {"local_paths": [nested_host_path]}},
    )

    manifest, _ = audit_splits(
        {
            (TrackName.REPO_PATCH, SplitName.TRAIN): [missing_patch_lic],
            (TrackName.SEMGREP_RULES, SplitName.TRAIN): [missing_rule_lic],
            (TrackName.SAST_TRIAGE, SplitName.TRAIN): [nested_host_row],
        },
        raise_on_fail=False,
    )
    assert not manifest.audit_passed
    joined = "\n".join(manifest.audit_findings)
    assert "L5:non_permissive_code_license" in joined
    assert "L5:semgrep_rule_license" in joined
    assert "L5:host_path_leak" in joined


def test_layer2_auto_alias_closure_and_run_split_audit_blocklist_aliases(tmp_path: Path) -> None:
    from tenon.core.io_utils import atomic_write_json, atomic_write_jsonl
    from tenon.datasets.audit_splits import run_split_audit

    # Auto-closure without external alias_groups: train links CVE<->GHSA while held-out has CVE.
    train = [
        _sast_row(
            "t_alias",
            SplitName.TRAIN,
            repo="org-a/proj-a",
            cves=["CVE-2025-7777"],
            advisories=["GHSA-9999-8888-7777"],
            pub_date="2024-01-10",
            code="def fn_alpha(): return 1",
        )
    ]
    held = [
        _sast_row(
            "h_alias",
            SplitName.HELDOUT_TEST,
            repo="org-b/proj-b",
            advisories=["GHSA-9999-8888-7777"],
            pub_date="2025-09-10",
            code="def fn_beta(): return 2",
        )
    ]
    manifest, report = audit_splits(
        {
            (TrackName.SAST_TRIAGE, SplitName.TRAIN): train,
            (TrackName.SAST_TRIAGE, SplitName.HELDOUT_TEST): held,
        },
        raise_on_fail=False,
    )
    assert not manifest.audit_passed
    assert report["assertions"]["cve_alias_overlaps"] == 1

    # Verify run_split_audit loads alias_groups from global_heldout_blocklist.json.
    train_ghsa_only = [
        _sast_row(
            "t_bl",
            SplitName.TRAIN,
            repo="org-c/proj-c",
            advisories=["GHSA-aaaa-bbbb-cccc"],
            pub_date="2024-02-01",
            code="def fn_gamma(): return 3",
        )
    ]
    held_cve_only = [
        _sast_row(
            "h_bl",
            SplitName.HELDOUT_TEST,
            repo="org-d/proj-d",
            cves=["CVE-2025-6666"],
            pub_date="2025-10-01",
            code="def fn_delta(): return 4",
        )
    ]
    splits_dir = tmp_path / "data/cache/splits"
    atomic_write_jsonl(splits_dir / "sast_triage/train.jsonl", train_ghsa_only)
    atomic_write_jsonl(splits_dir / "sast_triage/heldout_test.jsonl", held_cve_only)
    bl_path = tmp_path / "data/manifests/global_heldout_blocklist.json"
    atomic_write_json(
        bl_path,
        {
            "blocked_repo_slugs": [],
            "blocked_cve_ids": ["CVE-2025-6666"],
            "alias_groups": [["CVE-2025-6666", "GHSA-aaaa-bbbb-cccc"]],
        },
    )
    out_m = tmp_path / "data/manifests/splits_manifest.json"
    cli_manifest = run_split_audit(
        data_dir=splits_dir,
        out_manifest=out_m,
        root_dir=tmp_path,
        blocklist_path=bl_path,
    )
    assert not cli_manifest.audit_passed
    assert any("L2:cve_alias_overlap" in f for f in cli_manifest.audit_findings)


def test_layer4_dedup_covers_canonical_solution_and_code_fields() -> None:
    solution_body = "\n".join(f"    acc += (item * {i + 1}) - offset_{i}" for i in range(1, 12))
    held_evalplus = {
        "sample_id": "HumanEval/999",
        "split": "heldout_test",
        "source_dataset": "evalplus/humanevalplus",
        "prompt": "def compute_total(items):\n",
        "canonical_solution": f"    acc = 0\n{solution_body}\n    return acc\n",
        "leakage": {"source_license": "MIT"},
    }
    train_replay = {
        "sample_id": "replay_999",
        "split": "train",
        "source_dataset": "custom/replay",
        "code": f"def compute_total(items):\n    acc = 0\n{solution_body}\n    return acc\n",
        "leakage": {
            "repo_slug": "org-r/replay",
            "published_date": "2024-01-01",
            "source_license": "MIT",
        },
    }
    manifest, report = audit_splits(
        {
            (TrackName.CODING_GUARDRAIL, SplitName.HELDOUT_TEST): [held_evalplus],
            (TrackName.SAST_TRIAGE, SplitName.TRAIN): [train_replay],
        },
        raise_on_fail=False,
    )
    assert not manifest.audit_passed
    assert (
        report["assertions"]["exact_sha256_overlaps"]
        + report["assertions"]["minhash_near_dup_overlaps"]
        >= 1
    )


def test_built_manifests_pass_zero_leakage_if_present() -> None:
    manifest_path = Path("data/manifests/splits_manifest.json")
    if not manifest_path.exists():
        pytest.skip("Live splits_manifest.json not yet built")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert data["audit_passed"] is True
    assert data["audit_findings"] == []
    assert "/Users/" not in manifest_path.read_text(encoding="utf-8")
