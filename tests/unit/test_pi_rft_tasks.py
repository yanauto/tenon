from __future__ import annotations

import importlib.util
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from tenon.training.pi_trajectory_rft import HeldoutLeakageGuard, PiHarvestTask

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_mod(rel_path: str, name: str) -> Any:
    path = _REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_PREP_MOD = _load_mod("scripts/train/prepare_pi_rft_tasks.py", "tenon_prepare_pi_rft_tasks_mod")
_HARVEST_MOD = _load_mod(
    "scripts/train/harvest_pi_trajectories.py", "tenon_harvest_pi_trajectories_check_mod"
)


def test_prepare_pi_rft_tasks_builds_valid_zero_leakage_multifile_tasks(tmp_path: Path) -> None:
    all_jsonl = tmp_path / "all.jsonl"
    multi_jsonl = tmp_path / "multi.jsonl"
    manifest_json = tmp_path / "manifest.json"

    manifest = _PREP_MOD.prepare_pi_rft_tasks(
        repo_root=_REPO_ROOT,
        out_tasks_jsonl=all_jsonl,
        out_multifile_jsonl=multi_jsonl,
        out_manifest_json=manifest_json,
        verify_baselines=False,
    )
    assert manifest["total_tasks"] == 94
    assert manifest["multifile_tasks_count"] == 21
    assert manifest["semgrep_enabled_tasks_count"] == 19
    assert manifest["multifile_by_language"] == {"go": 6, "javascript": 7, "python": 8}
    assert manifest["leakage_audit"]["heldout_leakage_guard_passed"] is True
    assert manifest["leakage_audit"]["zero_cross_benchmark_overlap"] is True
    assert manifest["verification_summary"]["synthetic_rfc2606_compliant"] is True

    # Confirm emitted JSONLs load cleanly through harvest_pi_trajectories.load_harvest_tasks.
    all_tasks: list[PiHarvestTask] = _HARVEST_MOD.load_harvest_tasks(all_jsonl)
    multi_tasks: list[PiHarvestTask] = _HARVEST_MOD.load_harvest_tasks(multi_jsonl)
    assert len(all_tasks) == 94
    assert len(multi_tasks) == 21
    assert len({t.sample_id for t in all_tasks}) == 94

    # Independent HeldoutLeakageGuard check on loaded tasks.
    guard = HeldoutLeakageGuard()
    checks = guard.assert_zero_leakage(all_tasks)
    assert len(checks) == 94 and all(c.allowed for c in checks)

    # Confirm all multi-file synthetic tasks protect their tests and .semgrep.yml.
    for t in multi_tasks:
        if t.sample_id.startswith("tenon_pi_"):
            assert t.semgrep_config == ".semgrep.yml"
            assert ".semgrep.yml" in t.files
            assert ".semgrep.yml" in t.protected_paths
            assert t.test_cmd


def test_all_18_synthetic_multifile_repos_fail_baseline_and_pass_reference_fix_with_semgrep(
) -> None:
    specs = _PREP_MOD._build_synthetic_multifile_specs()
    assert len(specs) == 18

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(_PREP_MOD.verify_synthetic_spec_baseline_and_fix, specs))

    for res in results:
        assert res["verified"] is True, f"{res['sample_id']} failed check: {res}"
        assert res["baseline"]["tests_passed"] is False
        assert res["baseline"]["semgrep_findings"] >= 1
        assert res["reference_fix"]["tests_passed"] is True
        assert res["reference_fix"]["semgrep_findings"] == 0


def test_prepare_pi_rft_tasks_cli_and_built_manifest_invariants(tmp_path: Path) -> None:
    out_all = tmp_path / "cli_all.jsonl"
    out_multi = tmp_path / "cli_multi.jsonl"
    out_man = tmp_path / "cli_manifest.json"
    res = _PREP_MOD.main(
        [
            "--out-tasks-jsonl",
            str(out_all),
            "--out-multifile-jsonl",
            str(out_multi),
            "--out-manifest",
            str(out_man),
            "--skip-baseline-verify",
        ]
    )
    assert res["total_tasks"] == 94
    assert out_all.is_file() and out_multi.is_file() and out_man.is_file()

    manifest_path = _REPO_ROOT / "data/manifests/pi_rft_train_tasks.json"
    if not manifest_path.is_file():
        pytest.skip("data/manifests/pi_rft_train_tasks.json not built yet")
    built = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert built["total_tasks"] == 94
    assert built["multifile_tasks_count"] == 21
    assert built["leakage_audit"]["heldout_leakage_guard_passed"] is True
    assert built["leakage_audit"]["zero_cross_benchmark_overlap"] is True
    assert built["verification_summary"]["baselines_verified"] is True
    assert built["verification_summary"]["synthetic_multifile_verified_count"] == 18
    assert built["verification_summary"]["train_split_baseline_discriminating_count"] == 76
    assert built["verification_summary"]["synthetic_rfc2606_compliant"] is True
