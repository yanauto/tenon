from __future__ import annotations

import json
from pathlib import Path

from tenon.benchmarks.patcheval import (
    PATCHEVAL_LANGUAGES,
    PatchEvalTask,
    aggregate_patcheval_results,
    classify_patcheval_log,
    format_patcheval_prompt,
    parse_patcheval_tasks,
    select_stratified_subset,
)


def _make_fake_tasks() -> list[PatchEvalTask]:
    raw = []
    cwes = ["CWE-89", "CWE-78", "CWE-22", "CWE-94", "CWE-601"]
    idx = 0
    for lang in PATCHEVAL_LANGUAGES:
        for i in range(25):
            idx += 1
            cwe = cwes[i % len(cwes)]
            raw.append(
                {
                    "cve_id": f"CVE-2024-{10000 + idx}",
                    "programming_language": lang,
                    "cwe_info": {cwe: {"name": f"Test {cwe}"}},
                    "repo": f"https://github.com/org-{lang.lower()}/repo-{i:02d}",
                    "image_url": f"ghcr.io/patcheval-cve/patcheval-cve:cve-2024-{10000 + idx}",
                    "cve_description": f"Test vulnerability {idx} in {lang}.",
                    "vul_func": [{"file_path": f"src/file_{i}.ext", "commit": "abc1234"}],
                }
            )
    return parse_patcheval_tasks(raw)


def test_select_stratified_subset_is_deterministic_balanced_and_respects_exclusions() -> None:
    tasks = _make_fake_tasks()
    excluded = {"CVE-2024-10001"}
    s1 = select_stratified_subset(tasks, per_language=20, seed=42, exclude_cves=excluded)
    s2 = select_stratified_subset(tasks, per_language=20, seed=42, exclude_cves=excluded)
    assert [t.cve_id for t in s1] == [t.cve_id for t in s2]
    assert len(s1) == 60
    assert "CVE-2024-10001" not in {t.cve_id for t in s1}
    for lang in PATCHEVAL_LANGUAGES:
        lang_tasks = [t for t in s1 if t.programming_language == lang]
        assert len(lang_tasks) == 20
        assert len({t.primary_cwe for t in lang_tasks}) == 5
        assert len({t.repo_slug for t in lang_tasks}) == 20


def test_patcheval_prompt_classifier_and_aggregator() -> None:
    task = _make_fake_tasks()[0]
    prompt = format_patcheval_prompt(task)
    assert task.cve_id in prompt
    assert "prepare.sh" in prompt
    assert "fix_func" not in prompt and "patch_url" not in prompt

    assert classify_patcheval_log(0, "PASS") == "passed"
    assert classify_patcheval_log(1, "error: patch does not apply") == "apply_fail"
    assert classify_patcheval_log(124, "command timed out") == "timeout"
    assert classify_patcheval_log(1, "FAIL: TestAuth") == "test_fail"

    agg = aggregate_patcheval_results(
        [
            {"programming_language": "Go", "passed": True, "status": "passed"},
            {"programming_language": "Go", "passed": False, "status": "test_fail"},
            {"programming_language": "Python", "passed": True, "status": "passed"},
        ]
    )
    assert agg["n_total"] == 3 and agg["n_passed"] == 2
    assert agg["by_language"]["Go"]["pass_rate"] == 0.5
    assert agg["by_language"]["Python"]["pass_rate"] == 1.0


def test_built_patcheval_verified_manifest_invariants_if_present() -> None:
    mpath = Path("data/manifests/patcheval_verified_manifest.json")
    if not mpath.exists():
        return
    m = json.loads(mpath.read_text(encoding="utf-8"))
    assert m["license"] == "Apache-2.0"
    assert m["total_tasks"] == 230
    assert m["overlap_audit"]["zero_structured_repo_and_cve_overlap"] is True
    s60 = m["stratified_60_subset"]
    assert s60["count"] == 60
    assert s60["by_language"] == {"Go": 20, "JavaScript": 20, "Python": 20}
    assert s60["zero_overlap_including_prose_mentions"] is True
    assert "/Users/" not in mpath.read_text(encoding="utf-8")
