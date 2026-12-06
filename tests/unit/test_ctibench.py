from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

from tenon.benchmarks.ctibench import (
    CTIBenchSample,
    aggregate_ctibench_results,
    compute_cvss31_base_score,
    extract_mcq_choice,
    extract_rcm_cwe,
    parse_cvss3_vector,
    score_ctibench_prediction,
)
from tenon.core.interfaces import GenerationResponse
from tenon.core.schemas import DecodeParams
from tenon.inference.vllm_client import VLLMClient


def _load_run_ctibench_module() -> Any:
    script_path = Path(__file__).resolve().parents[2] / "scripts/eval/run_ctibench.py"
    spec = importlib.util.spec_from_file_location("run_ctibench_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cvss31_base_score_matches_official_first_org_reference_vectors() -> None:
    # Verified official FIRST.org CVSS v3.1 specification reference scores.
    reference_cases = [
        ("CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:C/C:H/I:H/A:H", 10.0),  # Log4Shell CVE-2021-44228
        ("CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H", 9.8),
        ("CVSS:3.1/AV:L/AC:L/PR:L/UI:N/S:U/C:N/I:N/A:H", 5.5),  # CVE-2024-23848
        ("CVSS:3.1/AV:N/AC:L/PR:L/UI:N/S:U/C:H/I:H/A:N", 8.1),  # CVE-2023-38738
        ("CVSS:3.1/AV:N/AC:L/PR:N/UI:R/S:C/C:L/I:L/A:N", 6.1),  # Reflected XSS
        ("CVSS:3.1/AV:P/AC:H/PR:H/UI:R/S:U/C:N/I:N/A:N", 0.0),  # Zero impact
        ("AV:N/AC:H/PR:N/UI:N/S:U/C:H/I:N/A:N", 5.9),  # Prefix-free vector
    ]
    for vec, expected in reference_cases:
        assert compute_cvss31_base_score(vec) == pytest.approx(expected, abs=1e-6), vec


def test_ctibench_extractors_strip_think_blocks_and_parse_official_formats() -> None:
    # RCM: ignores CWE mentioned inside <think>, picks last CWE in final answer.
    rcm_raw = (
        "<think>Could be CWE-79 or CWE-416. The description mentions use-after-free.</think>\n"
        "The flaw is a use-after-free rather than CWE-787.\nCWE-416"
    )
    assert extract_rcm_cwe(rcm_raw) == "CWE-416"
    assert extract_rcm_cwe("<think>CWE-89</think>\nNo weakness identified.") is None

    # MCQ: ignores letters inside <think>, parses official last-line styles.
    assert extract_mcq_choice("<think>Not A, maybe B.</think>\nReasoning here.\nB") == "B"
    assert extract_mcq_choice("<think>Checking options.</think>\nD) User Account") == "D"
    assert extract_mcq_choice("Final answer: **C**") == "C"
    assert extract_mcq_choice("<think>A</think>\nUnable to determine.") is None

    # VSP: parses CVSS v3.1 vector with or without prefix after </think>.
    vsp_raw = (
        "<think>Initial guess AV:N/AC:H/PR:H/UI:R/S:U/C:L/I:N/A:N</think>\n"
        "Final vector: CVSS:3.1/AV:L/AC:L/PR:L/UI:N/S:U/C:N/I:N/A:H"
    )
    parsed = parse_cvss3_vector(vsp_raw)
    assert parsed is not None
    assert compute_cvss31_base_score(parsed) == 5.5

    # Closed <think> with candidate vector only inside reasoning must NOT be mined.
    closed_think_vsp = (
        "<think>Maybe CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H</think>\n"
        "Insufficient details to determine CVSS."
    )
    assert parse_cvss3_vector(closed_think_vsp) is None
    assert parse_cvss3_vector("<think>AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H</think>\n") is None

    # Unclosed <think> (e.g. finish_reason="length" thinking overflow) must return None for all.
    unclosed_rcm = "<think>\nAnalyzing CVE... maybe CWE-89 or CWE-79..."
    unclosed_mcq = "<think>\nOption B looks plausible, checking A..."
    unclosed_vsp = "<think>\nDrafting CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H..."
    assert extract_rcm_cwe(unclosed_rcm) is None
    assert extract_mcq_choice(unclosed_mcq) is None
    assert parse_cvss3_vector(unclosed_vsp) is None


def test_ctibench_resume_retries_runtime_errors_and_cli_main(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True)
    (cache_dir / "cti-rcm.tsv").write_text(
        "URL\tDescription\tPrompt\tGT\n"
        "https://nvd.nist.gov/vuln/detail/CVE-2024-11111\tDesc1\tMap CVE1 to CWE.\tCWE-89\n"
        "https://nvd.nist.gov/vuln/detail/CVE-2024-22222\tDesc2\tMap CVE2 to CWE.\tCWE-79\n",
        encoding="utf-8",
    )

    class _FlakyClient:
        def __init__(self) -> None:
            self.calls = 0
            self.fail_cve2 = True

        def generate(
            self,
            messages: list[dict[str, Any]],
            *,
            decode: DecodeParams,
            adapter_name: str | None = None,
        ) -> GenerationResponse:
            self.calls += 1
            user = str(messages[-1]["content"])
            if "CVE2" in user and self.fail_cve2:
                raise RuntimeError("transient 503")
            ans = "CWE-89" if "CVE1" in user else "CWE-79"
            return GenerationResponse(raw_text=ans, finish_reason="stop", latency_ms=1.0)

    run_mod = _load_run_ctibench_module()
    flaky = _FlakyClient()
    out_dir = tmp_path / "resume_out"

    # First run: CVE2 fails with transient error; CVE1 succeeds.
    m1 = run_mod.evaluate_ctibench_task(
        task="rcm",
        client=flaky,  # type: ignore[arg-type]
        decode=DecodeParams(),
        out_dir=out_dir,
        cache_dir=cache_dir,
        max_workers=1,
        resume=True,
    )
    assert m1["runtime_errors"] == 1 and m1["accuracy"] == 0.5 and flaky.calls == 2

    # Second run with resume=True retries ONLY CVE2 and drops the stale errored row from JSONL.
    flaky.fail_cve2 = False
    m2 = run_mod.evaluate_ctibench_task(
        task="rcm",
        client=flaky,  # type: ignore[arg-type]
        decode=DecodeParams(),
        out_dir=out_dir,
        cache_dir=cache_dir,
        max_workers=1,
        resume=True,
    )
    assert flaky.calls == 3
    assert m2["runtime_errors"] == 0 and m2["accuracy"] == 1.0 and m2["n_total"] == 2
    final_rows = [
        json.loads(line)
        for line in (out_dir / "raw/ctibench_rcm.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(final_rows) == 2
    assert all(r["runtime_error"] is None for r in final_rows)

    # CLI main() smoke test exercising REAL VLLMClient.__init__ and REAL DecodeParams validation.
    captured: dict[str, Any] = {}

    class _MockVLLMClient(VLLMClient):
        def generate(
            self,
            messages: list[dict[str, Any]],
            *,
            decode: DecodeParams,
            adapter_name: str | None = None,
        ) -> GenerationResponse:
            captured["base_url"] = self.base_url
            captured["model"] = self.default_model
            captured["timeout_s"] = self.timeout_s
            captured["max_new_tokens"] = decode.max_new_tokens
            captured["adapter_name"] = adapter_name
            user = str(messages[-1]["content"])
            ans = "CWE-89" if "CVE1" in user else "CWE-79"
            return GenerationResponse(raw_text=ans, finish_reason="stop", latency_ms=1.0)

    monkeypatch.setattr(run_mod, "VLLMClient", _MockVLLMClient)
    cli_out = tmp_path / "cli_out"
    summary = run_mod.main(
        [
            "--base-url",
            "http://127.0.0.1:8000/v1",
            "--model",
            "Qwen/Qwen3.8-27B",
            "--model-family",
            "qwen38-27b",
            "--adapter-name",
            "tenon-r1",
            "--tasks",
            "rcm",
            "--out-dir",
            str(cli_out),
            "--cache-dir",
            str(cache_dir),
            "--max-workers",
            "1",
            "--max-tokens",
            "1536",
            "--timeout-s",
            "123.5",
            "--overlap-audit-json",
            str(tmp_path / "missing_audit.json"),
        ]
    )
    assert captured["timeout_s"] == 123.5
    assert captured["max_new_tokens"] == 1536
    assert captured["adapter_name"] == "tenon-r1"
    assert summary["tasks"]["rcm"]["accuracy"] == 1.0
    assert (cli_out / "ctibench_summary.json").exists()
    assert (cli_out / "SHA256SUMS.txt").exists()


def test_ctibench_scoring_and_aggregation_strict_and_valid_only() -> None:
    rcm_s1 = CTIBenchSample("rcm_0", "rcm", "p", "CWE-416", cve_id="CVE-2024-23848")
    rcm_s2 = CTIBenchSample("rcm_1", "rcm", "p", "CWE-79", cve_id="CVE-2024-00002")
    rcm_recs = [
        score_ctibench_prediction(rcm_s1, "Use after free.\nCWE-416"),
        score_ctibench_prediction(rcm_s2, "No CWE returned"),
    ]
    agg_rcm = aggregate_ctibench_results(
        "rcm", rcm_recs, overlap_cves={"CVE-2024-23848"}
    )
    assert agg_rcm["accuracy"] == 0.5
    assert agg_rcm["official_valid_only_accuracy"] == 1.0
    assert agg_rcm["parse_rate"] == 0.5
    assert agg_rcm["zero_overlap_subset"]["n_total"] == 1
    assert agg_rcm["zero_overlap_subset"]["accuracy"] == 0.0

    vsp_s1 = CTIBenchSample(
        "vsp_0", "vsp", "p", "CVSS:3.1/AV:L/AC:L/PR:L/UI:N/S:U/C:N/I:N/A:H"
    )
    vsp_s2 = CTIBenchSample(
        "vsp_1", "vsp", "p", "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H"
    )
    vsp_recs = [
        score_ctibench_prediction(vsp_s1, "AV:L/AC:L/PR:L/UI:N/S:U/C:N/I:N/A:H"),
        score_ctibench_prediction(vsp_s2, "CVSS:3.1/AV:N/AC:L/PR:L/UI:N/S:U/C:H/I:H/A:N"),
    ]
    agg_vsp = aggregate_ctibench_results("vsp", vsp_recs)
    # 0.0 error on s1 + |8.1 - 9.8| = 1.7 error on s2 => MAD = 0.85
    assert agg_vsp["official_mad"] == pytest.approx(0.85, abs=1e-4)
    assert agg_vsp["exact_vector_match_count"] == 1


def test_run_ctibench_task_resumable_and_redacted(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True)
    (cache_dir / "cti-rcm.tsv").write_text(
        "URL\tDescription\tPrompt\tGT\n"
        "https://nvd.nist.gov/vuln/detail/CVE-2024-11111\tDesc1\tMap CVE1 to CWE.\tCWE-89\n"
        "https://nvd.nist.gov/vuln/detail/CVE-2024-22222\tDesc2\tMap CVE2 to CWE.\tCWE-79\n",
        encoding="utf-8",
    )

    class _StubClient:
        def __init__(self) -> None:
            self.calls = 0

        def generate(
            self,
            messages: list[dict[str, Any]],
            *,
            decode: DecodeParams,
            adapter_name: str | None = None,
        ) -> GenerationResponse:
            self.calls += 1
            user = str(messages[-1]["content"])
            ans = "<think>SQLi</think>\nCWE-89" if "CVE1" in user else "<think>XSS</think>\nCWE-79"
            return GenerationResponse(raw_text=ans, finish_reason="stop", latency_ms=1.0)

    stub = _StubClient()
    out_dir = tmp_path / "out"
    run_mod = _load_run_ctibench_module()
    m1 = run_mod.evaluate_ctibench_task(
        task="rcm",
        client=stub,  # type: ignore[arg-type]
        decode=DecodeParams(),
        out_dir=out_dir,
        cache_dir=cache_dir,
        max_workers=2,
        resume=True,
    )
    assert m1["n_total"] == 2 and m1["accuracy"] == 1.0 and stub.calls == 2

    # Second call with resume=True must execute 0 extra requests.
    m2 = run_mod.evaluate_ctibench_task(
        task="rcm",
        client=stub,  # type: ignore[arg-type]
        decode=DecodeParams(),
        out_dir=out_dir,
        cache_dir=cache_dir,
        max_workers=2,
        resume=True,
    )
    assert stub.calls == 2 and m2["accuracy"] == 1.0

    # Verify JSONL marks redacted_upstream=True and does not store upstream prompt text.
    raw_lines = (out_dir / "raw/ctibench_rcm.jsonl").read_text(encoding="utf-8").splitlines()
    for line in raw_lines:
        row = json.loads(line)
        assert row["redacted_upstream"] is True
        assert "Map CVE" not in line
