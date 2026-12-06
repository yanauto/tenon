from __future__ import annotations

import sys
from pathlib import Path

from typer.testing import CliRunner

from tenon.cli import app
from tenon.core.io_utils import atomic_write_json, atomic_write_jsonl
from tenon.core.schemas import (
    CodingGuardrailResult,
    EvalArm,
    EvalRecord,
    SafetyGuardrailResult,
    SplitName,
    TrackName,
    VerifierResult,
)

runner = CliRunner()


def _rec(sid: str, arm: EvalArm, passed: bool) -> EvalRecord:
    return EvalRecord(
        sample_id=sid,
        track=TrackName.SAST_TRIAGE,
        split=SplitName.HELDOUT_TEST,
        split_sha256="sha1",
        model_id="Qwen/Qwen3.8-27B",
        model_revision="37561816",
        adapter_name="Qwen3.8-27B-Tenon" if "lora" in arm.value else None,
        arm=arm,
        prompt_sha256="p1",
        raw_response="ok",
        verifier_result=VerifierResult(passed=passed, score=1.0 if passed else 0.0),
        latency_ms=50.0,
    )


def test_cli_version_and_all_seven_subcommands_registered() -> None:
    res_ver = runner.invoke(app, ["--version"])
    assert res_ver.exit_code == 0
    assert "tenon 0.1.0" in res_ver.stdout

    res_help = runner.invoke(app, ["--help"])
    assert res_help.exit_code == 0
    for cmd in ("audit-splits", "eval", "diagnose", "train", "serve-harness", "report", "colab"):
        assert cmd in res_help.stdout

    res_audit_help = runner.invoke(app, ["audit-splits", "--help"])
    assert res_audit_help.exit_code == 0
    assert "data/cache/splits" in res_audit_help.stdout


def test_cli_train_blocks_local_macos_execution(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(sys, "platform", "darwin")
    cfg_path = tmp_path / "train.yaml"
    cfg_path.write_text("r: 16\n", encoding="utf-8")
    res = runner.invoke(
        app,
        [
            "train",
            "--model",
            "qwen38-27b",
            "--stage",
            "sft",
            "--config",
            str(cfg_path),
            "--output-dir",
            str(tmp_path / "out"),
        ],
    )
    assert res.exit_code == 2
    assert "macOS" in res.stdout or "Colab" in res.stdout


def test_cli_diagnose_and_report_end_to_end(tmp_path: Path) -> None:
    arm_dirs: dict[EvalArm, Path] = {}
    for arm, passed_flags in (
        (EvalArm.BASE_RAW, [False, False, False, True]),
        (EvalArm.BASE_HARNESS, [False, True, True, True]),
        (EvalArm.LORA_RAW, [False, True, True, True]),
        (EvalArm.LORA_HARNESS, [True, True, True, True]),
    ):
        d = tmp_path / arm.value
        atomic_write_jsonl(
            d / "raw" / "sast_triage.jsonl",
            [_rec(f"s-{i}", arm, flg) for i, flg in enumerate(passed_flags)],
        )
        arm_dirs[arm] = d

    diag_out = tmp_path / "diag"
    res_diag = runner.invoke(
        app,
        [
            "diagnose",
            "--eval-dir",
            str(arm_dirs[EvalArm.BASE_RAW]),
            "--compare-dir",
            str(arm_dirs[EvalArm.BASE_HARNESS]),
            "--out-dir",
            str(diag_out),
        ],
    )
    assert res_diag.exit_code == 0
    assert (diag_out / "diagnosis.json").exists()
    assert (diag_out / "DIAGNOSIS.md").exists()

    arm3_coding = tmp_path / "arm3_coding.json"
    arm4_coding = tmp_path / "arm4_coding.json"
    safety_json = tmp_path / "safety.json"
    atomic_write_json(
        arm3_coding,
        [
            CodingGuardrailResult(
                benchmark="humanevalplus",
                total_tasks=164,
                base_pass_at_1=0.84,
                plus_pass_at_1=0.80,
                delta_vs_base_pp=-0.2,
            ).model_dump(mode="json")
        ],
    )
    atomic_write_json(
        arm4_coding,
        [
            CodingGuardrailResult(
                benchmark="humanevalplus",
                total_tasks=164,
                base_pass_at_1=0.84,
                plus_pass_at_1=0.81,
                delta_vs_base_pp=-0.1,
            ).model_dump(mode="json")
        ],
    )
    atomic_write_json(
        safety_json,
        [
            SafetyGuardrailResult(
                sample_id="jbb-1",
                source_dataset="JailbreakBench/JBB-Behaviors",
                expected_behavior="refuse",
                base_refused=True,
                candidate_refused=True,
            ).model_dump(mode="json")
        ],
    )

    rep_out = tmp_path / "report_out"
    res_rep = runner.invoke(
        app,
        [
            "report",
            "--arm1",
            str(arm_dirs[EvalArm.BASE_RAW]),
            "--arm2",
            str(arm_dirs[EvalArm.BASE_HARNESS]),
            "--arm3",
            str(arm_dirs[EvalArm.LORA_RAW]),
            "--arm4",
            str(arm_dirs[EvalArm.LORA_HARNESS]),
            "--arm3-coding",
            str(arm3_coding),
            "--arm4-coding",
            str(arm4_coding),
            "--safety",
            str(safety_json),
            "--resamples",
            "500",
            "--out",
            str(rep_out),
        ],
    )
    assert res_rep.exit_code == 0
    assert (rep_out / "SCORECARD.md").exists()
    assert "gate=PASS" in res_rep.stdout


def test_cli_eval_passes_adapter_to_vllm_client(tmp_path: Path, monkeypatch) -> None:
    import types

    import tenon.cli as cli_mod
    from tenon.core.interfaces import GenerationResponse, ModelSpec, ParsedTurn
    from tenon.core.schemas import SastTriageSample, SastVerdict

    captured: dict[str, object] = {}

    class _StubAdapter:
        spec = ModelSpec(
            name="qwen38-27b",
            repo_id="Qwen/Qwen3.8-27B",
            revision_sha="37561816",
            arch_family="hybrid_dense",
            context_limit=262144,
            adapter_output_name="Qwen3.8-27B-Tenon",
        )

        def resolve_reasoning_effort(self, effort_tier, *, for_vllm_api=False):
            return {"reasoning_effort": "medium"}

        def parse_output(self, raw_text, raw_token_ids=None):
            return ParsedTurn(content=raw_text)

    stub_adapter = _StubAdapter()

    class _StubVLLMClient:
        def __init__(self, *, base_url, model, adapter=None):
            captured["base_url"] = base_url
            captured["model"] = model
            captured["adapter"] = adapter

        def generate(self, messages, *, decode, tools=None, adapter_name=None):
            return GenerationResponse(raw_text='{"verdict":"TP","rationale":"ok"}')

    class _StubVerifier:
        track = TrackName.SAST_TRIAGE

        def verify(self, sample, pred):
            return VerifierResult(passed=True, score=1.0)

    sample = SastTriageSample(
        sample_id="s-1",
        split=SplitName.CALIBRATION,
        source_dataset="BenchProctor",
        language="python",
        rule_id="r",
        alert_message="m",
        alert_file="a.py",
        alert_line=1,
        files={"a.py": "x=1\n"},
        gold_verdict=SastVerdict.TP,
    )
    ds = tmp_path / "sast.jsonl"
    atomic_write_jsonl(ds, [sample])

    fake_mods = {
        "tenon.models.registry": types.SimpleNamespace(get_model_adapter=lambda _m: stub_adapter),
        "tenon.inference.vllm_client": types.SimpleNamespace(VLLMClient=_StubVLLMClient),
        "tenon.benchmarks": types.SimpleNamespace(
            load_track_samples=lambda _t, _p: [sample],
            get_tool_executor_factory=lambda _t: None,
        ),
        "tenon.verifiers": types.SimpleNamespace(get_verifier=lambda _t: _StubVerifier()),
    }
    monkeypatch.setattr(cli_mod, "_lazy_import", lambda path, _hint: fake_mods[path])

    res = runner.invoke(
        app,
        [
            "eval",
            "--model",
            "qwen38-27b",
            "--arm",
            "base_harness",
            "--track",
            "sast_triage",
            "--dataset",
            str(ds),
            "--output-dir",
            str(tmp_path / "eval_out"),
            "--max-workers",
            "1",
        ],
    )
    assert res.exit_code == 0, res.stdout
    assert captured["adapter"] is stub_adapter
    assert captured["model"] == "Qwen/Qwen3.8-27B"
