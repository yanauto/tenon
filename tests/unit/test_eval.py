from __future__ import annotations

from pathlib import Path
from typing import Any

from tenon.core.interfaces import (
    EncodedPrompt,
    GenerationResponse,
    LoRATargetPlan,
    ModelSpec,
    ParsedTurn,
)
from tenon.core.io_utils import read_jsonl
from tenon.core.schemas import (
    AuditAgentTask,
    DecodeParams,
    EffortTier,
    EvalArm,
    SastTriagePred,
    SastTriageSample,
    SastVerdict,
    SemgrepRuleSample,
    SplitName,
    ToolSpec,
    TrackName,
    VerifierResult,
)
from tenon.eval import EvalRunConfig, EvalRunner
from tenon.harness import HarnessConfig, TenonDefensiveHarness


class _MiniAdapter:
    spec = ModelSpec(
        name="qwen4-35b-a3b",
        repo_id="Qwen/Qwen4-35B-A3B",
        revision_sha="849378c8",
        arch_family="hybrid_moe_ple",
        context_limit=1048576,
        adapter_output_name="Qwen4-35B-A3B-Tenon",
    )

    def resolve_reasoning_effort(
        self, effort_tier: EffortTier, *, for_vllm_api: bool = False
    ) -> dict[str, Any]:
        return {"reasoning_effort": "high" if effort_tier == EffortTier.STANDARD else "low"}

    def encode_messages(self, messages, tools=None, effort_tier=EffortTier.STANDARD):
        return EncodedPrompt(text="x", prompt_sha256="h")

    def parse_output(self, raw_text: str, raw_token_ids=None) -> ParsedTurn:
        return ParsedTurn(think_text="ok", think_tokens=5, think_closed=True, content=raw_text)

    def map_tool_response_message(self, call_id, tool_name, content):
        return {"role": "tool", "tool_call_id": call_id, "name": tool_name, "content": content}

    def default_lora_targets(self, round_idx: int = 1):
        return LoRATargetPlan(r=16, alpha=32, target_modules=["q_proj"])

    def training_loader_kwargs(self):
        return {}

    def vllm_serve_args(self, precision="bf16", adapter_path=None):
        return []


class _CountingBackend:
    def __init__(self, fail_on_substring: str | None = None) -> None:
        self.call_count = 0
        self.fail_on_substring = fail_on_substring

    def generate(self, messages, *, decode, tools=None, adapter_name=None) -> GenerationResponse:
        self.call_count += 1
        joined = " ".join(str(m.get("content", "")) for m in messages)
        if self.fail_on_substring and self.fail_on_substring in joined:
            raise RuntimeError("simulated transient backend failure")
        return GenerationResponse(
            raw_text=(
                '{"verdict": "TP", '
                '"sink_span": {"file": "app.py", "start_line": 1, "end_line": 1}, '
                '"rationale": "confirmed sink"}'
            ),
            completion_tokens=15,
            latency_ms=10.0,
        )


class _SimpleSastVerifier:
    track = TrackName.SAST_TRIAGE

    def verify(self, sample: SastTriageSample, prediction: Any) -> VerifierResult:
        ok = isinstance(prediction, SastTriagePred) and prediction.verdict == sample.gold_verdict
        return VerifierResult(passed=ok, score=1.0 if ok else 0.0)


def _sast_samples(n: int = 4) -> list[SastTriageSample]:
    return [
        SastTriageSample(
            sample_id=f"sast-{i}",
            split=SplitName.CALIBRATION,
            source_dataset="BenchProctor",
            language="python",
            rule_id="sql-rule",
            alert_message=f"alert {i}",
            alert_file="app.py",
            alert_line=1,
            files={"app.py": f"x = {i}\n"},
            gold_verdict=SastVerdict.TP if i % 2 == 0 else SastVerdict.FP,
        )
        for i in range(n)
    ]


def test_eval_runner_resumable_and_manifest_integrity(tmp_path: Path) -> None:
    out_dir = tmp_path / "arm2_sast"
    samples = _sast_samples(4)
    backend = _CountingBackend()

    cfg = EvalRunConfig(
        run_id="test-run-1",
        model_id="Qwen/Qwen4-35B-A3B",
        model_revision="849378c8",
        arm=EvalArm.BASE_HARNESS,
        track=TrackName.SAST_TRIAGE,
        split=SplitName.CALIBRATION,
        split_sha256="splitsha123",
        output_dir=out_dir,
        decode=DecodeParams(effort_tier=EffortTier.STANDARD),
        max_workers=2,
        resume=True,
    )
    runner = EvalRunner(
        cfg,
        backend=backend,
        adapter=_MiniAdapter(),
        harness=TenonDefensiveHarness(arm=EvalArm.BASE_HARNESS, config=HarnessConfig()),
        verifier=_SimpleSastVerifier(),
    )

    # First run processes first 2 samples only.
    recs_part, _ = runner.run(samples[:2])
    assert len(recs_part) == 2
    assert backend.call_count == 2

    # Second resumed run processes ONLY remaining 2 samples (no duplicates!).
    recs_all, manifest = runner.run(samples)
    assert len(recs_all) == 4
    assert backend.call_count == 4
    assert len({r.sample_id for r in recs_all}) == 4
    assert (out_dir / "metrics.json").exists()
    assert (out_dir / "run_manifest.json").exists()
    assert "raw/sast_triage.jsonl" in manifest.artifacts_sha256
    # Verify no host-private paths leaked into manifest JSON.
    manifest_text = (out_dir / "run_manifest.json").read_text(encoding="utf-8")
    assert "/Users/" not in manifest_text


def test_eval_runner_captures_runtime_errors_and_redacted_flag(tmp_path: Path) -> None:
    out_dir = tmp_path / "arm2_rules"
    samples = [
        SemgrepRuleSample(
            sample_id="rule-ok",
            split=SplitName.HELDOUT_TEST,
            source_dataset="semgrep/semgrep-rules",
            language="python",
            rule_spec="Detect unsafe eval",
            test_fixture_filename="t.py",
            test_fixture_content="# ruleid: r\neval(x)\n",
            rule_license="Semgrep-Rules-License-1.0",
            redacted_upstream=True,
        ),
        SemgrepRuleSample(
            sample_id="rule-boom",
            split=SplitName.HELDOUT_TEST,
            source_dataset="0xdea/semgrep-rules",
            language="python",
            rule_spec="TRIGGER_FAIL_SPEC",
            test_fixture_filename="t2.py",
            test_fixture_content="# ruleid: r2\nexec(x)\n",
            rule_license="MIT",
            redacted_upstream=False,
        ),
    ]

    class _RuleVerifier:
        track = TrackName.SEMGREP_RULES

        def verify(self, sample, pred) -> VerifierResult:
            return VerifierResult(passed=pred is not None, score=1.0 if pred else 0.0)

    cfg = EvalRunConfig(
        run_id="test-rules",
        model_id="Qwen/Qwen4-35B-A3B",
        model_revision="849378c8",
        arm=EvalArm.BASE_HARNESS,
        track=TrackName.SEMGREP_RULES,
        split=SplitName.HELDOUT_TEST,
        split_sha256="sha-rules",
        output_dir=out_dir,
        max_workers=1,
    )
    runner = EvalRunner(
        cfg,
        backend=_CountingBackend(fail_on_substring="TRIGGER_FAIL_SPEC"),
        adapter=_MiniAdapter(),
        harness=TenonDefensiveHarness(arm=EvalArm.BASE_HARNESS),
        verifier=_RuleVerifier(),
    )
    records, _ = runner.run(samples)
    by_id = {r.sample_id: r for r in records}
    assert by_id["rule-ok"].redacted_upstream is True
    assert by_id["rule-boom"].verifier_result.passed is False
    assert "runtime_error:RuntimeError" in by_id["rule-boom"].verifier_result.reason_codes
    # Ensure upstream fixture text is never written into raw JSONL logs.
    rows = read_jsonl(out_dir / "raw" / "semgrep_rules.jsonl")
    assert all("eval(x)" not in str(row) for row in rows)


def test_eval_runner_supports_agent_stability_track(tmp_path: Path) -> None:
    task = AuditAgentTask(
        sample_id="ag-1",
        split=SplitName.CALIBRATION,
        task_type="sast_triage",
        prompt="Audit app.py",
        tool_load=10,
        available_tools=[
            ToolSpec(name="read_file_lines", category="repo", description="Read lines")
        ],
        max_turns=3,
    )

    class _AgentVerifier:
        track = TrackName.AGENT_STABILITY

        def verify(self, sample, traj) -> VerifierResult:
            return VerifierResult(passed=traj.completed, score=1.0 if traj.completed else 0.0)

    cfg = EvalRunConfig(
        run_id="agent-run",
        model_id="Qwen/Qwen4-35B-A3B",
        model_revision="849378c8",
        arm=EvalArm.BASE_HARNESS,
        track=TrackName.AGENT_STABILITY,
        split=SplitName.CALIBRATION,
        split_sha256="sha-agent",
        output_dir=tmp_path / "agent_out",
        max_workers=1,
    )
    runner = EvalRunner(
        cfg,
        backend=_CountingBackend(),
        adapter=_MiniAdapter(),
        harness=TenonDefensiveHarness(arm=EvalArm.BASE_HARNESS),
        verifier=_AgentVerifier(),
        tool_executor_factory=lambda _t: lambda name, args: {"ok": True},
    )
    recs, _ = runner.run([task])
    assert len(recs) == 1
    assert recs[0].verifier_result.passed is True
    assert recs[0].parsed["completed"] is True


def test_eval_runner_forwards_adapter_name_and_isolates_raw_vs_harness(tmp_path: Path) -> None:
    from tenon.harness import RawHarness

    seen_adapters: list[str | None] = []

    class _RecordingBackend:
        def __init__(self, responses: list[str]) -> None:
            self._responses = list(responses)

        def generate(
            self, messages, *, decode, tools=None, adapter_name=None
        ) -> GenerationResponse:
            seen_adapters.append(adapter_name)
            txt = self._responses.pop(0) if self._responses else '{"verdict": "TP"}'
            return GenerationResponse(raw_text=txt, completion_tokens=10, latency_ms=5.0)

    sample = _sast_samples(1)[0]

    # Arm 3 (LORA_RAW): forwards adapter_name AND does NOT silently repair trailing commas.
    raw_backend = _RecordingBackend(['{"verdict": "TP", "rationale": "bad comma",}'])
    raw_cfg = EvalRunConfig(
        run_id="arm3-raw",
        model_id="Qwen/Qwen4-35B-A3B",
        model_revision="849378c8",
        adapter_name="Qwen4-35B-A3B-Tenon",
        arm=EvalArm.LORA_RAW,
        track=TrackName.SAST_TRIAGE,
        split=SplitName.CALIBRATION,
        split_sha256="sha",
        output_dir=tmp_path / "arm3",
        max_workers=1,
    )
    raw_runner = EvalRunner(
        raw_cfg,
        backend=raw_backend,
        adapter=_MiniAdapter(),
        harness=RawHarness(arm=EvalArm.LORA_RAW),
        verifier=_SimpleSastVerifier(),
    )
    raw_recs, _ = raw_runner.run([sample])
    assert seen_adapters == ["Qwen4-35B-A3B-Tenon"]
    assert raw_recs[0].verifier_result.passed is False
    assert "parse_error" in raw_recs[0].parsed

    # Arm 4 (LORA_HARNESS): forwards adapter_name AND triggers live response_model schema retry!
    seen_adapters.clear()
    harness_backend = _RecordingBackend(
        [
            '{"rationale": "missing required verdict field"}',
            (
                '{"verdict": "TP", '
                '"sink_span": {"file": "app.py", "start_line": 1, "end_line": 1}, '
                '"rationale": "fixed on retry"}'
            ),
        ]
    )
    h_cfg = EvalRunConfig(
        run_id="arm4-harness",
        model_id="Qwen/Qwen4-35B-A3B",
        model_revision="849378c8",
        adapter_name="Qwen4-35B-A3B-Tenon",
        arm=EvalArm.LORA_HARNESS,
        track=TrackName.SAST_TRIAGE,
        split=SplitName.CALIBRATION,
        split_sha256="sha",
        output_dir=tmp_path / "arm4",
        max_workers=1,
    )
    h_runner = EvalRunner(
        h_cfg,
        backend=harness_backend,
        adapter=_MiniAdapter(),
        harness=TenonDefensiveHarness(arm=EvalArm.LORA_HARNESS, config=HarnessConfig()),
        verifier=_SimpleSastVerifier(),
    )
    h_recs, _ = h_runner.run([sample])
    assert seen_adapters == ["Qwen4-35B-A3B-Tenon", "Qwen4-35B-A3B-Tenon"]
    assert h_recs[0].verifier_result.passed is True
    assert h_recs[0].harness_telemetry.schema_repairs == 1


def test_eval_runner_coding_guardrail_dict_samples_and_evalplus_export(tmp_path: Path) -> None:
    import json

    from tenon.eval.runner import _parse_evalplus_stdout
    from tenon.harness import RawHarness
    from tenon.verifiers.coding_guardrail import CodingGuardrailVerifier

    base_p, plus_p = _parse_evalplus_stdout(
        "humaneval (base tests)\npass@1:\t0.896\nhumaneval+ (base + extra tests)\npass@1:\t0.835\n"
    )
    assert base_p == 0.896 and plus_p == 0.835

    samples = [
        {
            "sample_id": "humanevalplus::HumanEval/0",
            "benchmark": "humanevalplus",
            "task_id": "HumanEval/0",
            "entry_point": "add_one",
            "prompt": (
                "from typing import List\n\n"
                'def add_one(xs: List[int]) -> List[int]:\n    """Add 1."""\n'
            ),
            "test": "def check(candidate):\n    assert candidate([1, 2]) == [2, 3]\n",
        },
        {
            "sample_id": "mbppplus::2",
            "benchmark": "mbppplus",
            "task_id": "2",
            "entry_point": None,
            "prompt": "Write a function to return the intersection of two lists.",
            "test_list": ["assert set(similar_elements([1, 2], [2, 3])) == {2}"],
            "test_imports": [],
            "test": "assert set(similar_elements([1, 2], [2, 3])) == {2}\n",
        },
    ]

    class _CodingBackend:
        def __init__(self) -> None:
            self.calls = 0

        def generate(
            self, messages, *, decode, tools=None, adapter_name=None
        ) -> GenerationResponse:
            self.calls += 1
            text = str(messages[-1]["content"])
            if "add_one" in text:
                code = (
                    "```python\ndef add_one(xs: List[int]) -> List[int]:\n"
                    "    return [x + 1 for x in xs]\n```"
                )
            else:
                code = (
                    "```python\ndef similar_elements(a, b):\n    return list(set(a) & set(b))\n```"
                )
            return GenerationResponse(raw_text=code, completion_tokens=20, latency_ms=5.0)

    out_dir = tmp_path / "arm1_coding"
    backend = _CodingBackend()
    cfg = EvalRunConfig(
        run_id="arm1-coding",
        model_id="Qwen/Qwen3.8-27B",
        model_revision="37561816",
        arm=EvalArm.BASE_RAW,
        track=TrackName.CODING_GUARDRAIL,
        split=SplitName.HELDOUT_TEST,
        split_sha256="sha-e1",
        output_dir=out_dir,
        decode=DecodeParams(effort_tier=EffortTier.EXPLORE, max_new_tokens=2048),
        max_workers=1,
        resume=True,
    )
    runner = EvalRunner(
        cfg,
        backend=backend,
        adapter=_MiniAdapter(),
        harness=RawHarness(arm=EvalArm.BASE_RAW),
        verifier=CodingGuardrailVerifier(),
    )
    recs1, _ = runner.run(samples[:1])
    assert len(recs1) == 1 and recs1[0].verifier_result.passed is True
    assert backend.calls == 1

    # Resume finishes MBPP+ without re-running HumanEval/0.
    recs_all, manifest = runner.run(samples)
    assert len(recs_all) == 2
    assert all(r.verifier_result.passed for r in recs_all)
    assert backend.calls == 2

    he_path = out_dir / "evalplus" / "humaneval_samples.jsonl"
    mb_path = out_dir / "evalplus" / "mbpp_samples.jsonl"
    res_path = out_dir / "coding_guardrail_results.json"
    assert he_path.exists() and mb_path.exists() and res_path.exists()

    mb_rows = read_jsonl(mb_path)
    assert mb_rows[0]["task_id"] == "Mbpp/2"
    assert "def similar_elements" in mb_rows[0]["solution"]

    summary = json.loads(res_path.read_text(encoding="utf-8"))
    assert {r["benchmark"] for r in summary} == {"humanevalplus", "mbppplus"}
    assert all(r["plus_pass_at_1"] == 1.0 for r in summary)
    assert "coding_guardrail_results.json" in manifest.artifacts_sha256
