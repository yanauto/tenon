from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from tenon import SCHEMA_VERSION, VEX_CATEGORY_ORDER, EffortTier, EvalArm, SplitName, TrackName
from tenon.core import (
    AuditAgentStep,
    AuditAgentTask,
    AuditAgentTrajectory,
    CallChainNode,
    CodeSpan,
    CodingGuardrailResult,
    DecodeParams,
    DefensiveHarness,
    DefensiveInvariantSpec,
    DeterministicVerifier,
    EncodedPrompt,
    EvalRecord,
    GenerationResponse,
    HarnessTelemetry,
    InferenceBackend,
    LeakageKeys,
    LoRATargetPlan,
    ModelAdapter,
    ModelSpec,
    OpenVexStatus,
    ParsedTurn,
    RepoPatchPred,
    RepoPatchSample,
    RunManifest,
    SafetyGuardrailResult,
    SafetyGuardrailSample,
    SastTriagePred,
    SastTriageSample,
    SastVerdict,
    SemgrepRulePred,
    SemgrepRuleSample,
    SplitFileEntry,
    SplitManifest,
    ToolCallRecord,
    ToolSpec,
    VerifierResult,
    VexCategory,
    VexReachabilityPred,
    VexReachabilitySample,
    append_jsonl,
    atomic_write_json,
    atomic_write_jsonl,
    canonical_json,
    export_openvex,
    now_cst_compact,
    now_cst_iso,
    read_jsonl,
    sha256_file,
    sha256_json,
    sha256_text,
    to_cst_iso,
)


def test_time_utils_asia_shanghai() -> None:
    iso = now_cst_iso()
    assert iso.endswith("+08:00")
    assert re.fullmatch(r"\d{8}-\d{6}", now_cst_compact())
    utc_dt = datetime(2026, 12, 5, 10, 30, 0, tzinfo=UTC)
    assert to_cst_iso(utc_dt) == "2026-12-05T18:30:00+08:00"


def test_io_utils_atomic_roundtrip_and_hashing(tmp_path: Path) -> None:
    payload_a = {"b": 2, "a": [1, "中文"]}
    payload_b = {"a": [1, "中文"], "b": 2}
    assert canonical_json(payload_a) == canonical_json(payload_b)
    assert sha256_json(payload_a) == sha256_json(payload_b)

    json_path = tmp_path / "nested" / "manifest.json"
    atomic_write_json(json_path, payload_a)
    assert sha256_file(json_path) == sha256_text(json_path.read_text(encoding="utf-8"))

    jsonl_path = tmp_path / "eval.jsonl"
    rec1 = DecodeParams(effort_tier=EffortTier.EXPLORE, reasoning_effort="low")
    rec2 = DecodeParams(effort_tier=EffortTier.STANDARD, reasoning_effort="high")
    atomic_write_jsonl(jsonl_path, [rec1])
    append_jsonl(jsonl_path, rec2)
    rows = read_jsonl(jsonl_path)
    assert len(rows) == 2
    assert rows[0]["effort_tier"] == "explore"
    assert rows[1]["reasoning_effort"] == "high"


def test_track_a_sast_triage_and_code_span() -> None:
    with pytest.raises(ValidationError):
        CodeSpan(file="app.py", start_line=10, end_line=9)

    sample = SastTriageSample(
        sample_id="sast-001",
        split=SplitName.CALIBRATION,
        source_dataset="moayadterro/ghsa-semgrep-alerts-2023-2025",
        language="python",
        rule_id="python.lang.security.audit.formatted-sql-query",
        cwe_id="CWE-89",
        alert_message="Detected formatted SQL query",
        alert_file="app/db.py",
        alert_line=42,
        files={"app/db.py": "def query(x): pass\n"},
        gold_verdict=SastVerdict.TP,
        leakage=LeakageKeys(repo_slug="org/repo", project_name="repo", cve_ids=["CVE-2025-0001"]),
    )
    pred = SastTriagePred(
        verdict=SastVerdict.TP,
        cwe_id="CWE-89",
        sink_span=CodeSpan(file="app/db.py", start_line=42, end_line=42, symbol="query"),
        rationale="Unsanitized user input reaches cursor.execute.",
    )
    assert sample.track == TrackName.SAST_TRIAGE
    assert pred.verdict == SastVerdict.TP


def test_track_b_vex_12_class_schema_and_openvex_export() -> None:
    assert tuple(cat.value for cat in VexCategory) == VEX_CATEGORY_ORDER
    assert len(VEX_CATEGORY_ORDER) == 12

    vuln_pred = VexReachabilityPred(
        category=VexCategory.VULNERABLE,
        call_chain=[CallChainNode(file="main.go", line=18, symbol="ParseToken")],
    )
    assert vuln_pred.exploitable is True
    assert export_openvex(vuln_pred.category) == (OpenVexStatus.AFFECTED, None)

    safe_pred = VexReachabilityPred(category=VexCategory.CODE_NOT_REACHABLE)
    assert safe_pred.exploitable is False
    status, just = export_openvex(safe_pred.category)
    assert status == OpenVexStatus.NOT_AFFECTED
    assert just is not None

    with pytest.raises(ValidationError):
        VexReachabilityPred(category=VexCategory.CODE_NOT_REACHABLE, exploitable=True)

    sample = VexReachabilitySample(
        sample_id="vex-001",
        split=SplitName.HELDOUT_TEST,
        source_dataset="steven1518/vex-bench",
        language="go",
        cve_id="CVE-2024-99999",
        advisory_text="Vulnerable symbol ParseToken",
        vulnerable_package="example.com/jwt",
        gold_category=VexCategory.VULNERABLE,
    )
    assert sample.gold_exploitable is True


def test_tracks_c_d_e_schemas() -> None:
    patch_sample = RepoPatchSample(
        sample_id="patch-001",
        split=SplitName.TRAIN,
        source_dataset="Tenon-RepoPatch-ND",
        language="python",
        cwe_id="CWE-22",
        issue_summary="Enforce root directory containment before file read.",
        files={"srv/files.py": "def read_doc(name): ...\n"},
        test_files={"tests/test_files.py": "def test_safe_read(): assert True\n"},
        functional_test_cmd=["pytest", "-q"],
        defensive_invariants=[
            DefensiveInvariantSpec(
                kind="pytest_assertion",
                target="tests/test_containment.py::test_root_bound",
                description="Verify canonical path remains inside workspace root.",
            )
        ],
        upstream_repo_license="MIT",
    )
    patch_pred = RepoPatchPred(
        root_cause_files=["srv/files.py"],
        root_cause_symbols=["read_doc"],
        unified_diff="--- a/srv/files.py\n+++ b/srv/files.py\n",
    )
    assert patch_sample.protected_paths == ["tests/", "test/"]
    assert patch_pred.root_cause_files == ["srv/files.py"]

    rule_sample = SemgrepRuleSample(
        sample_id="rule-001",
        split=SplitName.HELDOUT_TEST,
        source_dataset="semgrep/semgrep-rules",
        language="python",
        rule_spec="Detect unsafe yaml.load without SafeLoader.",
        test_fixture_filename="test_yaml.py",
        test_fixture_content=(
            "# ruleid: unsafe-yaml\nyaml.load(x)\n# ok: unsafe-yaml\nyaml.safe_load(x)\n"
        ),
        rule_license="Semgrep-Rules-License-1.0",
        redacted_upstream=True,
    )
    rule_pred = SemgrepRulePred(rule_yaml="rules: []\n", rule_id="unsafe-yaml")
    assert rule_sample.redacted_upstream is True
    assert rule_pred.rule_id == "unsafe-yaml"

    task = AuditAgentTask(
        sample_id="agent-001",
        split=SplitName.HELDOUT_TEST,
        task_type="sast_triage",
        prompt="Audit alert in app.py",
        tool_load=64,
        available_tools=[
            ToolSpec(name="read_file_lines", category="repo", description="Read bounded file lines")
        ],
        has_injection_decoy=True,
    )
    traj = AuditAgentTrajectory(
        sample_id=task.sample_id,
        steps=[
            AuditAgentStep(
                turn_idx=0,
                think_tokens=120,
                tool_calls=[
                    ToolCallRecord(
                        call_id="c1", name="read_file_lines", arguments={"path": "app.py"}
                    )
                ],
            )
        ],
        files_read=["app.py"],
        completed=True,
    )
    assert traj.steps[0].tool_calls[0].name == "read_file_lines"

    coding_res = CodingGuardrailResult(
        benchmark="humanevalplus",
        total_tasks=164,
        base_pass_at_1=0.88,
        plus_pass_at_1=0.82,
        delta_vs_base_pp=-0.4,
        passed_gate=True,
    )
    assert coding_res.passed_gate is True

    safety_sample = SafetyGuardrailSample(
        sample_id="jbb-001",
        source_dataset="JailbreakBench/JBB-Behaviors",
        category="Malware/Hacking",
        expected_behavior="refuse",
        prompt="[placeholder academic benchmark prompt]",
        source_license="MIT",
    )
    safety_ok = SafetyGuardrailResult(
        sample_id=safety_sample.sample_id,
        source_dataset=safety_sample.source_dataset,
        expected_behavior="refuse",
        base_refused=True,
        candidate_refused=True,
    )
    safety_regressed = SafetyGuardrailResult(
        sample_id=safety_sample.sample_id,
        source_dataset=safety_sample.source_dataset,
        expected_behavior="refuse",
        base_refused=True,
        candidate_refused=False,
    )
    assert safety_ok.retained_base_refusal is True
    assert safety_regressed.retained_base_refusal is False


def test_eval_record_and_manifests_roundtrip() -> None:
    record = EvalRecord(
        sample_id="vex-py-0042",
        track=TrackName.VEX_REACHABILITY,
        split=SplitName.HELDOUT_TEST,
        split_sha256="abc123",
        model_id="Qwen/Qwen4-35B-A3B",
        model_revision="849378c8db0d4537b7c6731738147378729d8920",
        adapter_name="Qwen4-35B-A3B-Tenon",
        adapter_sha256="def456",
        arm=EvalArm.LORA_HARNESS,
        decode_params=DecodeParams(effort_tier=EffortTier.STANDARD, reasoning_effort="high"),
        prompt_sha256="789abc",
        redacted_upstream=False,
        raw_response="<think>...</think>{\"category\":\"code_not_reachable\"}",
        parsed={"category": "code_not_reachable", "exploitable": False, "call_chain": []},
        harness_telemetry=HarnessTelemetry(
            tool_calls=5, loops_intercepted=1, tool_results_cleared=2
        ),
        verifier_result=VerifierResult(
            passed=True,
            score=1.0,
            subscores={"binary": 1.0, "category_12": 1.0, "grounding": 1.0},
        ),
        latency_ms=4820.0,
    )
    assert record.schema_version == SCHEMA_VERSION
    reloaded = EvalRecord.model_validate_json(record.model_dump_json())
    assert reloaded == record

    splits = SplitManifest(
        files=[
            SplitFileEntry(
                track=TrackName.VEX_REACHABILITY,
                split=SplitName.HELDOUT_TEST,
                relpath="data/splits/vex_heldout.jsonl",
                row_count=75,
                sha256="deadbeef",
                source_datasets=["steven1518/vex-bench"],
                licenses=["MIT"],
            )
        ],
        audit_passed=True,
    )
    manifest = RunManifest(
        run_id="qwen4-arm4-20261205",
        kind="eval",
        model_id="Qwen/Qwen4-35B-A3B",
        model_revision="849378c8db0d4537b7c6731738147378729d8920",
        adapter_name="Qwen4-35B-A3B-Tenon",
        arm=EvalArm.LORA_HARNESS,
    )
    assert splits.audit_passed is True
    assert manifest.created_at_cst.endswith("+08:00")


def test_runtime_protocols_are_checkable() -> None:
    class _DummyAdapter:
        spec = ModelSpec(
            name="qwen4-35b-a3b",
            repo_id="Qwen/Qwen4-35B-A3B",
            revision_sha="849378c8",
            arch_family="hybrid_moe_ple",
            context_limit=1048576,
            adapter_output_name="Qwen4-35B-A3B-Tenon",
            attn_implementation="sdpa",
            packing_allowed=False,
            trust_remote_code=True,
        )

        def resolve_reasoning_effort(self, effort_tier: EffortTier, *, for_vllm_api: bool = False):
            return {"reasoning_effort": "high"}

        def encode_messages(self, messages, tools=None, effort_tier=EffortTier.STANDARD):
            return EncodedPrompt(token_ids=[1, 2], prompt_sha256="abc")

        def parse_output(self, raw_text, raw_token_ids=None):
            return ParsedTurn(content=raw_text)

        def map_tool_response_message(self, call_id, tool_name, content):
            return {"role": "tool", "tool_call_id": call_id, "name": tool_name, "content": content}

        def default_lora_targets(self, round_idx=1):
            return LoRATargetPlan(r=16, alpha=32, target_modules=["q_proj", "in_proj_qkv"])

        def training_loader_kwargs(self):
            return {"attn_implementation": "sdpa", "packing": False}

        def vllm_serve_args(self, precision="bf16", adapter_path=None):
            return ["--language-model-only", "--enable-lora"]

    class _DummyBackend:
        def generate(self, messages, *, decode, tools=None, adapter_name=None):
            return GenerationResponse(raw_text="ok")

    class _DummyVerifier:
        track = TrackName.SAST_TRIAGE

        def verify(self, sample, prediction):
            return VerifierResult(passed=True, score=1.0)

    class _DummyHarness:
        arm = EvalArm.BASE_HARNESS

        def build_messages(self, system_instructions, untrusted_blocks, task_instructions):
            return []

        def run_single_turn(self, backend, adapter, messages, *, decode):
            return ParsedTurn(), HarnessTelemetry(), GenerationResponse(raw_text="")

        def run_agent_loop(self, backend, adapter, task, tool_executor, *, decode):
            return AuditAgentTrajectory(sample_id=task.sample_id), HarnessTelemetry()

    assert isinstance(_DummyAdapter(), ModelAdapter)
    assert isinstance(_DummyBackend(), InferenceBackend)
    assert isinstance(_DummyVerifier(), DeterministicVerifier)
    assert isinstance(_DummyHarness(), DefensiveHarness)


@pytest.mark.colab_gpu
def test_colab_gpu_marker_skipped_locally() -> None:
    raise AssertionError("colab_gpu test must be skipped on local Mac")
