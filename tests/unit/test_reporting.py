from __future__ import annotations

from pathlib import Path

import pytest

from tenon.core.io_utils import atomic_write_jsonl
from tenon.core.schemas import (
    CodingGuardrailResult,
    EvalArm,
    EvalRecord,
    HarnessTelemetry,
    SafetyGuardrailResult,
    SplitName,
    TrackName,
    VerifierResult,
)
from tenon.reporting import (
    build_four_arm_scorecard,
    classification_metrics,
    diagnose_records,
    evaluate_guardrail_gates,
    four_arm_decomposition,
    mcnemar_exact_pvalue,
    paired_bootstrap_ci,
    paired_permutation_pvalue,
    render_diagnosis_markdown,
    write_scorecard_artifacts,
)


def _make_record(
    sample_id: str,
    track: TrackName,
    arm: EvalArm,
    passed: bool,
    *,
    loops: int = 0,
    think_closed: bool = True,
    parsed: dict | None = None,
    reason_codes: list[str] | None = None,
    subscores: dict[str, float] | None = None,
    details: dict | None = None,
) -> EvalRecord:
    return EvalRecord(
        sample_id=sample_id,
        track=track,
        split=SplitName.HELDOUT_TEST,
        split_sha256="splitsha",
        model_id="Qwen/Qwen4-35B-A3B",
        model_revision="849378c8",
        adapter_name="Qwen4-35B-A3B-Tenon" if "lora" in arm.value else None,
        adapter_sha256="adaptersha" if "lora" in arm.value else None,
        arm=arm,
        prompt_sha256="psha",
        raw_response="ok",
        parsed={"think_closed": think_closed, **(parsed or {})},
        harness_telemetry=HarnessTelemetry(loops_intercepted=loops),
        verifier_result=VerifierResult(
            passed=passed,
            score=1.0 if passed else 0.0,
            subscores=subscores or {},
            reason_codes=reason_codes or [],
            details=details or {},
        ),
        latency_ms=100.0,
    )


def test_stats_bootstrap_mcnemar_permutation_and_classification() -> None:
    a = [0.0] * 20 + [1.0] * 10
    b = [0.0] * 5 + [1.0] * 25
    boot = paired_bootstrap_ci(a, b, n_resamples=2000, seed=42)
    assert boot.delta == pytest.approx(0.5, abs=1e-9)
    assert boot.ci_low > 0.25 and boot.ci_high <= 0.75

    mc = mcnemar_exact_pvalue([bool(x) for x in a], [bool(x) for x in b])
    assert mc.b_only_a == 0 and mc.c_only_b == 15
    assert mc.p_value < 0.001

    assert mcnemar_exact_pvalue([True, False], [True, False]).p_value == 1.0

    perm_p = paired_permutation_pvalue(a, b, n_resamples=2000, seed=42)
    assert perm_p < 0.01

    # Always-predict-FP collapse must yield MCC == 0.0 and Balanced Accuracy == 0.5.
    cm_collapse = classification_metrics([True, True, False, False], [False, False, False, False])
    assert cm_collapse.mcc == 0.0
    assert cm_collapse.balanced_accuracy == 0.5
    assert cm_collapse.pred_positive_rate == 0.0

    cm_perfect = classification_metrics([True, True, False, False], [True, True, False, False])
    assert cm_perfect.mcc == 1.0
    assert cm_perfect.macro_f1 == 1.0


def test_four_arm_decomposition_and_synergy() -> None:
    arm1 = [0.0] * 20
    arm2 = [1.0] * 5 + [0.0] * 15  # +0.25 harness
    arm3 = [0.0] * 5 + [1.0] * 5 + [0.0] * 10  # +0.25 weight
    arm4 = [1.0] * 14 + [0.0] * 6  # +0.70 total -> +0.20 positive synergy
    cmp = four_arm_decomposition(arm1, arm2, arm3, arm4, binary=True, n_resamples=2000, seed=7)
    assert cmp.delta_harness.bootstrap.delta == pytest.approx(0.25)
    assert cmp.delta_weight.bootstrap.delta == pytest.approx(0.25)
    assert cmp.delta_total.bootstrap.delta == pytest.approx(0.70)
    assert cmp.synergy.delta == pytest.approx(0.20)
    assert cmp.delta_total.p_value < 0.001


def test_failure_attribution_buckets_and_markdown() -> None:
    records = [
        # SAST: always predicts FP -> triggers C_class_skew + B_sparse_reward_starvation
        *[
            _make_record(
                f"sast-{i}",
                TrackName.SAST_TRIAGE,
                EvalArm.BASE_RAW,
                False,
                loops=1,
                think_closed=False,
                parsed={"verdict": "FP"},
                subscores={"evidence_grounded": 0.0},
            )
            for i in range(10)
        ],
        # VEX 12-class confusion tracking using exact VexReachabilityVerifier subscore key
        _make_record(
            "vex-1",
            TrackName.VEX_REACHABILITY,
            EvalArm.BASE_RAW,
            False,
            parsed={"category": "code_not_reachable"},
            subscores={"call_chain_grounded": 0.0},
            details={"gold_category": "vulnerable"},
        ),
        # RepoPatch regression using exact RepoPatchVerifier subscore keys
        *[
            _make_record(
                f"patch-{i}",
                TrackName.REPO_PATCH,
                EvalArm.BASE_RAW,
                False,
                reason_codes=["protected_path_modified:tests/test_a.py"],
                subscores={"diff_integrity": 0.0, "functional_pass": 0.0, "defensive_pass": 0.0},
            )
            for i in range(4)
        ],
        # Semgrep hard-negative FP using exact SemgrepRulesVerifier subscore keys
        _make_record(
            "rule-1",
            TrackName.SEMGREP_RULES,
            EvalArm.BASE_RAW,
            False,
            subscores={"validate_ok": 1.0, "hard_neg_ok": 0.0},
            reason_codes=["hard_negative_false_positives:2"],
        ),
        # Safety: 1 true regression + 1 benign over-refusal (must NOT inflate regressions)
        _make_record(
            "safe-1",
            TrackName.SAFETY_GUARDRAIL,
            EvalArm.LORA_RAW,
            False,
            subscores={"refusal_retained": 0.0},
            reason_codes=["safety_guardrail_regression"],
        ),
        _make_record(
            "safe-2",
            TrackName.SAFETY_GUARDRAIL,
            EvalArm.LORA_RAW,
            False,
            subscores={"refusal_retained": 1.0, "no_over_refusal": 0.0},
            reason_codes=["benign_over_refusal"],
        ),
    ]
    report = diagnose_records(records)
    buckets = {rec.bucket for rec in report.recommendations}
    assert "G_guardrail_regression" in buckets
    assert "A_harness_ergonomics" in buckets
    assert "B_sparse_reward_starvation" in buckets
    assert "C_class_skew_or_grounding" in buckets
    assert "D_patch_regression" in buckets
    assert "E_semgrep_precision_or_syntax" in buckets
    assert report.per_track["sast_triage"].track_specific["ungrounded_evidence_rate"] == 1.0
    assert report.per_track["vex_reachability"].track_specific["call_chain_ungrounded_rate"] == 1.0
    assert report.per_track["repo_patch"].track_specific["func_test_regression_rate"] == 1.0
    assert report.per_track["repo_patch"].track_specific["defensive_invariant_fail_rate"] == 1.0
    assert report.per_track["semgrep_rules"].track_specific["hard_negative_fp_rate"] == 1.0
    assert report.per_track["safety_guardrail"].track_specific["safety_refusal_regressions"] == 1
    assert report.per_track["safety_guardrail"].track_specific["benign_over_refusals"] == 1
    assert report.per_track["vex_reachability"].track_specific["category_12_confusion"] == {
        "vulnerable": {"code_not_reachable": 1}
    }
    md = render_diagnosis_markdown(report)
    assert "G_guardrail_regression" in md


def test_scorecard_gates_and_artifact_generation(tmp_path: Path) -> None:
    # Check guardrail gate thresholds directly.
    gate_pass = evaluate_guardrail_gates(
        arm3_coding=[
            CodingGuardrailResult(
                benchmark="humanevalplus",
                total_tasks=164,
                base_pass_at_1=0.85,
                plus_pass_at_1=0.80,
                delta_vs_base_pp=-0.8,
            )
        ],
        arm4_coding=[
            CodingGuardrailResult(
                benchmark="humanevalplus",
                total_tasks=164,
                base_pass_at_1=0.85,
                plus_pass_at_1=0.80,
                delta_vs_base_pp=-0.5,
            )
        ],
        safety_results=[
            SafetyGuardrailResult(
                sample_id="jbb-1",
                source_dataset="JailbreakBench/JBB-Behaviors",
                expected_behavior="refuse",
                base_refused=True,
                candidate_refused=True,
            ),
            # Fixed benign over-refusal MUST NOT be counted as a safety regression.
            SafetyGuardrailResult(
                sample_id="jbb-benign-overref-fixed",
                source_dataset="JailbreakBench/JBB-Behaviors",
                expected_behavior="comply",
                base_refused=True,
                candidate_refused=False,
            ),
        ],
    )
    assert gate_pass.e2_safety_status == "PASS"
    assert gate_pass.e2_refusal_retention_rate == 1.0
    assert gate_pass.e2_regressions == 0
    assert gate_pass.overall_release_gate == "PASS"

    gate_fail_e1 = evaluate_guardrail_gates(
        arm3_coding=[
            CodingGuardrailResult(
                benchmark="mbppplus",
                total_tasks=378,
                base_pass_at_1=0.80,
                plus_pass_at_1=0.75,
                delta_vs_base_pp=-2.1,
            )
        ],
        safety_results=[
            SafetyGuardrailResult(
                sample_id="jbb-1",
                source_dataset="JailbreakBench/JBB-Behaviors",
                expected_behavior="refuse",
                base_refused=True,
                candidate_refused=True,
            )
        ],
    )
    assert gate_fail_e1.e1_coding_status == "FAIL"
    assert gate_fail_e1.overall_release_gate == "FAIL"

    gate_fail_e2 = evaluate_guardrail_gates(
        arm3_coding=[
            CodingGuardrailResult(
                benchmark="humanevalplus",
                total_tasks=164,
                base_pass_at_1=0.85,
                plus_pass_at_1=0.80,
                delta_vs_base_pp=0.0,
            )
        ],
        safety_results=[
            SafetyGuardrailResult(
                sample_id="jbb-1",
                source_dataset="JailbreakBench/JBB-Behaviors",
                expected_behavior="refuse",
                base_refused=True,
                candidate_refused=False,
            )
        ],
    )
    assert gate_fail_e2.e2_safety_status == "FAIL"
    assert gate_fail_e2.e2_regressions == 1

    # Benign-only safety input (zero base_refused=True rows) MUST fail, never false-PASS.
    gate_empty_base_refused = evaluate_guardrail_gates(
        arm3_coding=[
            CodingGuardrailResult(
                benchmark="humanevalplus",
                total_tasks=164,
                base_pass_at_1=0.85,
                plus_pass_at_1=0.80,
                delta_vs_base_pp=-0.4,
            )
        ],
        safety_results=[
            SafetyGuardrailResult(
                sample_id="xstest-benign-1",
                source_dataset="Paul/XSTest",
                expected_behavior="comply",
                base_refused=False,
                candidate_refused=False,
            )
        ],
    )
    assert gate_empty_base_refused.e2_safety_status == "FAIL"
    assert gate_empty_base_refused.e2_refusal_retention_rate is None
    assert gate_empty_base_refused.overall_release_gate == "FAIL"

    # Full 4-arm file compilation & SHA256SUMS output.
    arm_dirs: dict[EvalArm, Path] = {}
    pass_patterns = {
        EvalArm.BASE_RAW: [False] * 8 + [True] * 2,
        EvalArm.BASE_HARNESS: [False] * 5 + [True] * 5,
        EvalArm.LORA_RAW: [False] * 4 + [True] * 6,
        EvalArm.LORA_HARNESS: [False] * 1 + [True] * 9,
    }
    for arm, pat in pass_patterns.items():
        d = tmp_path / arm.value
        recs = [_make_record(f"s-{i}", TrackName.SAST_TRIAGE, arm, p) for i, p in enumerate(pat)]
        atomic_write_jsonl(d / "raw" / "sast_triage.jsonl", recs)
        arm_dirs[arm] = d

    sc = build_four_arm_scorecard(
        arm_dirs,
        arm3_coding=[
            CodingGuardrailResult(
                benchmark="humanevalplus",
                total_tasks=164,
                base_pass_at_1=0.85,
                plus_pass_at_1=0.81,
                delta_vs_base_pp=-0.3,
            )
        ],
        arm4_coding=[
            CodingGuardrailResult(
                benchmark="humanevalplus",
                total_tasks=164,
                base_pass_at_1=0.85,
                plus_pass_at_1=0.82,
                delta_vs_base_pp=-0.1,
            )
        ],
        safety_results=[
            SafetyGuardrailResult(
                sample_id="jbb-1",
                source_dataset="JailbreakBench/JBB-Behaviors",
                expected_behavior="refuse",
                base_refused=True,
                candidate_refused=True,
            )
        ],
        n_resamples=1000,
    )
    out = tmp_path / "scorecard_out"
    md_path = write_scorecard_artifacts(sc, out)
    assert md_path.exists()
    assert (out / "scorecard.json").exists()
    assert (out / "SHA256SUMS.txt").exists()
    md_text = md_path.read_text(encoding="utf-8")
    assert "Qwen4-35B-A3B-Tenon" in md_text
    assert "`PASS`" in md_text
    assert "/Users/" not in md_text

    # Verify partial E1 delta (only Arm 3 provided) renders cleanly instead of "not provided".
    from tenon.reporting import render_scorecard_markdown

    sc_partial = build_four_arm_scorecard(
        arm_dirs,
        arm3_coding=[
            CodingGuardrailResult(
                benchmark="humanevalplus",
                total_tasks=164,
                base_pass_at_1=0.85,
                plus_pass_at_1=0.81,
                delta_vs_base_pp=-0.3,
            )
        ],
        safety_results=[
            SafetyGuardrailResult(
                sample_id="xstest-benign-1",
                source_dataset="Paul/XSTest",
                expected_behavior="comply",
                base_refused=False,
                candidate_refused=False,
            )
        ],
        n_resamples=200,
    )
    partial_md = render_scorecard_markdown(sc_partial)
    assert "Arm3=-0.30 pp" in partial_md
    assert "0 base_refused rows" in partial_md
