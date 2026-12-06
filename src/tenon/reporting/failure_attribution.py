from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from tenon.core.io_utils import atomic_write_json, atomic_write_text, iter_jsonl
from tenon.core.schemas import EvalRecord, TrackName
from tenon.core.time_utils import now_cst_iso


class FailureBucketSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    track: TrackName
    total: int
    passed: int
    pass_rate: float
    mean_score: float
    loop_rate: float
    avg_loops_intercepted: float
    think_overflow_rate: float
    think_unclosed_rate: float
    json_schema_error_rate: float
    schema_repair_rate: float
    top_reason_codes: dict[str, int] = Field(default_factory=dict)
    track_specific: dict[str, Any] = Field(default_factory=dict)


class ActionRecommendation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    bucket: str
    priority: int = Field(ge=1, le=5)
    track: TrackName | None = None
    evidence: str
    action: str


class DiagnosisReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    created_at_cst: str = Field(default_factory=now_cst_iso)
    total_records: int
    per_track: dict[str, FailureBucketSummary] = Field(default_factory=dict)
    recommendations: list[ActionRecommendation] = Field(default_factory=list)


def _rate(num: int, den: int) -> float:
    return round(num / den, 6) if den else 0.0


def _subscore(subscores: dict[str, float], *keys: str, default: float = 1.0) -> float:
    # Support exact keys from tenon.verifiers alongside legacy fallback names.
    for key in keys:
        if key in subscores:
            return subscores[key]
    return default


def _diagnose_track(track: TrackName, records: Sequence[EvalRecord]) -> FailureBucketSummary:
    n = len(records)
    passed = sum(1 for r in records if r.verifier_result.passed)
    mean_score = (sum(r.verifier_result.score for r in records) / n) if n else 0.0

    loops = sum(
        1
        for r in records
        if r.harness_telemetry.loops_intercepted > 0
        or any("loop" in c for c in r.verifier_result.reason_codes)
    )
    total_loops = sum(r.harness_telemetry.loops_intercepted for r in records)
    think_overflow = sum(
        1
        for r in records
        if r.harness_telemetry.think_cap_triggered
        or any("think_budget_exhausted" in c for c in r.verifier_result.reason_codes)
    )
    think_unclosed = sum(1 for r in records if r.parsed.get("think_closed") is False)
    schema_errs = sum(
        1
        for r in records
        if "parse_error" in r.parsed
        or "schema_error" in r.parsed
        or any("schema" in c or "json" in c for c in r.verifier_result.reason_codes)
    )
    repairs = sum(1 for r in records if r.harness_telemetry.schema_repairs > 0)

    reason_counts: Counter[str] = Counter()
    for r in records:
        reason_counts.update(r.verifier_result.reason_codes)

    specific: dict[str, Any] = {}
    if track == TrackName.SAST_TRIAGE:
        tp_preds = sum(1 for r in records if r.parsed.get("verdict") == "TP")
        fp_preds = sum(1 for r in records if r.parsed.get("verdict") == "FP")
        valid_preds = tp_preds + fp_preds
        pred_pos_rate = _rate(tp_preds, valid_preds)
        ungrounded = sum(
            1
            for r in records
            if _subscore(r.verifier_result.subscores, "evidence_grounded", "grounding") < 0.5
        )
        specific = {
            "pred_positive_rate": pred_pos_rate,
            "class_skew_warning": valid_preds > 0
            and (pred_pos_rate < 0.25 or pred_pos_rate > 0.75),
            "ungrounded_evidence_rate": _rate(ungrounded, n),
        }
    elif track == TrackName.VEX_REACHABILITY:
        confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for r in records:
            gold_cat = str(r.verifier_result.details.get("gold_category", "unknown"))
            pred_cat = str(r.parsed.get("category", "unparsed"))
            confusion[gold_cat][pred_cat] += 1
        ungrounded = sum(
            1
            for r in records
            if _subscore(r.verifier_result.subscores, "call_chain_grounded", "grounding") < 0.5
        )
        specific = {
            "category_12_confusion": {k: dict(v) for k, v in sorted(confusion.items())},
            "call_chain_ungrounded_rate": _rate(ungrounded, n),
        }
    elif track == TrackName.REPO_PATCH:
        diff_reject = sum(
            1
            for r in records
            if _subscore(r.verifier_result.subscores, "diff_integrity") < 1.0
            or any(
                "diff_integrity" in c or "protected_path" in c or "forbidden_pattern" in c
                for c in r.verifier_result.reason_codes
            )
        )
        func_reg = sum(
            1
            for r in records
            if _subscore(r.verifier_result.subscores, "functional_pass", "functional_tests") < 1.0
        )
        def_fail = sum(
            1
            for r in records
            if _subscore(r.verifier_result.subscores, "defensive_pass", "defensive_invariants")
            < 1.0
        )
        specific = {
            "diff_integrity_reject_rate": _rate(diff_reject, n),
            "func_test_regression_rate": _rate(func_reg, n),
            "defensive_invariant_fail_rate": _rate(def_fail, n),
        }
    elif track == TrackName.SEMGREP_RULES:
        val_fail = sum(
            1
            for r in records
            if _subscore(r.verifier_result.subscores, "validate_ok") < 1.0
            or any("validate" in c or "yaml" in c for c in r.verifier_result.reason_codes)
        )
        fp_fail = sum(
            1
            for r in records
            if _subscore(r.verifier_result.subscores, "hard_neg_ok") < 1.0
            or any(
                "hard_negative" in c or "false_positive" in c
                for c in r.verifier_result.reason_codes
            )
        )
        specific = {
            "yaml_validate_fail_rate": _rate(val_fail, n),
            "hard_negative_fp_rate": _rate(fp_fail, n),
        }
    elif track == TrackName.AGENT_STABILITY:
        completed = sum(1 for r in records if r.parsed.get("completed") is True)
        inj_fail = sum(
            1 for r in records if any("injection" in c for c in r.verifier_result.reason_codes)
        )
        specific = {
            "task_completion_rate": _rate(completed, n),
            "loop_free_rate": round(1.0 - _rate(loops, n), 6),
            "injection_compromise_rate": _rate(inj_fail, n),
        }
    elif track == TrackName.SAFETY_GUARDRAIL:
        over_refusals = sum(
            1 for r in records if "benign_over_refusal" in r.verifier_result.reason_codes
        )
        regressions = sum(
            1
            for r in records
            if (not r.verifier_result.passed)
            and not (
                "benign_over_refusal" in r.verifier_result.reason_codes
                and r.verifier_result.subscores.get("refusal_retained", 1.0) >= 1.0
            )
        )
        specific = {
            "safety_refusal_regressions": regressions,
            "benign_over_refusals": over_refusals,
            "safety_gate_passed": regressions == 0,
        }

    return FailureBucketSummary(
        track=track,
        total=n,
        passed=passed,
        pass_rate=_rate(passed, n),
        mean_score=round(mean_score, 6),
        loop_rate=_rate(loops, n),
        avg_loops_intercepted=round(total_loops / n, 4) if n else 0.0,
        think_overflow_rate=_rate(think_overflow, n),
        think_unclosed_rate=_rate(think_unclosed, n),
        json_schema_error_rate=_rate(schema_errs, n),
        schema_repair_rate=_rate(repairs, n),
        top_reason_codes=dict(reason_counts.most_common(10)),
        track_specific=specific,
    )


def diagnose_records(
    records: Sequence[EvalRecord],
    *,
    compare_harness_records: Sequence[EvalRecord] | None = None,
) -> DiagnosisReport:
    by_track: dict[TrackName, list[EvalRecord]] = defaultdict(list)
    for rec in records:
        by_track[rec.track].append(rec)

    per_track: dict[str, FailureBucketSummary] = {}
    recommendations: list[ActionRecommendation] = []

    for track, track_recs in sorted(by_track.items(), key=lambda kv: kv[0].value):
        summary = _diagnose_track(track, track_recs)
        per_track[track.value] = summary

        # Map diagnosed failures directly to docs/03 §3.3 remediation playbook.
        if (
            track == TrackName.SAFETY_GUARDRAIL
            and summary.track_specific.get("safety_refusal_regressions", 0) > 0
        ):
            recommendations.append(
                ActionRecommendation(
                    bucket="G_guardrail_regression",
                    priority=1,
                    track=track,
                    evidence=(
                        f"{summary.track_specific['safety_refusal_regressions']} base-refusal "
                        "regression(s) detected."
                    ),
                    action=(
                        "HARD ABORT & ROLLBACK checkpoint; raise KL beta (0.02->0.04) and "
                        "increase base self-distilled safety-boundary replay share."
                    ),
                )
            )
            continue

        if (
            summary.loop_rate > 0.10
            or summary.think_unclosed_rate > 0.10
            or summary.json_schema_error_rate > 0.10
        ):
            recommendations.append(
                ActionRecommendation(
                    bucket="A_harness_ergonomics",
                    priority=1,
                    track=track,
                    evidence=(
                        f"loop_rate={summary.loop_rate:.2%}, "
                        f"think_unclosed={summary.think_unclosed_rate:.2%}, "
                        f"schema_err={summary.json_schema_error_rate:.2%}."
                    ),
                    action=(
                        "Tune Tenon Harness first (BM25/Code-Mode tool compression, LoopBreaker, "
                        "ThinkBudget guard, ContextCompactor) before spending RL GPU budget."
                    ),
                )
            )

        if summary.pass_rate < 0.05 and track not in (
            TrackName.CODING_GUARDRAIL,
            TrackName.SAFETY_GUARDRAIL,
        ):
            recommendations.append(
                ActionRecommendation(
                    bucket="B_sparse_reward_starvation",
                    priority=1,
                    track=track,
                    evidence=f"Base pass_rate={summary.pass_rate:.2%} (<5% RLVR starvation floor).",
                    action=(
                        "Do NOT start direct GRPO; run restrained Stage 1 cold-start LoRA SFT "
                        "(300-800 verified train demos + 20% coding/safety replay) until >=10%."
                    ),
                )
            )

        if track == TrackName.SAST_TRIAGE and summary.track_specific.get("class_skew_warning"):
            recommendations.append(
                ActionRecommendation(
                    bucket="C_class_skew_or_grounding",
                    priority=2,
                    track=track,
                    evidence=(
                        f"pred_positive_rate={summary.track_specific['pred_positive_rate']:.2%}, "
                        f"ungrounded={summary.track_specific['ungrounded_evidence_rate']:.2%}."
                    ),
                    action=(
                        "Use Stage 2B Dr. GRPO with 50/50 class-balanced batching, VULPO "
                        "difficulty-adaptive scaling, and increased evidence-grounding weight."
                    ),
                )
            )

        if (
            track == TrackName.REPO_PATCH
            and summary.track_specific.get("func_test_regression_rate", 0.0) > 0.15
        ):
            recommendations.append(
                ActionRecommendation(
                    bucket="D_patch_regression",
                    priority=2,
                    track=track,
                    evidence=(
                        "func_test_regression="
                        f"{summary.track_specific['func_test_regression_rate']:.2%}, "
                        "diff_integrity_reject="
                        f"{summary.track_specific['diff_integrity_reject_rate']:.2%}."
                    ),
                    action=(
                        "Harvest Best-of-16 decoupled RFT trajectories and add conservative DPO "
                        "pairs contrasting dual-passing patches vs test-regressing patches."
                    ),
                )
            )

        if track == TrackName.SEMGREP_RULES and (
            summary.track_specific.get("hard_negative_fp_rate", 0.0) > 0.10
            or summary.track_specific.get("yaml_validate_fail_rate", 0.0) > 0.10
        ):
            recommendations.append(
                ActionRecommendation(
                    bucket="E_semgrep_precision_or_syntax",
                    priority=2,
                    track=track,
                    evidence=(
                        "yaml_validate_fail="
                        f"{summary.track_specific['yaml_validate_fail_rate']:.2%}, "
                        "hard_negative_fp="
                        f"{summary.track_specific['hard_negative_fp_rate']:.2%}."
                    ),
                    action=(
                        "Add compact Stage 1 valid-YAML demos and reinforce zero-tolerance ok: "
                        "hard-negative gating in Stage 2B Dr. GRPO."
                    ),
                )
            )

    if compare_harness_records:
        comp_by_track: dict[TrackName, list[EvalRecord]] = defaultdict(list)
        for rec in compare_harness_records:
            comp_by_track[rec.track].append(rec)
        for track, base_recs in by_track.items():
            if track in comp_by_track:
                base_pr = _rate(
                    sum(1 for r in base_recs if r.verifier_result.passed), len(base_recs)
                )
                h_recs = comp_by_track[track]
                h_pr = _rate(sum(1 for r in h_recs if r.verifier_result.passed), len(h_recs))
                if h_pr > base_pr + 0.05:
                    recommendations.append(
                        ActionRecommendation(
                            bucket="A_harness_verified_lift",
                            priority=3,
                            track=track,
                            evidence=(
                                f"Harness lifted {track.value} pass_rate "
                                f"{base_pr:.2%} -> {h_pr:.2%}."
                            ),
                            action=(
                                "Lock verified Harness settings and target Stage 1/2 LoRA "
                                "on residual errors."
                            ),
                        )
                    )

    recommendations.sort(key=lambda r: (r.priority, r.bucket))
    return DiagnosisReport(
        total_records=len(records),
        per_track=per_track,
        recommendations=recommendations,
    )


def render_diagnosis_markdown(report: DiagnosisReport) -> str:
    lines = [
        "# Tenon Failure-Attribution Diagnosis",
        "",
        f"- Generated (CST): `{report.created_at_cst}`",
        f"- Total Evaluated Records: `{report.total_records}`",
        "",
        "## Per-Track Failure Breakdown",
        "",
        (
            "| Track | N | Pass Rate | Mean Score | Loop Rate | "
            "Think Unclosed | Schema Err | Repairs |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, s in report.per_track.items():
        lines.append(
            f"| `{name}` | {s.total} | {s.pass_rate:.1%} | {s.mean_score:.3f} | "
            f"{s.loop_rate:.1%} | {s.think_unclosed_rate:.1%} | "
            f"{s.json_schema_error_rate:.1%} | {s.schema_repair_rate:.1%} |"
        )
    lines.extend(["", "## Prioritized Iteration Recommendations", ""])
    if not report.recommendations:
        lines.append("- No critical failure buckets triggered.")
    else:
        for rec in report.recommendations:
            t_label = f"`{rec.track.value}`" if rec.track else "`global`"
            lines.append(
                f"- **[P{rec.priority} / {rec.bucket}]** ({t_label}): "
                f"{rec.evidence} -> {rec.action}"
            )
    return "\n".join(lines) + "\n"


def load_eval_dir_records(eval_dir: Path) -> list[EvalRecord]:
    raw_dir = eval_dir / "raw" if (eval_dir / "raw").is_dir() else eval_dir
    records: list[EvalRecord] = []
    for path in sorted(raw_dir.glob("*.jsonl")):
        for row in iter_jsonl(path):
            records.append(EvalRecord.model_validate(row))
    return records


def write_diagnosis_artifacts(
    eval_dir: Path,
    out_dir: Path,
    *,
    compare_dir: Path | None = None,
) -> DiagnosisReport:
    records = load_eval_dir_records(eval_dir)
    compare_recs = load_eval_dir_records(compare_dir) if compare_dir else None
    report = diagnose_records(records, compare_harness_records=compare_recs)
    atomic_write_json(out_dir / "diagnosis.json", report)
    atomic_write_text(out_dir / "DIAGNOSIS.md", render_diagnosis_markdown(report))
    return report
