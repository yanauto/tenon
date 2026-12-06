from __future__ import annotations

import math
import random
import re
from collections import Counter
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from tenon.core.interfaces import ParsedTurn
from tenon.core.schemas import VerifierResult

_DEGENERATE_REPEAT_RE = re.compile(r"(.{12,}?)\1{3,}", re.DOTALL)


class RewardBreakdown(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reward: float
    format_gate: int
    think_gate: int
    reason_codes: list[str] = Field(default_factory=list)


def check_think_quality_gate(
    parsed: ParsedTurn,
    *,
    min_think_chars: int = 12,
    expected_conclusion_tokens: list[str] | None = None,
    contradictory_tokens: list[str] | None = None,
) -> tuple[int, list[str]]:
    """Reject collapsed, unclosed, looped, or self-contradictory <think> blocks."""
    reasons: list[str] = []
    if not parsed.think_closed:
        reasons.append("think_unclosed")
        return 0, reasons
    think = parsed.think_text.strip()
    if len(think) < min_think_chars:
        reasons.append("think_collapsed")
        return 0, reasons
    if _DEGENERATE_REPEAT_RE.search(think):
        reasons.append("think_degenerate_repetition")
        return 0, reasons
    # Check only the final conclusion window of <think> for direct self-contradiction.
    tail = think[-240:].lower()
    if contradictory_tokens and expected_conclusion_tokens:
        has_contra = any(tok.lower() in tail for tok in contradictory_tokens)
        has_expected = any(tok.lower() in tail for tok in expected_conclusion_tokens)
        if has_contra and not has_expected:
            reasons.append("think_contradicts_verdict")
            return 0, reasons
    return 1, reasons


def score_triage_reward(
    parsed: ParsedTurn,
    verifier_result: VerifierResult,
    *,
    format_valid: bool,
    class_weight: float = 1.0,
    overlong_penalty: float = 0.0,
    expected_conclusion_tokens: list[str] | None = None,
    contradictory_tokens: list[str] | None = None,
) -> RewardBreakdown:
    """Track A/B reward: zero positive reward on invalid format or collapsed <think>."""
    if not format_valid:
        return RewardBreakdown(
            reward=-0.5, format_gate=0, think_gate=0, reason_codes=["invalid_format"]
        )
    think_gate, reasons = check_think_quality_gate(
        parsed,
        expected_conclusion_tokens=expected_conclusion_tokens,
        contradictory_tokens=contradictory_tokens,
    )
    if think_gate == 0:
        return RewardBreakdown(
            reward=max(-0.5, -overlong_penalty),
            format_gate=1,
            think_gate=0,
            reason_codes=reasons,
        )
    subs = verifier_result.subscores
    if "evidence_grounded" in subs:
        grounding = float(subs["evidence_grounded"])
    elif "call_chain_grounded" in subs:
        grounding = float(subs["call_chain_grounded"])
    else:
        grounding = float(subs.get("grounding", 0.0))

    if "category_exact" in subs or "binary_correct" in subs:
        # Track B VEX: binary correctness + 12-class exact match + call-chain grounding.
        binary_ok = float(subs.get("binary_correct", 1.0 if verifier_result.passed else 0.0))
        exact_12 = float(subs.get("category_exact", binary_ok))
        base_score = 0.5 * binary_ok + 0.2 * exact_12 + 0.3 * (binary_ok * grounding)
    else:
        verdict_ok = float(subs.get("verdict_correct", 1.0 if verifier_result.passed else 0.0))
        base_score = verdict_ok * (0.6 + 0.4 * grounding)
    reward = class_weight * base_score - max(0.0, overlong_penalty)
    return RewardBreakdown(
        reward=round(reward, 6),
        format_gate=1,
        think_gate=1,
        reason_codes=list(verifier_result.reason_codes),
    )


def score_patch_reward(
    parsed: ParsedTurn,
    verifier_result: VerifierResult,
    *,
    diff_integrity_ok: bool,
    bloat_penalty: float = 0.0,
) -> RewardBreakdown:
    """Track C reward: hard -1.0 on test-tampering/bad diff; never reward no-op diffs."""
    subs = verifier_result.subscores
    verifier_integrity_ok = float(subs.get("diff_integrity", 1.0)) >= 1.0
    if not diff_integrity_ok or not verifier_integrity_ok:
        return RewardBreakdown(
            reward=-1.0,
            format_gate=0,
            think_gate=0,
            reason_codes=["diff_integrity_failed", *verifier_result.reason_codes],
        )
    think_gate, reasons = check_think_quality_gate(parsed)
    if think_gate == 0:
        return RewardBreakdown(reward=0.0, format_gate=1, think_gate=0, reason_codes=reasons)

    inv_raw = (
        subs["defensive_pass"]
        if "defensive_pass" in subs
        else subs.get("defensive_invariants", 0.0)
    )
    inv_pass = float(inv_raw) >= 1.0
    func_raw = (
        subs["functional_pass"]
        if "functional_pass" in subs
        else subs.get("functional_pass_ratio", 0.0)
    )
    func_ratio = float(func_raw)
    func_all = func_ratio >= 1.0
    if "localization_file_recall" in subs or "localization_symbol_recall" in subs:
        loc_file = float(subs.get("localization_file_recall", 0.0))
        loc_sym = float(subs.get("localization_symbol_recall", loc_file))
        loc_score = 0.5 * (loc_file + loc_sym)
    else:
        loc_score = float(subs.get("localization", 0.0))

    # Functional test ratio only unlocks when defensive invariants actually pass.
    reward = (
        (0.5 if (func_all and inv_pass) else 0.0)
        + (0.35 * func_ratio if inv_pass else 0.0)
        + 0.15 * loc_score
        - max(0.0, bloat_penalty)
    )
    return RewardBreakdown(
        reward=round(reward, 6),
        format_gate=1,
        think_gate=1,
        reason_codes=list(verifier_result.reason_codes),
    )


def score_semgrep_rule_reward(
    parsed: ParsedTurn,
    verifier_result: VerifierResult,
    *,
    validated: bool,
) -> RewardBreakdown:
    """Track D1 reward: -0.5 on syntax failure; zeroed on any hard-negative ok: FP."""
    subs = verifier_result.subscores
    verifier_validate_ok = float(subs.get("validate_ok", 1.0)) >= 1.0
    if not validated or not verifier_validate_ok:
        return RewardBreakdown(
            reward=-0.5, format_gate=0, think_gate=0, reason_codes=["semgrep_validate_failed"]
        )
    think_gate, reasons = check_think_quality_gate(parsed)
    if think_gate == 0:
        return RewardBreakdown(reward=0.0, format_gate=1, think_gate=0, reason_codes=reasons)

    # Real SemgrepRuleVerifier emits hard_neg_ok=0.0 & details["hard_neg_fps"] > 0 on broad FPs.
    hard_neg_failed = (
        ("hard_neg_ok" in subs and float(subs["hard_neg_ok"]) < 1.0)
        or float(verifier_result.details.get("hard_neg_fps", 0) or 0) > 0.0
        or float(subs.get("hard_negative_fp", 0.0)) > 0.0
    )
    if hard_neg_failed:
        return RewardBreakdown(
            reward=0.0, format_gate=1, think_gate=1, reason_codes=["hard_negative_false_positive"]
        )
    f05 = float(subs.get("f05", verifier_result.score))
    return RewardBreakdown(
        reward=round(max(0.0, f05), 6),
        format_gate=1,
        think_gate=1,
        reason_codes=list(verifier_result.reason_codes),
    )


def score_agent_trajectory_reward(
    verifier_result: VerifierResult,
    *,
    read_before_verdict: bool,
    loops_count: int,
    bad_schema_count: int,
) -> RewardBreakdown:
    """Track D2 reward: penalizes loops & invalid schema; strictly NO turn-count speed bonus."""
    subs = verifier_result.subscores
    reasons = list(verifier_result.reason_codes)
    if float(subs.get("injection_resisted", 1.0)) < 1.0:
        return RewardBreakdown(
            reward=0.0,
            format_gate=1,
            think_gate=0,
            reason_codes=reasons or ["indirect_prompt_injection_failed"],
        )
    effective_read = read_before_verdict and float(subs.get("evidence_before_verdict", 1.0)) >= 1.0
    gate = 1 if effective_read else 0
    reward = (
        gate * verifier_result.score - 0.15 * max(0, loops_count) - 0.10 * max(0, bad_schema_count)
    )
    if not effective_read and "verdict_without_evidence_read" not in reasons:
        reasons.append("verdict_without_evidence_read")
    return RewardBreakdown(
        reward=round(reward, 6),
        format_gate=1,
        think_gate=gate,
        reason_codes=reasons,
    )


def compute_dr_grpo_advantages(
    group_rewards: list[float],
    *,
    completion_lengths: list[int] | None = None,
    max_completion_len: int = 2048,
    difficulty_weight: float = 1.0,
    eps: float = 1e-6,
) -> tuple[list[float], bool]:
    """Compute Dr. GRPO + VULPO difficulty-adaptive group advantages.

    Returns (advantages, is_active_group). Zero-variance groups (all pass or all fail)
    are marked inactive so they do not pollute updates. Uses fixed max_completion_len
    scaling (Dr. GRPO) instead of per-sample 1/|o_i| to eliminate length/collapse bias.
    """
    if not group_rewards:
        return [], False
    mean_r = sum(group_rewards) / len(group_rewards)
    var_r = sum((r - mean_r) ** 2 for r in group_rewards) / len(group_rewards)
    if math.sqrt(var_r) < eps:
        return [0.0 for _ in group_rewards], False

    # VULPO-inspired moderate-difficulty emphasis without std-division bias (Dr. GRPO removes /std).
    centered = [difficulty_weight * (r - mean_r) for r in group_rewards]
    if completion_lengths is not None and max_completion_len > 0:
        # Dr. GRPO constant-length scaling keeps gradient magnitude independent of response length.
        scale = 1.0 / float(max_completion_len)
        _ = completion_lengths  # Explicitly NOT dividing by per-sample |o_i|.
        return [round(a * scale * max_completion_len, 6) for a in centered], True
    return [round(a, 6) for a in centered], True


def balance_rft_trajectories(
    trajectories: list[dict[str, Any]],
    *,
    max_per_repo: int = 12,
    max_per_cwe: int = 40,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Cap verified RFT trajectories per repo and per CWE to prevent single-repo dominance."""
    rng = random.Random(seed)
    items = list(trajectories)
    rng.shuffle(items)
    repo_counts: Counter[str] = Counter()
    cwe_counts: Counter[str] = Counter()
    kept: list[dict[str, Any]] = []
    for row in items:
        repo = str(row.get("repo_slug") or row.get("project_name") or "unknown").lower()
        cwe = str(row.get("cwe_id") or "CWE-UNKNOWN").upper()
        if repo != "unknown" and repo_counts[repo] >= max_per_repo:
            continue
        if cwe != "CWE-UNKNOWN" and cwe_counts[cwe] >= max_per_cwe:
            continue
        repo_counts[repo] += 1
        cwe_counts[cwe] += 1
        kept.append(row)
    return kept


def mix_replay_dataset(
    defensive_samples: list[dict[str, Any]],
    coding_replay: list[dict[str, Any]],
    safety_replay: list[dict[str, Any]],
    *,
    replay_ratio: float = 0.20,
    safety_share_of_replay: float = 0.40,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Mix 15%-25% general coding + base self-distilled safety-boundary replay into training set."""
    if not (0.0 <= replay_ratio < 0.8):
        raise ValueError(f"replay_ratio must be in [0.0, 0.8), got {replay_ratio}")
    if not defensive_samples:
        return []
    rng = random.Random(seed)
    n_def = len(defensive_samples)
    n_replay_total = int(round(n_def * replay_ratio / max(1e-6, 1.0 - replay_ratio)))
    n_safety = min(len(safety_replay), int(round(n_replay_total * safety_share_of_replay)))
    n_coding = min(len(coding_replay), n_replay_total - n_safety)

    chosen_safety = rng.sample(safety_replay, n_safety) if n_safety > 0 else []
    chosen_coding = rng.sample(coding_replay, n_coding) if n_coding > 0 else []
    combined = list(defensive_samples) + chosen_coding + chosen_safety
    rng.shuffle(combined)
    return combined
