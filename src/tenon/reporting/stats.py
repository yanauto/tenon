from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict
from scipy.stats import binomtest


class PairedBootstrapResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    n_pairs: int
    mean_a: float
    mean_b: float
    delta: float
    ci_low: float
    ci_high: float
    ci_level: float = 0.95


class McNemarResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    b_only_a: int
    c_only_b: int
    n_discordant: int
    p_value: float


class ClassificationMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tp: int
    fp: int
    tn: int
    fn: int
    accuracy: float
    balanced_accuracy: float
    precision: float
    recall: float
    f1: float
    macro_f1: float
    mcc: float
    pred_positive_rate: float


class ArmDeltaSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    bootstrap: PairedBootstrapResult
    p_value: float
    test_name: str


class FourArmComparison(BaseModel):
    model_config = ConfigDict(extra="forbid")

    n_samples: int
    arm1_mean: float
    arm2_mean: float
    arm3_mean: float
    arm4_mean: float
    delta_harness: ArmDeltaSummary
    delta_weight: ArmDeltaSummary
    delta_total: ArmDeltaSummary
    synergy: PairedBootstrapResult


def paired_bootstrap_ci(
    arm_a: Sequence[float],
    arm_b: Sequence[float],
    *,
    n_resamples: int = 10_000,
    ci: float = 0.95,
    seed: int = 42,
) -> PairedBootstrapResult:
    if len(arm_a) != len(arm_b):
        raise ValueError(f"Paired vectors must have equal length ({len(arm_a)} != {len(arm_b)})")
    n = len(arm_a)
    if n == 0:
        raise ValueError("Cannot compute paired bootstrap on empty sequences.")

    a = np.asarray(arm_a, dtype=np.float64)
    b = np.asarray(arm_b, dtype=np.float64)
    diffs = b - a
    rng = np.random.default_rng(seed)

    # Chunk resampling to keep peak memory bounded even at n_resamples=10_000 on large tracks.
    boot_means = np.empty(n_resamples, dtype=np.float64)
    chunk = 2000
    for start in range(0, n_resamples, chunk):
        end = min(start + chunk, n_resamples)
        idx = rng.integers(0, n, size=(end - start, n))
        boot_means[start:end] = diffs[idx].mean(axis=1)

    alpha = 1.0 - ci
    lo, hi = np.quantile(boot_means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return PairedBootstrapResult(
        n_pairs=n,
        mean_a=float(a.mean()),
        mean_b=float(b.mean()),
        delta=float(diffs.mean()),
        ci_low=float(lo),
        ci_high=float(hi),
        ci_level=ci,
    )


def mcnemar_exact_pvalue(
    pass_a: Sequence[bool],
    pass_b: Sequence[bool],
) -> McNemarResult:
    if len(pass_a) != len(pass_b):
        raise ValueError(f"Paired binary vectors must match ({len(pass_a)} != {len(pass_b)})")
    b_only_a = sum(1 for a, b in zip(pass_a, pass_b, strict=True) if a and not b)
    c_only_b = sum(1 for a, b in zip(pass_a, pass_b, strict=True) if (not a) and b)
    n_disc = b_only_a + c_only_b
    if n_disc == 0:
        p_val = 1.0
    else:
        p_val = float(
            binomtest(min(b_only_a, c_only_b), n_disc, p=0.5, alternative="two-sided").pvalue
        )
    return McNemarResult(
        b_only_a=b_only_a,
        c_only_b=c_only_b,
        n_discordant=n_disc,
        p_value=p_val,
    )


def paired_permutation_pvalue(
    arm_a: Sequence[float],
    arm_b: Sequence[float],
    *,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> float:
    if len(arm_a) != len(arm_b):
        raise ValueError(f"Paired vectors must match ({len(arm_a)} != {len(arm_b)})")
    if len(arm_a) == 0:
        raise ValueError("Cannot run permutation test on empty sequences.")

    diffs = np.asarray(arm_b, dtype=np.float64) - np.asarray(arm_a, dtype=np.float64)
    obs = abs(float(diffs.mean()))
    if obs == 0.0:
        return 1.0

    rng = np.random.default_rng(seed)
    n = len(diffs)
    exceed = 0
    chunk = 2000
    for start in range(0, n_resamples, chunk):
        end = min(start + chunk, n_resamples)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(end - start, n))
        perm_means = np.abs((signs * diffs).mean(axis=1))
        exceed += int(np.sum(perm_means >= obs - 1e-12))

    return float((exceed + 1) / (n_resamples + 1))


def classification_metrics(
    y_true: Sequence[bool],
    y_pred: Sequence[bool],
) -> ClassificationMetrics:
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have equal length.")
    tp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t and p)
    fp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if (not t) and p)
    tn = sum(1 for t, p in zip(y_true, y_pred, strict=True) if (not t) and (not p))
    fn = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t and (not p))
    total = tp + fp + tn + fn

    accuracy = (tp + tn) / total if total else 0.0
    tpr = tp / (tp + fn) if (tp + fn) else 0.0
    tnr = tn / (tn + fp) if (tn + fp) else 0.0
    balanced_accuracy = 0.5 * (tpr + tnr)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tpr
    f1_pos = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    prec_neg = tn / (tn + fn) if (tn + fn) else 0.0
    rec_neg = tnr
    f1_neg = (2 * prec_neg * rec_neg / (prec_neg + rec_neg)) if (prec_neg + rec_neg) else 0.0
    macro_f1 = 0.5 * (f1_pos + f1_neg)

    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / denom if denom > 0 else 0.0
    pred_pos_rate = (tp + fp) / total if total else 0.0

    return ClassificationMetrics(
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        accuracy=accuracy,
        balanced_accuracy=balanced_accuracy,
        precision=precision,
        recall=recall,
        f1=f1_pos,
        macro_f1=macro_f1,
        mcc=mcc,
        pred_positive_rate=pred_pos_rate,
    )


def four_arm_decomposition(
    arm1: Sequence[float],
    arm2: Sequence[float],
    arm3: Sequence[float],
    arm4: Sequence[float],
    *,
    binary: bool = False,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> FourArmComparison:
    n = len(arm1)
    if not (len(arm2) == len(arm3) == len(arm4) == n) or n == 0:
        raise ValueError("All 4 arms must have identical non-zero length.")

    def _pair_summary(a: Sequence[float], b: Sequence[float], s_offset: int) -> ArmDeltaSummary:
        boot = paired_bootstrap_ci(a, b, n_resamples=n_resamples, seed=seed + s_offset)
        if binary:
            mc = mcnemar_exact_pvalue([bool(x) for x in a], [bool(x) for x in b])
            return ArmDeltaSummary(bootstrap=boot, p_value=mc.p_value, test_name="mcnemar_exact")
        pval = paired_permutation_pvalue(a, b, n_resamples=n_resamples, seed=seed + s_offset)
        return ArmDeltaSummary(bootstrap=boot, p_value=pval, test_name="paired_permutation")

    # Interaction / synergy: (Arm4 - Arm2) - (Arm3 - Arm1) == Arm4 - Arm2 - Arm3 + Arm1.
    a1 = np.asarray(arm1, dtype=np.float64)
    a2 = np.asarray(arm2, dtype=np.float64)
    a3 = np.asarray(arm3, dtype=np.float64)
    a4 = np.asarray(arm4, dtype=np.float64)
    synergy = paired_bootstrap_ci(
        (a2 + a3 - a1).tolist(),
        a4.tolist(),
        n_resamples=n_resamples,
        seed=seed + 99,
    )

    return FourArmComparison(
        n_samples=n,
        arm1_mean=float(a1.mean()),
        arm2_mean=float(a2.mean()),
        arm3_mean=float(a3.mean()),
        arm4_mean=float(a4.mean()),
        delta_harness=_pair_summary(arm1, arm2, 1),
        delta_weight=_pair_summary(arm1, arm3, 2),
        delta_total=_pair_summary(arm1, arm4, 3),
        synergy=synergy,
    )
