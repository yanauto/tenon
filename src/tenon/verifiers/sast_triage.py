from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Any

from tenon.core.schemas import (
    CodeSpan,
    SastTriagePred,
    SastTriageSample,
    SastVerdict,
    TrackName,
    VerifierResult,
)

# MITRE CWE coarse families for credit when fine-grained child/parent CWEs match.
_CWE_FAMILIES: dict[str, str] = {
    "CWE-79": "XSS",
    "CWE-80": "XSS",
    "CWE-83": "XSS",
    "CWE-89": "SQLI",
    "CWE-564": "SQLI",
    "CWE-78": "CMDI",
    "CWE-77": "CMDI",
    "CWE-88": "CMDI",
    "CWE-22": "PATH",
    "CWE-23": "PATH",
    "CWE-36": "PATH",
    "CWE-73": "PATH",
    "CWE-94": "CODEI",
    "CWE-95": "CODEI",
    "CWE-96": "CODEI",
    "CWE-502": "DESER",
    "CWE-611": "XXE",
    "CWE-776": "XXE",
    "CWE-918": "SSRF",
    "CWE-352": "CSRF",
    "CWE-601": "REDIRECT",
    "CWE-119": "MEM",
    "CWE-120": "MEM",
    "CWE-125": "MEM",
    "CWE-787": "MEM",
    "CWE-416": "MEM",
    "CWE-415": "MEM",
    "CWE-327": "CRYPTO",
    "CWE-328": "CRYPTO",
    "CWE-330": "CRYPTO",
    "CWE-798": "SECRETS",
    "CWE-259": "SECRETS",
}
_CWE_NUM_RE = re.compile(r"CWE-\d+", re.IGNORECASE)


def normalize_cwe(raw: str | None) -> str | None:
    if not raw:
        return None
    m = _CWE_NUM_RE.search(raw)
    return m.group(0).upper() if m else raw.strip().upper()


def cwe_matches(gold: str | None, pred: str | None) -> float:
    g = normalize_cwe(gold)
    p = normalize_cwe(pred)
    if not g:
        return 1.0
    if not p:
        return 0.0
    if g == p:
        return 1.0
    if _CWE_FAMILIES.get(g) and _CWE_FAMILIES.get(g) == _CWE_FAMILIES.get(p):
        return 0.8
    return 0.0


def _ground_span(span: CodeSpan, files: dict[str, str]) -> tuple[bool, str]:
    content = files.get(span.file)
    if content is None:
        # Allow matching by basename suffix when unambiguous.
        matches = [k for k in files if k.endswith("/" + span.file) or k == span.file]
        if len(matches) == 1:
            content = files[matches[0]]
        else:
            return False, f"ungrounded_file:{span.file}"
    lines = content.splitlines()
    if not lines:
        return False, f"empty_file:{span.file}"
    if span.start_line < 1 or span.end_line > len(lines):
        return (
            False,
            f"line_out_of_bounds:{span.file}:{span.start_line}-{span.end_line}/{len(lines)}",
        )
    window_start = max(0, span.start_line - 2)
    window_end = min(len(lines), span.end_line + 1)
    window_text = "\n".join(lines[window_start:window_end])
    if span.symbol and span.symbol.strip():
        sym = span.symbol.strip()
        if sym not in window_text:
            return False, f"symbol_not_found:{span.file}:{sym}"
    if span.snippet and span.snippet.strip():
        if span.snippet.strip() not in window_text:
            return False, f"snippet_not_found:{span.file}"
    return True, "ok"


class SastTriageVerifier:
    track: TrackName = TrackName.SAST_TRIAGE

    def verify(
        self,
        sample: SastTriageSample | dict[str, Any],
        prediction: SastTriagePred | dict[str, Any],
    ) -> VerifierResult:
        s = (
            sample
            if isinstance(sample, SastTriageSample)
            else SastTriageSample.model_validate(sample)
        )
        try:
            p = (
                prediction
                if isinstance(prediction, SastTriagePred)
                else SastTriagePred.model_validate(prediction)
            )
        except Exception as exc:
            return VerifierResult(
                passed=False,
                score=0.0,
                subscores={"format_valid": 0.0, "verdict_correct": 0.0, "evidence_grounded": 0.0},
                reason_codes=["invalid_prediction_schema"],
                details={"error": str(exc)},
            )

        reason_codes: list[str] = []
        verdict_ok = p.verdict == s.gold_verdict
        if not verdict_ok:
            reason_codes.append(
                f"verdict_mismatch:gold={s.gold_verdict.value}:pred={p.verdict.value}"
            )

        cwe_score = cwe_matches(s.cwe_id, p.cwe_id) if p.verdict == SastVerdict.TP else 1.0
        if p.verdict == SastVerdict.TP and cwe_score < 0.8 and s.cwe_id:
            reason_codes.append("cwe_mismatch")

        cited_spans = [
            sp for sp in (p.source_span, p.sink_span, p.sanitizer_span) if sp is not None
        ]
        if s.files:
            if not cited_spans:
                evidence_score = 0.0
                reason_codes.append("missing_evidence_span")
            else:
                grounded = 0
                for sp in cited_spans:
                    ok, msg = _ground_span(sp, s.files)
                    if ok:
                        grounded += 1
                    else:
                        reason_codes.append(msg)
                evidence_score = grounded / len(cited_spans)
        else:
            evidence_score = 1.0

        # Multiplicative gate: format + verdict dominate; evidence grounding refines reward.
        if not verdict_ok:
            score = 0.0
        else:
            score = round(0.70 + 0.20 * evidence_score + 0.10 * cwe_score, 4)

        passed = verdict_ok and (evidence_score >= 1.0 if (s.files and cited_spans) else verdict_ok)
        if s.files and not cited_spans:
            passed = False

        return VerifierResult(
            passed=passed,
            score=score,
            subscores={
                "format_valid": 1.0,
                "verdict_correct": 1.0 if verdict_ok else 0.0,
                "evidence_grounded": round(evidence_score, 4),
                "cwe_match": round(cwe_score, 4),
            },
            reason_codes=reason_codes,
            details={
                "gold_verdict": s.gold_verdict.value,
                "pred_verdict": p.verdict.value,
                "cited_spans": len(cited_spans),
            },
        )


def aggregate_sast_metrics(
    pairs: Sequence[tuple[SastVerdict, SastVerdict, float]],
) -> dict[str, float]:
    """Compute MCC, Balanced Accuracy, Macro-F1, TP Recall, FP Rejection, and Grounded Rate."""
    tp = fp = tn = fn = 0
    ev_scores: list[float] = []
    for gold, pred, ev in pairs:
        ev_scores.append(ev)
        if gold == SastVerdict.TP and pred == SastVerdict.TP:
            tp += 1
        elif gold == SastVerdict.FP and pred == SastVerdict.TP:
            fp += 1
        elif gold == SastVerdict.FP and pred == SastVerdict.FP:
            tn += 1
        else:
            fn += 1

    tpr = tp / (tp + fn) if (tp + fn) else 0.0
    tnr = tn / (tn + fp) if (tn + fp) else 0.0
    prec_tp = tp / (tp + fp) if (tp + fp) else 0.0
    f1_tp = (2 * prec_tp * tpr / (prec_tp + tpr)) if (prec_tp + tpr) else 0.0
    prec_fp = tn / (tn + fn) if (tn + fn) else 0.0
    f1_fp = (2 * prec_fp * tnr / (prec_fp + tnr)) if (prec_fp + tnr) else 0.0
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / denom if denom else 0.0

    return {
        "n": float(len(pairs)),
        "tp_recall": round(tpr, 4),
        "fp_rejection_rate": round(tnr, 4),
        "balanced_accuracy": round(0.5 * (tpr + tnr), 4),
        "macro_f1": round(0.5 * (f1_tp + f1_fp), 4),
        "mcc": round(mcc, 4),
        "grounded_evidence_rate": round(sum(ev_scores) / len(ev_scores), 4) if ev_scores else 0.0,
    }
