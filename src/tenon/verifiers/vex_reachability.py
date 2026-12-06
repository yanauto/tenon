from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Any

from tenon.core.schemas import (
    CallChainNode,
    TrackName,
    VerifierResult,
    VexCategory,
    VexReachabilityPred,
    VexReachabilitySample,
)


def _ground_call_node(node: CallChainNode, files: dict[str, str]) -> tuple[bool, str]:
    content = files.get(node.file)
    if content is None:
        matches = [k for k in files if k.endswith("/" + node.file) or k == node.file]
        if len(matches) == 1:
            content = files[matches[0]]
        else:
            return False, f"ungrounded_chain_file:{node.file}"
    lines = content.splitlines()
    if node.line < 1 or node.line > len(lines):
        return False, f"chain_line_oob:{node.file}:{node.line}/{len(lines)}"
    start = max(0, node.line - 3)
    end = min(len(lines), node.line + 2)
    window = "\n".join(lines[start:end])
    sym = node.symbol.strip()
    short_sym = sym.split(".")[-1].split("::")[-1]
    if sym not in window and short_sym not in window:
        return False, f"chain_symbol_missing:{node.file}:{node.line}:{sym}"
    return True, "ok"


class VexReachabilityVerifier:
    track: TrackName = TrackName.VEX_REACHABILITY

    def verify(
        self,
        sample: VexReachabilitySample | dict[str, Any],
        prediction: VexReachabilityPred | dict[str, Any],
    ) -> VerifierResult:
        s = (
            sample
            if isinstance(sample, VexReachabilitySample)
            else VexReachabilitySample.model_validate(sample)
        )
        try:
            p = (
                prediction
                if isinstance(prediction, VexReachabilityPred)
                else VexReachabilityPred.model_validate(prediction)
            )
        except Exception as exc:
            return VerifierResult(
                passed=False,
                score=0.0,
                subscores={"format_valid": 0.0, "binary_correct": 0.0, "category_exact": 0.0},
                reason_codes=["invalid_prediction_schema"],
                details={"error": str(exc)},
            )

        reason_codes: list[str] = []
        binary_ok = bool(p.exploitable) == bool(s.gold_exploitable)
        cat_ok = p.category == s.gold_category
        if not binary_ok:
            reason_codes.append(f"binary_mismatch:gold={s.gold_exploitable}:pred={p.exploitable}")
        if not cat_ok:
            reason_codes.append(
                f"category_mismatch:gold={s.gold_category.value}:pred={p.category.value}"
            )

        chain_score = 1.0
        if p.call_chain and s.files:
            grounded = 0
            for node in p.call_chain:
                ok, msg = _ground_call_node(node, s.files)
                if ok:
                    grounded += 1
                else:
                    reason_codes.append(msg)
            chain_score = grounded / len(p.call_chain)
        elif p.exploitable and s.files and not p.call_chain:
            # Exploitable predictions must justify reachability with at least one call-chain node.
            chain_score = 0.0
            reason_codes.append("missing_exploitable_call_chain")

        if p.exploitable and s.vulnerable_symbols and p.call_chain:
            all_src = "\n".join(s.files.values()) if s.files else ""
            # Only require a vulnerable_symbol to appear in call_chain when at least one listed
            # symbol actually exists as an identifier in the repo files (third-party internal
            # unexported symbols such as quic-go's sentPacketHandler.* live inside the dependency).
            present_syms = [
                vs
                for vs in s.vulnerable_symbols
                if re.search(rf"\b{re.escape(vs.split('.')[-1])}\b", all_src)
            ]
            if present_syms:
                chain_syms = " ".join(n.symbol.lower() for n in p.call_chain)
                matched_vuln = any(vs.split(".")[-1].lower() in chain_syms for vs in present_syms)
                if not matched_vuln:
                    chain_score *= 0.5
                    reason_codes.append("call_chain_missing_vulnerable_symbol")

        if not binary_ok:
            score = 0.0
        else:
            score = round(0.55 + (0.25 if cat_ok else 0.0) + 0.20 * chain_score, 4)

        passed = binary_ok and cat_ok and chain_score >= 0.99
        return VerifierResult(
            passed=passed,
            score=score,
            subscores={
                "format_valid": 1.0,
                "binary_correct": 1.0 if binary_ok else 0.0,
                "category_exact": 1.0 if cat_ok else 0.0,
                "call_chain_grounded": round(chain_score, 4),
            },
            reason_codes=reason_codes,
            details={
                "gold_category": s.gold_category.value,
                "pred_category": p.category.value,
                "gold_exploitable": bool(s.gold_exploitable),
                "pred_exploitable": bool(p.exploitable),
                "call_chain_len": len(p.call_chain),
            },
        )


def aggregate_vex_metrics(
    records: Sequence[tuple[VexCategory, VexCategory, float]],
) -> dict[str, float]:
    tp = fp = tn = fn = exact = 0
    chain_scores: list[float] = []
    for gold, pred, cscore in records:
        chain_scores.append(cscore)
        if gold == pred:
            exact += 1
        g_exp = gold == VexCategory.VULNERABLE
        p_exp = pred == VexCategory.VULNERABLE
        if g_exp and p_exp:
            tp += 1
        elif not g_exp and p_exp:
            fp += 1
        elif not g_exp and not p_exp:
            tn += 1
        else:
            fn += 1

    n = len(records)
    tpr = tp / (tp + fn) if (tp + fn) else 0.0
    tnr = tn / (tn + fp) if (tn + fp) else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = (2 * prec * tpr / (prec + tpr)) if (prec + tpr) else 0.0
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / denom if denom else 0.0
    return {
        "n": float(n),
        "binary_balanced_accuracy": round(0.5 * (tpr + tnr), 4),
        "binary_f1": round(f1, 4),
        "binary_mcc": round(mcc, 4),
        "category_12class_exact": round(exact / n, 4) if n else 0.0,
        "call_chain_grounded_rate": round(sum(chain_scores) / n, 4) if n else 0.0,
    }
