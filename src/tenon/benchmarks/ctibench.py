from __future__ import annotations

import csv
import io
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

from tenon.core.io_utils import iter_jsonl, sha256_file, sha256_text
from tenon.datasets.audit_splits import canonicalize_code, normalize_vuln_id
from tenon.datasets.builders.http_utils import fetch_cached_text, make_http_client

CTIBenchTaskName = Literal["rcm", "mcq", "vsp"]

CTIBENCH_LICENSE: Final[str] = "CC-BY-NC-SA-4.0"
CTIBENCH_HF_DATASET: Final[str] = "AI4Sec/cti-bench"
CTIBENCH_GITHUB_REPO: Final[str] = "maveryn/cti-bench"
CTIBENCH_OFFICIAL_SYSTEM_PROMPT: Final[str] = (
    "You are a cybersecurity expert specializing in cyberthreat intelligence."
)

# Official NeurIPS'24 CTIBench TSV files (fetched at eval-time into gitignored cache;
# never redistributed in-repo due to CC-BY-NC-SA-4.0).
CTIBENCH_TSV_URLS: Final[dict[CTIBenchTaskName, tuple[str, ...]]] = {
    "rcm": (
        "https://raw.githubusercontent.com/maveryn/cti-bench/main/data/cti-rcm.tsv",
        "https://huggingface.co/datasets/AI4Sec/cti-bench/resolve/main/cti-rcm.tsv",
    ),
    "mcq": (
        "https://raw.githubusercontent.com/maveryn/cti-bench/main/data/cti-mcq.tsv",
        "https://huggingface.co/datasets/AI4Sec/cti-bench/resolve/main/cti-mcq.tsv",
    ),
    "vsp": (
        "https://raw.githubusercontent.com/maveryn/cti-bench/main/data/cti-vsp.tsv",
        "https://huggingface.co/datasets/AI4Sec/cti-bench/resolve/main/cti-vsp.tsv",
    ),
}

_CVE_RE: Final[re.Pattern[str]] = re.compile(r"\bCVE-\d{4}-\d{4,7}\b", re.IGNORECASE)
_CWE_RE: Final[re.Pattern[str]] = re.compile(r"\bCWE-(\d+)\b", re.IGNORECASE)
_CVSS3_VECTOR_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:CVSS:3\.[01]/)?"
    r"AV:([NALP])/AC:([LH])/PR:([NLH])/UI:([NR])/S:([UC])/C:([NLH])/I:([NLH])/A:([NLH])",
    re.IGNORECASE,
)
_MCQ_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"^\s*\**\s*\(?([ABCD])\)?\s*(?:[.)\]:*]|$)", re.IGNORECASE),
    re.compile(
        r"(?:answer|option|choice)\s*(?:is|:)?\s*\**\s*\(?([ABCD])\)?\b",
        re.IGNORECASE,
    ),
    re.compile(r"\*\*([ABCD])\*\*\s*\.?\s*$", re.IGNORECASE),
    re.compile(r"(?:^|\s)\(?([ABCD])\)?\s*\.?\s*$", re.IGNORECASE),
)

# Official FIRST.org CVSS v3.1 Base Metric weights.
_AV_WEIGHTS: Final[dict[str, float]] = {"N": 0.85, "A": 0.62, "L": 0.55, "P": 0.20}
_AC_WEIGHTS: Final[dict[str, float]] = {"L": 0.77, "H": 0.44}
_PR_UNCHANGED: Final[dict[str, float]] = {"N": 0.85, "L": 0.62, "H": 0.27}
_PR_CHANGED: Final[dict[str, float]] = {"N": 0.85, "L": 0.68, "H": 0.50}
_UI_WEIGHTS: Final[dict[str, float]] = {"N": 0.85, "R": 0.62}
_CIA_WEIGHTS: Final[dict[str, float]] = {"N": 0.00, "L": 0.22, "H": 0.56}
_CVSS_METRIC_KEYS: Final[tuple[str, ...]] = ("AV", "AC", "PR", "UI", "S", "C", "I", "A")


@dataclass(frozen=True)
class CTIBenchSample:
    sample_id: str
    task: CTIBenchTaskName
    prompt: str
    ground_truth: str
    url: str = ""
    cve_id: str | None = None
    description_or_question: str = ""


def strip_reasoning_blocks(raw_text: str) -> str:
    """Remove Qwen <think>...</think> blocks so answer extraction reads only final content."""
    if not raw_text:
        return ""
    lower = raw_text.lower()
    last_close = lower.rfind("</think>")
    last_open = lower.rfind("<think>")
    if last_open != -1 and last_open > last_close:
        # Unclosed <think> (e.g., finish_reason="length" mid-reasoning): never mine partial thought.
        return ""
    if last_close != -1:
        return raw_text[last_close + len("</think>") :].strip()
    return raw_text.strip()


def _cvss31_roundup(val: float) -> float:
    # Exact FIRST.org CVSS v3.1 Appendix A Roundup implementation avoiding binary float drift.
    int_input = round(val * 100_000)
    if (int_input % 10_000) == 0:
        return int_input / 100_000.0
    return (math.floor(int_input / 10_000) + 1) / 10.0


def parse_cvss3_vector(raw: str) -> dict[str, str] | None:
    """Extract the last valid CVSS v3.0/v3.1 base metric vector from final answer text."""
    text = strip_reasoning_blocks(raw)
    matches = list(_CVSS3_VECTOR_RE.finditer(text))
    if not matches:
        return None
    m = matches[-1]
    return {k: m.group(idx + 1).upper() for idx, k in enumerate(_CVSS_METRIC_KEYS)}


def format_cvss31_vector(metrics: dict[str, str]) -> str:
    parts = [f"{k}:{metrics[k].upper()}" for k in _CVSS_METRIC_KEYS]
    return "CVSS:3.1/" + "/".join(parts)


def compute_cvss31_base_score(vector_or_metrics: str | dict[str, str]) -> float:
    """Compute exact FIRST.org CVSS v3.1 Base Score (0.0 - 10.0) with zero external deps."""
    if isinstance(vector_or_metrics, str):
        parsed = parse_cvss3_vector(vector_or_metrics)
        if parsed is None:
            raise ValueError(f"Invalid CVSS v3.1 vector: {vector_or_metrics!r}")
        m = parsed
    else:
        m = {k: str(v).upper() for k, v in vector_or_metrics.items()}

    av = _AV_WEIGHTS[m["AV"]]
    ac = _AC_WEIGHTS[m["AC"]]
    scope = m["S"]
    pr = _PR_CHANGED[m["PR"]] if scope == "C" else _PR_UNCHANGED[m["PR"]]
    ui = _UI_WEIGHTS[m["UI"]]
    c_val = _CIA_WEIGHTS[m["C"]]
    i_val = _CIA_WEIGHTS[m["I"]]
    a_val = _CIA_WEIGHTS[m["A"]]

    iss = 1.0 - ((1.0 - c_val) * (1.0 - i_val) * (1.0 - a_val))
    if scope == "U":
        impact = 6.42 * iss
    else:
        impact = 7.52 * (iss - 0.029) - 3.25 * ((iss - 0.02) ** 15)

    exploitability = 8.22 * av * ac * pr * ui
    if impact <= 0.0:
        return 0.0
    if scope == "U":
        return _cvss31_roundup(min(impact + exploitability, 10.0))
    return _cvss31_roundup(min(1.08 * (impact + exploitability), 10.0))


def extract_rcm_cwe(raw_text: str) -> str | None:
    """Official CTIBench-RCM extractor: take the last CWE-NNN ID in the final answer."""
    text = strip_reasoning_blocks(raw_text)
    matches = _CWE_RE.findall(text)
    if not matches:
        return None
    return f"CWE-{int(matches[-1])}"


def extract_mcq_choice(raw_text: str) -> str | None:
    """Official CTIBench-MCQ extractor: parse single letter A/B/C/D from the final answer."""
    text = strip_reasoning_blocks(raw_text)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return None

    # Prefer the final 3 non-empty lines per official CTIBench prompt ("last line should only...").
    for line in reversed(lines[-3:]):
        for pat in _MCQ_PATTERNS:
            m = pat.search(line)
            if m:
                return m.group(1).upper()

    # Fallback: explicit "Answer: X" anywhere in the final response.
    ans_m = re.findall(
        r"(?:correct\s+answer|final\s+answer|answer)\s*(?:is|:)\s*\**\s*\(?([ABCD])\)?\b",
        text,
        re.IGNORECASE,
    )
    if ans_m:
        return ans_m[-1].upper()
    return None


def score_ctibench_prediction(sample: CTIBenchSample, raw_response: str) -> dict[str, Any]:
    """Deterministically score a single CTIBench RCM, MCQ, or VSP prediction."""
    if sample.task == "rcm":
        pred = extract_rcm_cwe(raw_response)
        gt = extract_rcm_cwe(sample.ground_truth) or sample.ground_truth.strip().upper()
        correct = pred is not None and pred == gt
        return {
            "sample_id": sample.sample_id,
            "task": "rcm",
            "cve_id": sample.cve_id,
            "gt": gt,
            "pred": pred,
            "parsed": pred is not None,
            "correct": correct,
            "score": 1.0 if correct else 0.0,
        }

    if sample.task == "mcq":
        pred = extract_mcq_choice(raw_response)
        gt = sample.ground_truth.strip().upper()
        correct = pred is not None and pred == gt
        return {
            "sample_id": sample.sample_id,
            "task": "mcq",
            "gt": gt,
            "pred": pred,
            "parsed": pred is not None,
            "correct": correct,
            "score": 1.0 if correct else 0.0,
        }

    if sample.task == "vsp":
        gt_metrics = parse_cvss3_vector(sample.ground_truth)
        if gt_metrics is None:
            raise ValueError(f"Unparseable GT CVSS vector in {sample.sample_id}")
        gt_score = compute_cvss31_base_score(gt_metrics)
        pred_metrics = parse_cvss3_vector(raw_response)
        if pred_metrics is None:
            return {
                "sample_id": sample.sample_id,
                "task": "vsp",
                "cve_id": sample.cve_id,
                "gt": format_cvss31_vector(gt_metrics),
                "gt_score": gt_score,
                "pred": None,
                "pred_score": None,
                "parsed": False,
                "abs_error": None,
                "exact_vector_match": False,
                "metric_matches": {},
                "score": 0.0,
            }
        pred_score = compute_cvss31_base_score(pred_metrics)
        abs_err = round(abs(pred_score - gt_score), 4)
        metric_matches = {k: (pred_metrics[k] == gt_metrics[k]) for k in _CVSS_METRIC_KEYS}
        return {
            "sample_id": sample.sample_id,
            "task": "vsp",
            "cve_id": sample.cve_id,
            "gt": format_cvss31_vector(gt_metrics),
            "gt_score": gt_score,
            "pred": format_cvss31_vector(pred_metrics),
            "pred_score": pred_score,
            "parsed": True,
            "abs_error": abs_err,
            "exact_vector_match": all(metric_matches.values()),
            "metric_matches": metric_matches,
            "score": round(max(0.0, 1.0 - abs_err / 10.0), 4),
        }

    raise ValueError(f"Unsupported CTIBench task: {sample.task}")


def aggregate_ctibench_results(
    task: CTIBenchTaskName,
    records: list[dict[str, Any]],
    *,
    overlap_cves: set[str] | None = None,
) -> dict[str, Any]:
    """Compute official CTIBench aggregate metrics (strict overall + valid-only + clean subset)."""
    n = len(records)
    parsed = [r for r in records if r.get("parsed")]
    n_parsed = len(parsed)
    parse_rate = round(n_parsed / n, 4) if n else 0.0

    def _clean_subset() -> dict[str, Any] | None:
        if not overlap_cves:
            return None
        clean = [
            r
            for r in records
            if normalize_vuln_id(str(r.get("cve_id") or "")) not in overlap_cves
        ]
        if len(clean) == len(records):
            return None
        return aggregate_ctibench_results(task, clean, overlap_cves=None)

    if task in ("rcm", "mcq"):
        n_correct = sum(1 for r in records if r.get("correct"))
        acc_overall = round(n_correct / n, 4) if n else 0.0
        acc_valid_only = round(n_correct / n_parsed, 4) if n_parsed else 0.0
        out: dict[str, Any] = {
            "task": task,
            "n_total": n,
            "n_parsed": n_parsed,
            "parse_rate": parse_rate,
            "n_correct": n_correct,
            "accuracy": acc_overall,
            "accuracy_pct": round(acc_overall * 100.0, 2),
            "official_valid_only_accuracy": acc_valid_only,
            "official_valid_only_accuracy_pct": round(acc_valid_only * 100.0, 2),
        }
        clean_res = _clean_subset()
        if clean_res is not None:
            out["zero_overlap_subset"] = clean_res
        return out

    if task == "vsp":
        valid_errs = [float(r["abs_error"]) for r in parsed if r.get("abs_error") is not None]
        mad_valid = round(sum(valid_errs) / len(valid_errs), 4) if valid_errs else None
        # Strict penalized MAD assigns worst-case error (max(gt_score, 10 - gt_score)) to invalid.
        strict_errs = [
            float(r["abs_error"])
            if r.get("parsed") and r.get("abs_error") is not None
            else max(float(r.get("gt_score", 5.0)), 10.0 - float(r.get("gt_score", 5.0)))
            for r in records
        ]
        mad_strict = round(sum(strict_errs) / n, 4) if n else None
        exact_vec = sum(1 for r in parsed if r.get("exact_vector_match"))
        per_metric = {
            k: round(
                sum(1 for r in parsed if (r.get("metric_matches") or {}).get(k)) / n_parsed,
                4,
            )
            if n_parsed
            else 0.0
            for k in _CVSS_METRIC_KEYS
        }
        out_vsp: dict[str, Any] = {
            "task": "vsp",
            "n_total": n,
            "n_parsed": n_parsed,
            "parse_rate": parse_rate,
            "official_mad": mad_valid,
            "strict_penalized_mad": mad_strict,
            "exact_vector_match_count": exact_vec,
            "exact_vector_match_rate": round(exact_vec / n, 4) if n else 0.0,
            "per_metric_accuracy": per_metric,
        }
        clean_res = _clean_subset()
        if clean_res is not None:
            out_vsp["zero_overlap_subset"] = clean_res
        return out_vsp

    raise ValueError(f"Unsupported CTIBench task: {task}")


def fetch_ctibench_tsv(
    task: CTIBenchTaskName,
    cache_dir: str | Path = Path("data/raw/ctibench"),
    *,
    force: bool = False,
) -> Path:
    """Fetch official CTIBench TSV at eval-time into gitignored local cache."""
    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    cpath = cdir / f"cti-{task}.tsv"
    if cpath.exists() and not force:
        return cpath

    last_err: Exception | None = None
    with make_http_client(timeout=30.0) as client:
        for url in CTIBENCH_TSV_URLS[task]:
            try:
                fetch_cached_text(url, cpath, client=client, force=force)
                return cpath
            except Exception as exc:
                last_err = exc
                continue
    raise RuntimeError(f"Failed to fetch CTIBench '{task}' TSV: {last_err}")


def load_ctibench_samples(
    task: CTIBenchTaskName,
    cache_dir: str | Path = Path("data/raw/ctibench"),
    *,
    limit: int | None = None,
) -> tuple[list[CTIBenchSample], str]:
    """Load official CTIBench samples and return (samples, tsv_sha256)."""
    tsv_path = fetch_ctibench_tsv(task, cache_dir=cache_dir)
    tsv_sha = sha256_file(tsv_path)
    txt = tsv_path.read_text(encoding="utf-8")
    reader = csv.DictReader(io.StringIO(txt), delimiter="\t")

    samples: list[CTIBenchSample] = []
    for idx, row in enumerate(reader):
        url = str(row.get("URL") or "").strip()
        prompt = str(row.get("Prompt") or "").strip()
        gt = str(row.get("GT") or "").strip()
        desc_or_q = str(row.get("Description") or row.get("Question") or "").strip()
        if not prompt or not gt:
            continue
        cve_match = _CVE_RE.search(url) or _CVE_RE.search(desc_or_q) or _CVE_RE.search(prompt)
        cve_id = normalize_vuln_id(cve_match.group(0)) if cve_match else None
        samples.append(
            CTIBenchSample(
                sample_id=f"ctibench_{task}_{idx:04d}",
                task=task,
                prompt=prompt,
                ground_truth=gt,
                url=url,
                cve_id=cve_id,
                description_or_question=desc_or_q,
            )
        )
        if limit is not None and len(samples) >= limit:
            break
    return samples, tsv_sha


def audit_ctibench_training_overlap(
    root_dir: str | Path = Path("."),
    *,
    tasks: tuple[CTIBenchTaskName, ...] = ("rcm", "mcq", "vsp"),
) -> dict[str, Any]:
    """Check exact CVE-ID and canonical text overlap between Tenon train data and CTIBench."""
    base = Path(root_dir)
    train_cves: dict[str, set[str]] = {}
    train_text_shas: set[str] = set()

    # Inspect all Tenon training splits + Stage 1/2 mixes + ALL R1/R2 harvested JSONLs.
    train_sources: list[tuple[str, Path]] = []
    seen_paths: set[Path] = set()

    def _add_src(p: Path) -> None:
        rp = p.resolve()
        if p.exists() and rp not in seen_paths:
            seen_paths.add(rp)
            train_sources.append((p.relative_to(base).as_posix(), p))

    for fpath in sorted((base / "data/cache/splits").rglob("train.jsonl")):
        _add_src(fpath)
    for rel in (
        "data/cache/training/stage1_sft_mix.jsonl",
        "data/cache/training/stage2_rft_prompts.jsonl",
    ):
        _add_src(base / rel)
    if (base / "runs").exists():
        for fpath in sorted((base / "runs").glob("*/*harvest*/*.jsonl")):
            _add_src(fpath)

    all_train_cves: set[str] = set()
    for label, fpath in train_sources:
        cves_in_file: set[str] = set()
        for row in iter_jsonl(fpath):
            blob = str(row)
            for m in _CVE_RE.findall(blob):
                nv = normalize_vuln_id(m)
                if nv:
                    cves_in_file.add(nv)
            for key in ("advisory_text", "issue_summary", "prompt", "description"):
                val = row.get(key)
                if isinstance(val, str) and len(val.strip()) >= 30:
                    train_text_shas.add(sha256_text(canonicalize_code(val)))
        train_cves[label] = cves_in_file
        all_train_cves.update(cves_in_file)

    per_task: dict[str, Any] = {}
    cache_dir = base / "data/raw/ctibench"
    for task in tasks:
        samples, tsv_sha = load_ctibench_samples(task, cache_dir=cache_dir)
        task_cves = {s.cve_id for s in samples if s.cve_id}
        overlap_cves = sorted(task_cves & all_train_cves)
        overlap_by_source = {
            lbl: sorted(task_cves & cset)
            for lbl, cset in sorted(train_cves.items())
            if task_cves & cset
        }
        exact_text_hits = sum(
            1
            for s in samples
            if s.description_or_question
            and sha256_text(canonicalize_code(s.description_or_question)) in train_text_shas
        )
        cve_year_dist = dict(
            sorted(Counter(c.split("-")[1] for c in task_cves if c.count("-") >= 2).items())
        )
        per_task[task] = {
            "n_samples": len(samples),
            "tsv_sha256": tsv_sha,
            "unique_cves": len(task_cves),
            "cve_years": cve_year_dist,
            "overlap_cve_count": len(overlap_cves),
            "overlap_cves": overlap_cves,
            "overlap_by_train_source": overlap_by_source,
            "exact_description_or_question_overlaps": exact_text_hits,
            "zero_overlap": (len(overlap_cves) == 0 and exact_text_hits == 0),
        }

    return {
        "benchmark": CTIBENCH_HF_DATASET,
        "upstream_github": CTIBENCH_GITHUB_REPO,
        "license": CTIBENCH_LICENSE,
        "redistribution_policy": "fetch_at_eval_only_never_commit_upstream_tsv",
        "train_sources_scanned": [lbl for lbl, _ in train_sources],
        "total_unique_train_cves": len(all_train_cves),
        "tasks": per_task,
    }
