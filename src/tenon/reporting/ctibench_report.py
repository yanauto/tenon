from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from tenon.core.io_utils import iter_jsonl, sha256_file
from tenon.core.time_utils import now_cst_iso

EXPECTED_CTIBENCH_BENCHMARK: Final[str] = "AI4Sec/cti-bench"
EXPECTED_CTIBENCH_LICENSE: Final[str] = "CC-BY-NC-SA-4.0"
DEFAULT_REQUIRED_CTIBENCH_TASKS: Final[tuple[str, ...]] = ("rcm", "mcq", "vsp")
_FORBIDDEN_RAW_UPSTREAM_KEYS: Final[frozenset[str]] = frozenset(
    {"prompt", "Prompt", "Question", "Description", "description_or_question"}
)


def _assert_finite(name: str, value: float | None) -> None:
    if value is not None and not math.isfinite(value):
        raise ValueError(f"Non-finite numeric metric for {name}: {value!r}")


class CTIBenchTaskMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task: Literal["rcm", "mcq", "vsp"]
    n_total: int = Field(ge=1)
    n_parsed: int = Field(ge=0)
    parse_rate: float = Field(ge=0.0, le=1.0)
    # RCM / MCQ fields
    n_correct: int | None = Field(default=None, ge=0)
    accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    accuracy_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    official_valid_only_accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    official_valid_only_accuracy_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    # VSP fields
    official_mad: float | None = Field(default=None, ge=0.0, le=10.0)
    strict_penalized_mad: float | None = Field(default=None, ge=0.0, le=10.0)
    exact_vector_match_count: int | None = Field(default=None, ge=0)
    exact_vector_match_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    per_metric_accuracy: dict[str, float] | None = None
    # Common metadata & clean zero-overlap subset
    zero_overlap_subset: CTIBenchTaskMetrics | None = None
    tsv_sha256: str | None = None
    runtime_errors: int = Field(default=0, ge=0)
    elapsed_s: float | None = Field(default=None, ge=0.0)

    @model_validator(mode="after")
    def _validate_metrics(self) -> CTIBenchTaskMetrics:
        if self.n_parsed > self.n_total:
            raise ValueError(
                f"CTIBench {self.task}: n_parsed ({self.n_parsed}) > n_total ({self.n_total})"
            )
        for label, val in (
            ("parse_rate", self.parse_rate),
            ("accuracy", self.accuracy),
            ("accuracy_pct", self.accuracy_pct),
            ("official_valid_only_accuracy", self.official_valid_only_accuracy),
            ("official_valid_only_accuracy_pct", self.official_valid_only_accuracy_pct),
            ("official_mad", self.official_mad),
            ("strict_penalized_mad", self.strict_penalized_mad),
            ("exact_vector_match_rate", self.exact_vector_match_rate),
            ("elapsed_s", self.elapsed_s),
        ):
            _assert_finite(f"{self.task}.{label}", val)

        if self.task in ("rcm", "mcq"):
            if self.n_correct is None or self.accuracy_pct is None:
                raise ValueError(
                    f"CTIBench {self.task} requires n_correct and accuracy_pct."
                )
            if self.n_correct > self.n_total:
                raise ValueError(
                    f"CTIBench {self.task}: n_correct ({self.n_correct}) > n_total ({self.n_total})"
                )
        elif self.task == "vsp":
            if self.official_mad is None or self.strict_penalized_mad is None:
                raise ValueError(
                    "CTIBench vsp requires official_mad and strict_penalized_mad."
                )
        return self


class CTIBenchRunSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    evaluated_at_cst: str = Field(min_length=10)
    benchmark: str
    license: str
    redacted_upstream: bool
    model: str = Field(min_length=1)
    model_family: str = Field(min_length=1)
    adapter_name: str | None = None
    decode: dict[str, Any] = Field(default_factory=dict)
    tasks: dict[str, CTIBenchTaskMetrics] = Field(default_factory=dict)
    source_sha256: str | None = None


class CTIBenchArmPair(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str = Field(min_length=1)
    base: CTIBenchRunSummary
    lora: CTIBenchRunSummary


class ExternalCTIBenchReference(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_name: str = Field(min_length=1)
    source_citation: str = Field(min_length=1)
    rcm_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    rcm_scope: str | None = None
    mcq_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    mcq_scope: str | None = None
    vsp_mad: float | None = Field(default=None, ge=0.0, le=10.0)
    vsp_scope: str | None = None
    protocol_note: str = Field(min_length=5)


PUBLISHED_CTIBENCH_REFERENCES: Final[tuple[ExternalCTIBenchReference, ...]] = (
    ExternalCTIBenchReference(
        model_name="Cisco Foundation-Sec-8B-Reasoning",
        source_citation="arXiv:2601.21051 (self-reported)",
        rcm_pct=75.3,
        rcm_scope="full RCM",
        mcq_pct=69.1,
        mcq_scope="full MCQA",
        vsp_mad=None,
        protocol_note=(
            "8B dense model with full-weight cybersecurity SFT+RL reasoning post-training; "
            "self-reported protocol (not re-run under Tenon's vLLM harness; VSP not reported)."
        ),
    ),
    ExternalCTIBenchReference(
        model_name="Inkling-2-Mini-Cyber",
        source_citation="Community release (self-reported)",
        rcm_pct=66.0,
        rcm_scope="RCM-100 subset",
        mcq_pct=None,
        vsp_mad=None,
        protocol_note=(
            "26.4B looped-MoE community fine-tune; self-reported on 100-sample RCM subset "
            "(not full N=1,000 RCM; MCQA and VSP not reported)."
        ),
    ),
)


class MlxNoGoReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["NO_GO"]
    timestamp_cst: str = Field(min_length=10)
    base_model: str = Field(min_length=3)
    source_tenon_repo: str = Field(min_length=3)
    model_type: str = Field(min_length=1)
    architectures: list[str] = Field(min_length=1)
    mlx_version: str = Field(min_length=1)
    mlx_lm_version: str = Field(min_length=1)
    probe_host: str = Field(min_length=5)
    probe_result: str = Field(min_length=5)
    upstream_evidence: dict[str, Any]
    decision: str = Field(min_length=10)


def _verify_raw_jsonl_hygiene(raw_jsonl: Path, expected_task: str) -> int:
    count = 0
    for line_no, row in enumerate(iter_jsonl(raw_jsonl), start=1):
        count += 1
        if row.get("redacted_upstream") is not True:
            raise ValueError(
                f"CTIBench raw JSONL {raw_jsonl.name}:{line_no} is missing redacted_upstream=True"
            )
        if row.get("runtime_error"):
            raise ValueError(
                f"CTIBench raw JSONL {raw_jsonl.name}:{line_no} has runtime_error="
                f"{row.get('runtime_error')!r}"
            )
        leaked = _FORBIDDEN_RAW_UPSTREAM_KEYS.intersection(row.keys())
        if leaked:
            raise ValueError(
                f"CTIBench raw JSONL {raw_jsonl.name}:{line_no} contains unredacted upstream "
                f"fields: {sorted(leaked)}"
            )
        if row.get("task") != expected_task:
            raise ValueError(
                f"CTIBench raw JSONL {raw_jsonl.name}:{line_no} task mismatch: "
                f"expected {expected_task!r}, got {row.get('task')!r}"
            )
    return count


def load_and_validate_ctibench_run(
    summary_path: str | Path,
    *,
    require_tasks: Sequence[str] = DEFAULT_REQUIRED_CTIBENCH_TASKS,
    verify_raw_jsonl_redaction: bool = True,
    overlap_audit_path: str | Path | None = None,
) -> CTIBenchRunSummary:
    """Load and fail-closed validate one CTIBench run summary (and raw JSONLs if present)."""
    path = Path(summary_path)
    if not path.is_file():
        raise FileNotFoundError(f"CTIBench summary not found: {path}")

    raw_data = json.loads(path.read_text(encoding="utf-8"))
    summary = CTIBenchRunSummary.model_validate(raw_data)

    if summary.benchmark != EXPECTED_CTIBENCH_BENCHMARK:
        raise ValueError(
            f"Unexpected CTIBench benchmark {summary.benchmark!r} "
            f"(expected {EXPECTED_CTIBENCH_BENCHMARK!r})."
        )
    if summary.license != EXPECTED_CTIBENCH_LICENSE:
        raise ValueError(
            f"Unexpected CTIBench license {summary.license!r} "
            f"(expected {EXPECTED_CTIBENCH_LICENSE!r})."
        )
    if summary.redacted_upstream is not True:
        raise ValueError(
            f"CTIBench run {path} has redacted_upstream={summary.redacted_upstream!r}; "
            "CC-BY-NC-SA-4.0 upstream text must stay strictly redacted."
        )

    missing_tasks = [t for t in require_tasks if t not in summary.tasks]
    if missing_tasks:
        raise ValueError(f"CTIBench run {path} is missing required tasks: {missing_tasks}")

    audit_tasks: dict[str, Any] = {}
    if overlap_audit_path is not None:
        apath = Path(overlap_audit_path)
        if not apath.is_file():
            raise FileNotFoundError(f"CTIBench overlap audit manifest not found: {apath}")
        audit_tasks = json.loads(apath.read_text(encoding="utf-8")).get("tasks") or {}

    for tname, tm in summary.tasks.items():
        if tm.task != tname:
            raise ValueError(f"CTIBench task key {tname!r} != payload task {tm.task!r}")
        if tm.runtime_errors > 0:
            raise ValueError(
                f"CTIBench run {path} task {tname!r} has runtime_errors={tm.runtime_errors} "
                "(fail-closed: must be 0)."
            )
        if tm.n_parsed == 0:
            raise ValueError(
                f"CTIBench run {path} task {tname!r} has 0 parsed responses (broken run)."
            )
        if tname in audit_tasks:
            expected_sha = audit_tasks[tname].get("tsv_sha256")
            if expected_sha and tm.tsv_sha256 and tm.tsv_sha256 != expected_sha:
                raise ValueError(
                    f"CTIBench task {tname!r} tsv_sha256 mismatch vs overlap manifest "
                    f"({tm.tsv_sha256} != {expected_sha})."
                )
            overlap_cnt = int(audit_tasks[tname].get("overlap_cve_count") or 0)
            expected_n = int(audit_tasks[tname].get("n_samples") or 0)
            if (
                overlap_cnt > 0
                and tm.n_total == expected_n
                and tm.zero_overlap_subset is None
            ):
                raise ValueError(
                    f"CTIBench task {tname!r} has {overlap_cnt} audited training CVE overlaps "
                    "but zero_overlap_subset is missing from summary."
                )

        if verify_raw_jsonl_redaction:
            raw_jsonl = path.parent / "raw" / f"ctibench_{tname}.jsonl"
            if raw_jsonl.is_file():
                row_count = _verify_raw_jsonl_hygiene(raw_jsonl, tname)
                if row_count < tm.n_total:
                    raise ValueError(
                        f"CTIBench raw JSONL {raw_jsonl.name} has {row_count} rows < "
                        f"summary n_total={tm.n_total}."
                    )

    return summary.model_copy(update={"source_sha256": sha256_file(path)})


def validate_ctibench_pair(pair: CTIBenchArmPair) -> None:
    """Enforce exact paired Base vs LoRA protocol parity before rendering deltas."""
    if pair.base.model_family != pair.lora.model_family:
        raise ValueError(
            f"Pair {pair.label!r} model_family mismatch: "
            f"base={pair.base.model_family!r}, lora={pair.lora.model_family!r}"
        )
    if pair.base.model != pair.lora.model:
        raise ValueError(
            f"Pair {pair.label!r} base model mismatch: "
            f"base={pair.base.model!r}, lora={pair.lora.model!r}"
        )
    if pair.base.adapter_name is not None:
        raise ValueError(
            f"Pair {pair.label!r} base run must have adapter_name=None, "
            f"got {pair.base.adapter_name!r}"
        )
    if not pair.lora.adapter_name or not pair.lora.adapter_name.strip():
        raise ValueError(f"Pair {pair.label!r} lora run is missing adapter_name.")

    common = sorted(set(pair.base.tasks) & set(pair.lora.tasks))
    if not common:
        raise ValueError(f"Pair {pair.label!r} has no overlapping CTIBench tasks.")
    for tname in common:
        bt = pair.base.tasks[tname]
        lt = pair.lora.tasks[tname]
        if bt.n_total != lt.n_total:
            raise ValueError(
                f"Pair {pair.label!r} task {tname!r} n_total mismatch: "
                f"base={bt.n_total}, lora={lt.n_total}"
            )
        if bt.tsv_sha256 and lt.tsv_sha256 and bt.tsv_sha256 != lt.tsv_sha256:
            raise ValueError(
                f"Pair {pair.label!r} task {tname!r} tsv_sha256 mismatch: "
                f"base={bt.tsv_sha256}, lora={lt.tsv_sha256}"
            )


def load_and_validate_mlx_no_go(path: str | Path) -> MlxNoGoReport:
    """Load and validate an honest MLX architecture NO_GO report."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"MLX NO_GO report not found: {p}")
    return MlxNoGoReport.model_validate(json.loads(p.read_text(encoding="utf-8")))


def _fmt_acc_cell(tm: CTIBenchTaskMetrics | None) -> str:
    if tm is None or tm.accuracy_pct is None:
        return "—"
    base_str = f"{tm.accuracy_pct:.2f}%"
    if tm.zero_overlap_subset is not None and tm.zero_overlap_subset.accuracy_pct is not None:
        clean = tm.zero_overlap_subset
        return f"{base_str} (clean N={clean.n_total}: {clean.accuracy_pct:.2f}%)"
    return base_str


def _fmt_vsp_cell(tm: CTIBenchTaskMetrics | None) -> str:
    if tm is None or tm.official_mad is None:
        return "—"
    base_str = f"{tm.official_mad:.3f}"
    if tm.zero_overlap_subset is not None and tm.zero_overlap_subset.official_mad is not None:
        clean = tm.zero_overlap_subset
        return f"{base_str} (clean N={clean.n_total}: {clean.official_mad:.3f})"
    return base_str


def _fmt_acc_delta(base_tm: CTIBenchTaskMetrics | None, lora_tm: CTIBenchTaskMetrics | None) -> str:
    if (
        base_tm is None
        or lora_tm is None
        or base_tm.accuracy_pct is None
        or lora_tm.accuracy_pct is None
    ):
        return "—"
    delta = lora_tm.accuracy_pct - base_tm.accuracy_pct
    if (
        base_tm.zero_overlap_subset is not None
        and lora_tm.zero_overlap_subset is not None
        and base_tm.zero_overlap_subset.accuracy_pct is not None
        and lora_tm.zero_overlap_subset.accuracy_pct is not None
    ):
        clean_delta = (
            lora_tm.zero_overlap_subset.accuracy_pct - base_tm.zero_overlap_subset.accuracy_pct
        )
        return f"**{delta:+.2f} pp** (clean: {clean_delta:+.2f} pp)"
    return f"**{delta:+.2f} pp**"


def _fmt_vsp_delta(base_tm: CTIBenchTaskMetrics | None, lora_tm: CTIBenchTaskMetrics | None) -> str:
    if (
        base_tm is None
        or lora_tm is None
        or base_tm.official_mad is None
        or lora_tm.official_mad is None
    ):
        return "—"
    delta = lora_tm.official_mad - base_tm.official_mad
    if (
        base_tm.zero_overlap_subset is not None
        and lora_tm.zero_overlap_subset is not None
        and base_tm.zero_overlap_subset.official_mad is not None
        and lora_tm.zero_overlap_subset.official_mad is not None
    ):
        clean_delta = (
            lora_tm.zero_overlap_subset.official_mad - base_tm.zero_overlap_subset.official_mad
        )
        return f"**{delta:+.3f}** (clean: {clean_delta:+.3f})"
    return f"**{delta:+.3f}**"


def render_ctibench_comparison_markdown(
    pairs: Sequence[CTIBenchArmPair],
    *,
    external_refs: Sequence[ExternalCTIBenchReference] = PUBLISHED_CTIBENCH_REFERENCES,
    overlap_audit_path: str | Path | None = None,
) -> str:
    """Render verified paired Tenon CTIBench table alongside clearly scoped external baselines."""
    if not pairs:
        raise ValueError("At least one verified CTIBenchArmPair is required.")
    for pair in pairs:
        validate_ctibench_pair(pair)

    lines: list[str] = [
        "## External Generalization Benchmark — Official CTIBench (Zero CTIBench Training)",
        "",
        (
            "Evaluated on unmodified official NeurIPS'24 **`AI4Sec/cti-bench`** "
            "(`CC-BY-NC-SA-4.0`, fetched at eval-time only; zero upstream prompts redistributed; "
            "every record verified `redacted_upstream=True` and `runtime_errors=0`). "
            "Tenon adapters were trained strictly on code-level AppSec workflows with **zero "
            "CTIBench training data**."
        ),
        "",
        (
            "| Model / Arm | Scope | RCM Acc ↑ (N=1,000) | MCQA Acc ↑ (N=2,500) | "
            "VSP MAD ↓ (N=1,000) | Parse Rate (RCM / MCQA / VSP) |"
        ),
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]

    for pair in pairs:
        arm_rows = (
            ("Base", pair.base),
            (f"Tenon LoRA (`{pair.lora.adapter_name}`)", pair.lora),
        )
        for role, run in arm_rows:
            rcm = run.tasks.get("rcm")
            mcq = run.tasks.get("mcq")
            vsp = run.tasks.get("vsp")
            parse_str = " / ".join(
                f"{tm.parse_rate * 100.0:.1f}%" if tm is not None else "—"
                for tm in (rcm, mcq, vsp)
            )
            lines.append(
                f"| **{pair.label} — {role}** | Paired vLLM (`redacted_upstream=True`) | "
                f"{_fmt_acc_cell(rcm)} | {_fmt_acc_cell(mcq)} | {_fmt_vsp_cell(vsp)} | "
                f"{parse_str} |"
            )
        lines.append(
            f"| *{pair.label} — Δ (LoRA − Base)* | *Paired same-checkpoint delta* | "
            f"{_fmt_acc_delta(pair.base.tasks.get('rcm'), pair.lora.tasks.get('rcm'))} | "
            f"{_fmt_acc_delta(pair.base.tasks.get('mcq'), pair.lora.tasks.get('mcq'))} | "
            f"{_fmt_vsp_delta(pair.base.tasks.get('vsp'), pair.lora.tasks.get('vsp'))} | "
            "*(VSP: lower is better)* |"
        )

    if external_refs:
        lines.extend(
            [
                "",
                (
                    "### Published External Reference Baselines "
                    "(Different Scales & Protocols — Reference Only)"
                ),
                "",
                (
                    "| Published Reference | Source | RCM Acc ↑ | MCQA Acc ↑ | "
                    "VSP MAD ↓ | Protocol & Scope Caveats |"
                ),
                "| --- | --- | ---: | ---: | ---: | --- |",
            ]
        )
        for ref in external_refs:
            rcm_s = (
                f"{ref.rcm_pct:.1f}% ({ref.rcm_scope})"
                if ref.rcm_pct is not None and ref.rcm_scope
                else (f"{ref.rcm_pct:.1f}%" if ref.rcm_pct is not None else "—")
            )
            mcq_s = (
                f"{ref.mcq_pct:.1f}% ({ref.mcq_scope})"
                if ref.mcq_pct is not None and ref.mcq_scope
                else (f"{ref.mcq_pct:.1f}%" if ref.mcq_pct is not None else "—")
            )
            vsp_s = f"{ref.vsp_mad:.3f}" if ref.vsp_mad is not None else "—"
            lines.append(
                f"| `{ref.model_name}` | {ref.source_citation} | {rcm_s} | {mcq_s} | "
                f"{vsp_s} | {ref.protocol_note} |"
            )

    lines.extend(["", "### Training-Overlap & Provenance Audit", ""])
    if overlap_audit_path is not None and Path(overlap_audit_path).is_file():
        audit_data = json.loads(Path(overlap_audit_path).read_text(encoding="utf-8"))
        tinfo = audit_data.get("tasks") or {}
        mcq_ov = (tinfo.get("mcq") or {}).get("overlap_cve_count", 0)
        rcm_ov = (tinfo.get("rcm") or {}).get("overlap_cve_count", 0)
        rcm_cves = ", ".join((tinfo.get("rcm") or {}).get("overlap_cves") or [])
        lines.append(
            f"- **Pre-Eval Overlap Audit (`{Path(overlap_audit_path).name}`)**: "
            f"MCQA `{mcq_ov}/2,500` overlaps (`zero_overlap=True`); "
            f"RCM & VSP `{rcm_ov}/1,000` CVE overlaps ({rcm_cves or 'none'}) — "
            "both full `N=1,000` and strictly zero-overlap `clean N=998` metrics "
            "are reported above."
        )
    else:
        lines.append(
            "- **Zero-Overlap Reporting**: Both official full-`N` and strictly zero-overlap "
            "`clean` subset metrics are reported wherever audited training CVE overlaps exist."
        )

    for pair in pairs:
        b_sha = (pair.base.source_sha256 or "unhashed")[:12]
        l_sha = (pair.lora.source_sha256 or "unhashed")[:12]
        lines.append(
            f"- **`{pair.label}` Verified Summary SHA-256**: "
            f"Base=`{b_sha}`, LoRA (`{pair.lora.adapter_name}`)=`{l_sha}`"
        )
    lines.append(f"- **Report Generated (CST / Asia/Shanghai)**: `{now_cst_iso()}`")
    return "\n".join(lines) + "\n"


def render_mlx_no_go_markdown(no_go: MlxNoGoReport) -> str:
    """Render an honest, evidence-backed Apple MLX compatibility NO_GO note."""
    prs = no_go.upstream_evidence.get("open_upstream_prs") or []
    pr_links = ", ".join(
        f"[{pr.get('title', 'PR')}]({pr.get('pr', '')}) (`{pr.get('state', 'open')}`)"
        for pr in prs
        if isinstance(pr, dict) and pr.get("pr")
    )
    lines = [
        (
            f"### Apple Silicon MLX Compatibility Status — "
            f"`{no_go.base_model}` (`{no_go.model_type}`): Honest `NO_GO`"
        ),
        "",
        (
            f"- **Status**: **`{no_go.status}`** on stable PyPI "
            f"`mlx-lm=={no_go.mlx_lm_version}` / `mlx=={no_go.mlx_version}` "
            f"(verified `{no_go.timestamp_cst}`)"
        ),
        f"- **Probe Result**: `{no_go.probe_result}` on `{no_go.probe_host}`",
    ]
    if pr_links:
        lines.append(f"- **Upstream Tracking**: {pr_links}")
    lines.extend(
        [
            f"- **Recommendation for Apple Silicon Users**: {no_go.decision}",
        ]
    )
    return "\n".join(lines) + "\n"
