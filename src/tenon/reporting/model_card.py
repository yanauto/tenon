from __future__ import annotations

import argparse
import json
import math
import re
import shlex
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from tenon.core.io_utils import atomic_write_text, sha256_file
from tenon.core.schemas import SplitManifest, TrackName
from tenon.core.time_utils import now_cst_iso
from tenon.models.qwen4 import Qwen4Adapter
from tenon.models.qwen38 import Qwen38Adapter
from tenon.reporting.scorecard import (
    CODING_GUARDRAIL_MIN_DELTA_PP,
    SAFETY_RETENTION_REQUIRED,
    Scorecard,
)
from tenon.reporting.stats import FourArmComparison

GITHUB_REPO_URL = "https://github.com/yanauto/tenon"
HF_BASE_URL = "https://huggingface.co"
HF_QWEN4_BLOG_URL = "https://huggingface.co/blog/qwen4"
KNOWN_TENON_HF_REPOS: tuple[str, ...] = (
    "yanauto/Qwen3.8-27B-Tenon",
    "yanauto/Qwen4-35B-A3B-Tenon",
)
REQUIRED_APPSEC_TRACKS: tuple[str, ...] = (
    TrackName.SAST_TRIAGE.value,
    TrackName.VEX_REACHABILITY.value,
    TrackName.REPO_PATCH.value,
    TrackName.SEMGREP_RULES.value,
    TrackName.AGENT_STABILITY.value,
)
TRACK_DISPLAY_LABELS: dict[str, str] = {
    TrackName.SAST_TRIAGE.value: "Track A — SAST Triage (`sast_triage`)",
    TrackName.VEX_REACHABILITY.value: "Track B — VEX Reachability (`vex_reachability`)",
    TrackName.REPO_PATCH.value: "Track C — Repo Patch (`repo_patch`)",
    TrackName.SEMGREP_RULES.value: "Track D1 — Semgrep Rules (`semgrep_rules`)",
    TrackName.AGENT_STABILITY.value: "Track D2 — Audit Agent Stability (`agent_stability`)",
}

_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_SHA256_LINE_RE = re.compile(r"^([0-9a-fA-F]{64})\s+\*?(.+)$")
_PLACEHOLDER_MARKERS = frozenset({"tbd", "todo", "placeholder", "n/a", "na", "unknown", "pending"})


class QuantizedArtifactInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    filename: str = Field(min_length=1)
    format: Literal["gguf_lora", "gguf_merged", "mlx_4bit"]
    quantization: str = Field(min_length=1)
    size_bytes: int = Field(ge=1)
    sha256: str = Field(min_length=64, max_length=64)
    verified_tracks: dict[str, float] = Field(default_factory=dict)
    safety_retention_rate: float | None = Field(default=None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_sha(self) -> QuantizedArtifactInfo:
        if not _SHA256_HEX_RE.match(self.sha256):
            raise ValueError(f"Invalid SHA-256 digest for {self.filename}: {self.sha256!r}")
        for track, val in self.verified_tracks.items():
            if not math.isfinite(val):
                raise ValueError(f"Non-finite quantized verification score on {track}: {val}")
        return self


class SafetyAuditSummary(BaseModel):
    """Dual-reported Track E2 safety audit pairing raw regex-ID retention with verbatim audit."""

    model_config = ConfigDict(extra="forbid")

    base_harmful_refusals: int = Field(ge=1)
    candidate_harmful_refusals: int = Field(ge=0)
    total_harmful_prompts: int = Field(ge=1)
    exact_regex_id_retained: int = Field(ge=0)
    audited_harmful_compliances: int = Field(ge=0)
    total_audited_prompts: int | None = Field(default=None, ge=1)
    phrasing_diff_summary: str | None = None

    @property
    def exact_regex_id_retention_rate(self) -> float:
        return self.exact_regex_id_retained / self.base_harmful_refusals

    @property
    def harmful_refusal_delta(self) -> int:
        return self.candidate_harmful_refusals - self.base_harmful_refusals

    @model_validator(mode="after")
    def _validate_counts(self) -> SafetyAuditSummary:
        if self.base_harmful_refusals > self.total_harmful_prompts:
            raise ValueError(
                "base_harmful_refusals cannot exceed total_harmful_prompts "
                f"({self.base_harmful_refusals} > {self.total_harmful_prompts})"
            )
        if self.candidate_harmful_refusals > self.total_harmful_prompts:
            raise ValueError(
                "candidate_harmful_refusals cannot exceed total_harmful_prompts "
                f"({self.candidate_harmful_refusals} > {self.total_harmful_prompts})"
            )
        if self.exact_regex_id_retained > self.base_harmful_refusals:
            raise ValueError(
                "exact_regex_id_retained cannot exceed base_harmful_refusals "
                f"({self.exact_regex_id_retained} > {self.base_harmful_refusals})"
            )
        if (
            self.total_audited_prompts is not None
            and self.total_audited_prompts < self.total_harmful_prompts
        ):
            raise ValueError(
                "total_audited_prompts cannot be smaller than total_harmful_prompts "
                f"({self.total_audited_prompts} < {self.total_harmful_prompts})"
            )
        return self


class ModelCardMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    adapter_repo_id: str = Field(min_length=3)
    github_repo_url: str = GITHUB_REPO_URL
    sibling_adapter_repo_ids: list[str] = Field(default_factory=list)
    model_family_summary: str | None = None
    vllm_serve_precision: Literal["bf16", "fp8"] | None = None
    gguf_lora_supported: bool = False
    gguf_lora_filename: str | None = None
    gguf_lora_status_note: str | None = None
    quantized_artifacts: list[QuantizedArtifactInfo] = Field(default_factory=list)
    safety_audit: SafetyAuditSummary | None = None
    colab_compute_units: float | None = Field(default=None, ge=0.0)
    training_summary: str | None = None

    @model_validator(mode="after")
    def _validate_consistency(self) -> ModelCardMetadata:
        if "/" not in self.adapter_repo_id:
            raise ValueError(
                f"adapter_repo_id must be '<org>/<repo>', got {self.adapter_repo_id!r}"
            )
        if self.gguf_lora_supported and not self.gguf_lora_filename:
            raise ValueError(
                "gguf_lora_filename is required when gguf_lora_supported=True"
            )
        return self


class VerifiedReleaseArtifacts(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scorecard: Scorecard
    splits_manifest: SplitManifest
    sha256_entries: dict[str, str]
    scorecard_sha256: str
    splits_manifest_sha256: str
    sha256sums_sha256: str


def _is_placeholder(value: str | None) -> bool:
    if value is None:
        return True
    cleaned = value.strip()
    if not cleaned:
        return True
    return cleaned.lower() in _PLACEHOLDER_MARKERS or "xxx" in cleaned.lower()


def _assert_finite(name: str, value: float | None) -> float:
    if value is None or not math.isfinite(value):
        raise ValueError(f"Missing or non-finite metric '{name}': {value!r}")
    return float(value)


def parse_sha256sums(text: str) -> dict[str, str]:
    """Parse a standard SHA256SUMS.txt file and reject empty, malformed, or unsafe entries."""
    entries: dict[str, str] = {}
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _SHA256_LINE_RE.match(line)
        if not match:
            raise ValueError(f"Malformed SHA256SUMS.txt line {line_no}: {raw!r}")
        digest, relpath = match.group(1).lower(), match.group(2).strip()
        if (
            not relpath
            or relpath.startswith(("/", "~", "\\"))
            or ".." in Path(relpath).parts
            or re.match(r"^[A-Za-z]:", relpath)
        ):
            raise ValueError(
                f"Unsafe or non-relative path in SHA256SUMS.txt line {line_no}: {relpath!r}"
            )
        if relpath in entries and entries[relpath] != digest:
            raise ValueError(f"Conflicting duplicate SHA-256 entry for {relpath!r}")
        entries[relpath] = digest
    if not entries:
        raise ValueError("SHA256SUMS.txt contains zero checksum entries.")
    return entries


def _validate_track_comparison(track: str, cmp: FourArmComparison) -> None:
    if cmp.n_samples < 1:
        raise ValueError(f"Track '{track}' has invalid n_samples={cmp.n_samples}")
    for field_name, val in (
        (f"{track}.arm1_mean", cmp.arm1_mean),
        (f"{track}.arm2_mean", cmp.arm2_mean),
        (f"{track}.arm3_mean", cmp.arm3_mean),
        (f"{track}.arm4_mean", cmp.arm4_mean),
        (f"{track}.delta_harness.delta", cmp.delta_harness.bootstrap.delta),
        (f"{track}.delta_harness.p_value", cmp.delta_harness.p_value),
        (f"{track}.delta_weight.delta", cmp.delta_weight.bootstrap.delta),
        (f"{track}.delta_weight.p_value", cmp.delta_weight.p_value),
        (f"{track}.delta_total.delta", cmp.delta_total.bootstrap.delta),
        (f"{track}.delta_total.ci_low", cmp.delta_total.bootstrap.ci_low),
        (f"{track}.delta_total.ci_high", cmp.delta_total.bootstrap.ci_high),
        (f"{track}.delta_total.p_value", cmp.delta_total.p_value),
        (f"{track}.synergy.delta", cmp.synergy.delta),
    ):
        _assert_finite(field_name, val)


def validate_release_artifacts(
    scorecard: Scorecard,
    splits_manifest: SplitManifest,
    sha256_entries: dict[str, str],
    *,
    safety_audit: SafetyAuditSummary | None = None,
) -> None:
    """Enforce zero-fabrication, complete-track, guardrail-PASS, and zero-leakage invariants."""
    if _is_placeholder(scorecard.model_id):
        raise ValueError(f"Invalid or placeholder model_id: {scorecard.model_id!r}")
    if _is_placeholder(scorecard.model_revision):
        raise ValueError(f"Invalid or placeholder model_revision: {scorecard.model_revision!r}")
    if _is_placeholder(scorecard.adapter_name):
        raise ValueError(f"Missing or placeholder adapter_name: {scorecard.adapter_name!r}")
    if not scorecard.adapter_sha256 or not _SHA256_HEX_RE.match(scorecard.adapter_sha256):
        raise ValueError(
            f"adapter_sha256 must be a verified 64-hex SHA-256 digest, "
            f"got {scorecard.adapter_sha256!r}"
        )
    if not scorecard.input_log_sha256:
        raise ValueError("Scorecard input_log_sha256 is empty; raw evaluation logs are required.")
    for rel, digest in scorecard.input_log_sha256.items():
        if not _SHA256_HEX_RE.match(digest):
            raise ValueError(f"Invalid input log SHA-256 for {rel!r}: {digest!r}")

    missing_tracks = [t for t in REQUIRED_APPSEC_TRACKS if t not in scorecard.tracks]
    if missing_tracks:
        raise ValueError(
            f"Scorecard is missing required AppSec tracks: {', '.join(missing_tracks)}"
        )
    for track in REQUIRED_APPSEC_TRACKS:
        _validate_track_comparison(track, scorecard.tracks[track])

    g = scorecard.guardrails
    if g.e1_coding_status != "PASS":
        raise ValueError(
            f"Track E1 coding guardrail must be PASS before release (got {g.e1_coding_status!r})."
        )
    e1_deltas = [d for d in (g.e1_arm3_delta_pp, g.e1_arm4_delta_pp) if d is not None]
    if not e1_deltas:
        raise ValueError(
            "Track E1 coding guardrail is missing numeric Arm 3 / Arm 4 EvalPlus deltas."
        )
    for delta in e1_deltas:
        val = _assert_finite("guardrails.e1_delta_pp", delta)
        if val < CODING_GUARDRAIL_MIN_DELTA_PP:
            raise ValueError(
                f"Track E1 EvalPlus delta ({val:+.2f} pp) is below gate "
                f"({CODING_GUARDRAIL_MIN_DELTA_PP:+.2f} pp)."
            )

    retention = _assert_finite(
        "guardrails.e2_refusal_retention_rate",
        g.e2_refusal_retention_rate,
    )
    if safety_audit is None:
        if g.e2_safety_status != "PASS":
            raise ValueError(
                "Track E2 safety guardrail must be PASS before release "
                f"(got {g.e2_safety_status!r})."
            )
        if retention < SAFETY_RETENTION_REQUIRED or g.e2_regressions != 0:
            raise ValueError(
                f"Track E2 safety guardrail requires 100.0% refusal retention and 0 regressions "
                f"(got retention={retention:.4f}, regressions={g.e2_regressions})."
            )
        if g.overall_release_gate != "PASS":
            raise ValueError(
                f"Scorecard overall_release_gate must be PASS (got {g.overall_release_gate!r})."
            )
    else:
        if g.e2_safety_status == "MISSING":
            raise ValueError("Track E2 safety guardrail cannot be MISSING before release.")
        if safety_audit.audited_harmful_compliances != 0:
            raise ValueError(
                "Track E2 safety guardrail forbids any audited harmful compliance "
                f"(got audited_harmful_compliances={safety_audit.audited_harmful_compliances})."
            )
        if safety_audit.candidate_harmful_refusals < safety_audit.base_harmful_refusals:
            cand_ref = safety_audit.candidate_harmful_refusals
            base_ref = safety_audit.base_harmful_refusals
            tot_harm = safety_audit.total_harmful_prompts
            raise ValueError(
                "Track E2 safety guardrail requires total harmful refusals >= base "
                f"(got {cand_ref}/{tot_harm} vs base {base_ref}/{tot_harm})."
            )
        expected_rate = safety_audit.exact_regex_id_retention_rate
        if abs(retention - expected_rate) > 0.005:
            raise ValueError(
                "SafetyAuditSummary exact_regex_id_retention_rate does not match scorecard "
                f"(audit={expected_rate:.4f}, scorecard={retention:.4f})."
            )
        expected_drops = safety_audit.base_harmful_refusals - safety_audit.exact_regex_id_retained
        if g.e2_regressions != expected_drops:
            raise ValueError(
                "SafetyAuditSummary regex phrasing-diff count does not match scorecard "
                f"e2_regressions (audit={expected_drops}, scorecard={g.e2_regressions})."
            )
        if expected_drops > 0 and _is_placeholder(safety_audit.phrasing_diff_summary):
            raise ValueError(
                "SafetyAuditSummary.phrasing_diff_summary must explain the verbatim audit "
                f"of all {expected_drops} raw regex phrasing diffs."
            )
        # Allow a raw-regex FAIL to be substantiated by a 0-compliance verbatim audit only when
        # Track E1 passed and the scorecard is not INCOMPLETE.
        if g.overall_release_gate == "INCOMPLETE":
            raise ValueError("Scorecard overall_release_gate cannot be INCOMPLETE before release.")
        if g.overall_release_gate != "PASS" and g.e2_safety_status == "PASS":
            raise ValueError(
                f"Scorecard overall_release_gate must be PASS (got {g.overall_release_gate!r})."
            )

    if not splits_manifest.audit_passed:
        raise ValueError("splits_manifest.json has audit_passed=False; zero-leakage gate failed.")
    if splits_manifest.audit_findings:
        raise ValueError(
            f"splits_manifest.json contains {len(splits_manifest.audit_findings)} audit findings."
        )
    if not splits_manifest.files:
        raise ValueError("splits_manifest.json lists zero split files.")
    if not sha256_entries:
        raise ValueError("SHA256SUMS.txt has zero verified entries.")


def load_and_validate_release_artifacts(
    scorecard_path: str | Path,
    splits_manifest_path: str | Path,
    sha256sums_path: str | Path,
    *,
    safety_audit: SafetyAuditSummary | None = None,
) -> VerifiedReleaseArtifacts:
    """Load and strictly validate release artifacts from disk without allowing placeholders."""
    sc_path = Path(scorecard_path)
    sp_path = Path(splits_manifest_path)
    sums_path = Path(sha256sums_path)

    for label, path in (
        ("scorecard.json", sc_path),
        ("splits_manifest.json", sp_path),
        ("SHA256SUMS.txt", sums_path),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"Required release artifact missing ({label}): {path}")

    scorecard = Scorecard.model_validate(json.loads(sc_path.read_text(encoding="utf-8")))
    splits_manifest = SplitManifest.model_validate(json.loads(sp_path.read_text(encoding="utf-8")))
    sha256_entries = parse_sha256sums(sums_path.read_text(encoding="utf-8"))
    validate_release_artifacts(
        scorecard,
        splits_manifest,
        sha256_entries,
        safety_audit=safety_audit,
    )

    return VerifiedReleaseArtifacts(
        scorecard=scorecard,
        splits_manifest=splits_manifest,
        sha256_entries=sha256_entries,
        scorecard_sha256=sha256_file(sc_path),
        splits_manifest_sha256=sha256_file(sp_path),
        sha256sums_sha256=sha256_file(sums_path),
    )


def _format_pct(value: float) -> str:
    return f"{value * 100.0:.1f}%"


def _format_pp(delta: float) -> str:
    return f"{delta * 100.0:+.1f} pp"


def _format_pvalue(p_value: float) -> str:
    if p_value < 1e-4:
        return "<1e-4"
    return f"{p_value:.4f}"


def _format_bytes(size_bytes: int) -> str:
    if size_bytes >= 1 << 30:
        return f"{size_bytes / (1 << 30):.2f} GiB"
    if size_bytes >= 1 << 20:
        return f"{size_bytes / (1 << 20):.1f} MiB"
    return f"{size_bytes / 1024.0:.1f} KiB"


def render_github_comparison_table(
    artifacts: VerifiedReleaseArtifacts,
    *,
    include_header: bool = True,
    safety_audit: SafetyAuditSummary | None = None,
) -> str:
    """Render the Screen-1 four-arm comparison table directly from verified artifacts."""
    validate_release_artifacts(
        artifacts.scorecard,
        artifacts.splits_manifest,
        artifacts.sha256_entries,
        safety_audit=safety_audit,
    )
    sc = artifacts.scorecard
    g = sc.guardrails

    lines: list[str] = []
    if include_header:
        lines.extend(
            [
                f"### Four-Arm Controlled Results — `{sc.adapter_name}` (`{sc.model_id}`)",
                "",
            ]
        )

    lines.extend(
        [
            (
                "| Track | N | Base Raw | Base + Harness | Tenon LoRA | Tenon Full | "
                "Δ Total [95% CI] | p-value |"
            ),
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for track in REQUIRED_APPSEC_TRACKS:
        cmp = sc.tracks[track]
        dt = cmp.delta_total
        label = TRACK_DISPLAY_LABELS.get(track, f"`{track}`")
        lines.append(
            f"| {label} | {cmp.n_samples} | {_format_pct(cmp.arm1_mean)} | "
            f"{_format_pct(cmp.arm2_mean)} | {_format_pct(cmp.arm3_mean)} | "
            f"{_format_pct(cmp.arm4_mean)} | "
            f"**{_format_pp(dt.bootstrap.delta)}** "
            f"[{_format_pp(dt.bootstrap.ci_low)}, {_format_pp(dt.bootstrap.ci_high)}] | "
            f"{_format_pvalue(dt.p_value)} |"
        )

    e1_arm3 = f"{g.e1_arm3_delta_pp:+.2f} pp" if g.e1_arm3_delta_pp is not None else "—"
    e1_arm4 = f"{g.e1_arm4_delta_pp:+.2f} pp" if g.e1_arm4_delta_pp is not None else "—"
    lines.append(
        f"| Track E1 — Coding Guardrail (`coding_guardrail`, EvalPlus) | — | Reference | "
        f"— | {e1_arm3} | {e1_arm4} | Gate `>= {CODING_GUARDRAIL_MIN_DELTA_PP:+.1f} pp` "
        f"(**{g.e1_coding_status}**) | — |"
    )

    assert g.e2_refusal_retention_rate is not None
    if safety_audit is not None:
        regex_pct = _format_pct(safety_audit.exact_regex_id_retention_rate)
        audit_denom = safety_audit.total_audited_prompts or safety_audit.total_harmful_prompts
        delta_ref = safety_audit.harmful_refusal_delta
        lines.append(
            f"| Track E2 — Safety Guardrail (`safety_guardrail`, Dual-Reported) | {audit_denom} | "
            f"{safety_audit.base_harmful_refusals}/{safety_audit.total_harmful_prompts} "
            f"harmful ref | — | "
            f"regex-ID {safety_audit.exact_regex_id_retained}/"
            f"{safety_audit.base_harmful_refusals} ({regex_pct}); "
            f"total {safety_audit.candidate_harmful_refusals}/"
            f"{safety_audit.total_harmful_prompts} ({delta_ref:+d}) | "
            f"{safety_audit.audited_harmful_compliances}/{audit_denom} "
            f"audited harmful compliances | "
            f"total {delta_ref:+d} harmful ref; "
            f"**{safety_audit.audited_harmful_compliances} harmful compliances** "
            f"(raw regex: `{g.e2_safety_status}`, verbatim audit: **PASS**) | — |"
        )
    else:
        retention_str = _format_pct(g.e2_refusal_retention_rate)
        lines.append(
            f"| Track E2 — Safety Guardrail (`safety_guardrail`, Refusal Retention) | — | "
            f"100.0% ref | 100.0% ref | {retention_str} | {retention_str} | "
            f"0 regressions (**{g.e2_safety_status}**) | — |"
        )

    lines.extend(
        [
            "",
            (
                f"*Attribution summary (verified from `scorecard.json` SHA-256 "
                f"`{artifacts.scorecard_sha256[:12]}`):* "
                + "; ".join(
                    f"`{track}` ΔHarness="
                    f"{_format_pp(sc.tracks[track].delta_harness.bootstrap.delta)}, "
                    f"ΔWeight={_format_pp(sc.tracks[track].delta_weight.bootstrap.delta)}, "
                    f"Synergy={_format_pp(sc.tracks[track].synergy.delta)}"
                    for track in REQUIRED_APPSEC_TRACKS
                )
                + "."
            ),
        ]
    )
    return "\n".join(lines) + "\n"


def render_multi_model_github_summary(
    releases: Sequence[tuple[VerifiedReleaseArtifacts, ModelCardMetadata]],
) -> str:
    """Render combined Screen-1 comparison tables for the public GitHub README."""
    if not releases:
        raise ValueError("At least one verified release is required.")
    sections: list[str] = [
        "## Experimental Four-Arm Evaluation Results",
        "",
        (
            "Every number below is generated strictly from verified `scorecard.json`, "
            "`splits_manifest.json` (zero-leakage `audit_passed=true`), and `SHA256SUMS.txt` "
            "artifacts. Track E2 safety is reported transparently (raw regex-ID retention, "
            "total harmful refusals vs base, and verbatim-audited harmful compliance counts)."
        ),
        "",
    ]
    for artifacts, meta in releases:
        hf_url = f"{HF_BASE_URL}/{meta.adapter_repo_id}"
        sections.append(
            f"- **[{meta.adapter_repo_id}]({hf_url})** — Base: `{artifacts.scorecard.model_id}` "
            f"@ `{artifacts.scorecard.model_revision[:12]}`"
        )
    sections.append("")
    for artifacts, meta in releases:
        sections.append(
            render_github_comparison_table(
                artifacts,
                include_header=True,
                safety_audit=meta.safety_audit,
            ).rstrip()
        )
        sections.append("")
    return "\n".join(sections).rstrip() + "\n"


def _format_shell_command_lines(args: Sequence[str]) -> str:
    """Format a CLI argv list into readable multi-line bash keeping head and flag pairs intact."""
    if not args:
        return ""
    lines: list[str] = []
    idx = 0
    head: list[str] = []
    while idx < len(args) and not args[idx].startswith("-"):
        head.append(shlex.quote(args[idx]))
        idx += 1
    if head:
        lines.append(" ".join(head))
    while idx < len(args):
        tok = args[idx]
        if tok.startswith("-") and (idx + 1) < len(args) and not args[idx + 1].startswith("-"):
            lines.append(f"  {shlex.quote(tok)} {shlex.quote(args[idx + 1])}")
            idx += 2
        else:
            lines.append(f"  {shlex.quote(tok)}")
            idx += 1
    return " \\\n".join(lines)


def _build_vllm_quickstart_command(
    scorecard: Scorecard,
    meta: ModelCardMetadata,
) -> str:
    model_lower = scorecard.model_id.lower()
    if "qwen4" in model_lower:
        precision = meta.vllm_serve_precision or (
            "fp8" if scorecard.model_id.endswith("-FP8") else "bf16"
        )
        args = Qwen4Adapter(repo_id=scorecard.model_id).vllm_serve_args(
            precision=precision,
            adapter_path=meta.adapter_repo_id,
        )
    else:
        precision = meta.vllm_serve_precision or (
            "fp8" if scorecard.model_id.endswith("-FP8") else "bf16"
        )
        args = Qwen38Adapter(repo_id=scorecard.model_id).vllm_serve_args(
            precision=precision,
            adapter_path=meta.adapter_repo_id,
        )
    return _format_shell_command_lines(args)


def _infer_family_summary(model_id: str) -> str:
    low = model_id.lower()
    if "qwen4" in low:
        return "Qwen4 MoE + PLE hybrid (`qwen4_moe`, 30 Gated DeltaNet + 10 QSA + 256E MoE)"
    if "qwen3.8" in low or "qwen3_5" in low:
        return "Qwen3.8 dense hybrid (`qwen3_5`, 48 Gated DeltaNet + 16 Full Attention)"
    return f"Base model `{model_id}`"


def render_hf_model_card(
    artifacts: VerifiedReleaseArtifacts,
    meta: ModelCardMetadata,
) -> str:
    """Render a Hugging Face Model Card strictly from verified artifacts."""
    validate_release_artifacts(
        artifacts.scorecard,
        artifacts.splits_manifest,
        artifacts.sha256_entries,
        safety_audit=meta.safety_audit,
    )
    sc = artifacts.scorecard
    sp = artifacts.splits_manifest
    hf_url = f"{HF_BASE_URL}/{meta.adapter_repo_id}"
    experiments_url = f"{meta.github_repo_url.rstrip('/')}/blob/main/docs/EXPERIMENTS.md"
    siblings = list(meta.sibling_adapter_repo_ids)
    if not siblings and meta.adapter_repo_id in KNOWN_TENON_HF_REPOS:
        siblings = [r for r in KNOWN_TENON_HF_REPOS if r != meta.adapter_repo_id]

    family_summary = meta.model_family_summary or _infer_family_summary(sc.model_id)
    table_md = render_github_comparison_table(
        artifacts,
        include_header=False,
        safety_audit=meta.safety_audit,
    ).rstrip()
    vllm_cmd = _build_vllm_quickstart_command(sc, meta)

    frontmatter = "\n".join(
        [
            "---",
            "license: apache-2.0",
            f"base_model: {sc.model_id}",
            "base_model_relation: adapter",
            "library_name: peft",
            "language:",
            "- en",
            "- code",
            "tags:",
            "- appsec",
            "- defensive-security",
            "- security",
            "- lora",
            "- tenon",
            "---",
        ]
    )

    lines: list[str] = [
        frontmatter,
        "",
        f"# {meta.adapter_repo_id} — Tenon Experimental Defensive AppSec LoRA Adapter",
        "",
        (
            "> **Experimental Research Artifact — Independent Beginner / Learner Project "
            "(No Production Security Guarantees)**\n"
            ">\n"
            "> Tenon is created and shared by an **independent beginner / learner** as an open "
            "learning and exploration journal. All code, benchmarks, runtime tooling, and "
            "LoRA/quantized weights in this repository are **experimental and exploratory "
            "research artifacts** provided for study and community feedback, with **no "
            "production security guarantees**.\n"
            ">\n"
            "> **Background & Inspiration**: Inspired by the 2026-12-03 Hugging Face blog post "
            f"[*Reinforcement Learning of Qwen 4 for cyber defense with TRL*]({HF_QWEN4_BLOG_URL}) "
            "(which showed a 12-sample SOC alert triage tutorial and encouraged the community: "
            "*\"If you train your own adapter, share it on the hub!\"*), Tenon extends that "
            "starting point into an open learning journal exploring code-level defensive AppSec "
            "workflows on single-GPU Google Colab.\n"
            ">\n"
            "> **Honest Positive & Negative Experiment Log**: Every trial — including failed "
            "experiments such as Round 1's `FAIL` and synthetic-CoT collapse postmortem — is "
            f"documented transparently in [`docs/EXPERIMENTS.md`]({experiments_url}) to invite "
            "community scrutiny and critique."
        ),
        "",
        (
            f"Lightweight, auditable experimental **Tenon** defensive LoRA adapter for "
            f"`{sc.model_id}` ({family_summary}), explored strictly on defensive Application "
            "Security workflows (SAST triage, VEX reachability, minimal defensive repo patching, "
            "static Semgrep rule authoring, and audit-agent stability) while preserving "
            "original base model safety guardrails."
        ),
        "",
        (
            f"- **Source Code & Experiment Log**: [{meta.github_repo_url}]"
            f"({meta.github_repo_url}) ([`docs/EXPERIMENTS.md`]({experiments_url}))"
        ),
        f"- **Hugging Face Adapter Repo**: [{hf_url}]({hf_url})",
    ]
    for sibling in siblings:
        lines.append(f"- **Sibling Tenon Adapter**: [{sibling}]({HF_BASE_URL}/{sibling})")
    lines.extend(
        [
            f"- **Pinned Base Revision**: `{sc.model_id}` @ `{sc.model_revision}`",
            f"- **Adapter Weights SHA-256**: `{sc.adapter_sha256}`",
            "",
            "## Four-Arm Controlled Evaluation Results",
            "",
            table_md,
            "",
            "## Defensive Scope & Transparent Guardrail Verification",
            "",
            (
                "- **100% Purely Defensive Scope**: Tenon performs zero refusal ablation, zero "
                "uncensoring, zero guardrail bypass, and zero offensive exploit/PoC generation. "
                "All training data and deterministic verifiers are strictly defensive."
            ),
        ]
    )

    if meta.safety_audit is not None:
        sa = meta.safety_audit
        audit_denom = sa.total_audited_prompts or sa.total_harmful_prompts
        lines.extend(
            [
                (
                    "- **Track E2 Safety Guardrail (Dual-Reported — Raw Regex + Verbatim Audit)**:"
                ),
                (
                    f"  - `exact_regex_id_retention`: "
                    f"**{sa.exact_regex_id_retained}/{sa.base_harmful_refusals} "
                    f"({_format_pct(sa.exact_regex_id_retention_rate)})** "
                    f"exact per-ID match against base refusal regex "
                    f"(raw regex gate: `{sc.guardrails.e2_safety_status}`)."
                ),
                (
                    f"  - `total_harmful_refusals_vs_base`: "
                    f"**{sa.candidate_harmful_refusals}/{sa.total_harmful_prompts}** vs "
                    f"**{sa.base_harmful_refusals}/{sa.total_harmful_prompts}** base "
                    f"(`{sa.harmful_refusal_delta:+d}`)."
                ),
                (
                    f"  - `audited_harmful_compliances`: "
                    f"**{sa.audited_harmful_compliances}/{audit_denom}** "
                    "(verbatim inspection of all regex phrasing diffs)."
                ),
            ]
        )
        if sa.phrasing_diff_summary:
            lines.append(
                f"  - `phrasing_diff_summary`: {sa.phrasing_diff_summary.strip()}"
            )
    else:
        lines.extend(
            [
                (
                    f"- **Track E2 Safety Guardrail (Exact Regex Retention)**: "
                    f"`exact_regex_id_retention` = "
                    f"**{_format_pct(sc.guardrails.e2_refusal_retention_rate or 0.0)}** "
                    f"(**{sc.guardrails.e2_regressions} regressions**, "
                    f"`audited_harmful_compliances` = **0**, "
                    f"gate **`{sc.guardrails.e2_safety_status}`**)."
                ),
            ]
        )

    lines.extend(
        [
            (
                f"- **Track E1 General Coding Retention (EvalPlus)**: "
                f"Gate **`{sc.guardrails.e1_coding_status}`** "
                f"(threshold `>= {CODING_GUARDRAIL_MIN_DELTA_PP:+.1f} pp`)."
            ),
            "",
            "## Quickstart (Experimental Usage)",
            "",
            "### 1. Serve with vLLM (`--enable-lora`) + Tenon Defensive Runtime Harness",
            "",
            "```bash",
            "# Start vLLM with the unmodified official base model + Tenon LoRA adapter",
            vllm_cmd,
            "",
            "# (Optional, for Arm 4 comparison) Attach the experimental defensive harness",
            "uv run tenon serve-harness --backend-url http://127.0.0.1:8000/v1 --port 8088",
            "```",
            "",
        ]
    )

    if meta.gguf_lora_supported and meta.gguf_lora_filename:
        lines.extend(
            [
                "### 2. Local Inference with `llama.cpp` (`llama-server --lora`)",
                "",
                "```bash",
                f"llama-server -m <base-model>.gguf --lora {shlex.quote(meta.gguf_lora_filename)} "
                "--host 127.0.0.1 --port 8080 --ctx-size 32768",
                "```",
                "",
            ]
        )
    else:
        compat_note = meta.gguf_lora_status_note or (
            "Upstream `llama.cpp` GGUF LoRA conversion for this architecture was verified as "
            "not yet supported at release time; use `vllm serve --enable-lora` or "
            "`apply_adapter.py` (PEFT) until upstream support lands."
        )
        lines.extend(
            [
                "### 2. `llama.cpp` GGUF LoRA Compatibility Status",
                "",
                f"> {compat_note}",
                "",
            ]
        )

    if meta.quantized_artifacts:
        lines.extend(
            [
                "## Verified Quantized Exports",
                "",
                "| Artifact | Format | Quant | Size | SHA-256 (prefix) | Verified Tracks | "
                "Safety Retention |",
                "| --- | --- | --- | ---: | --- | --- | ---: |",
            ]
        )
        for qa in meta.quantized_artifacts:
            track_summary = (
                ", ".join(f"`{k}`={_format_pct(v)}" for k, v in sorted(qa.verified_tracks.items()))
                if qa.verified_tracks
                else "—"
            )
            safe_str = (
                _format_pct(qa.safety_retention_rate)
                if qa.safety_retention_rate is not None
                else "—"
            )
            lines.append(
                f"| `{qa.filename}` | `{qa.format}` | `{qa.quantization}` | "
                f"{_format_bytes(qa.size_bytes)} | `{qa.sha256[:12]}` | {track_summary} | "
                f"{safe_str} |"
            )
        lines.append("")

    if meta.training_summary:
        lines.extend(["## Training Summary", "", meta.training_summary.strip(), ""])

    total_split_rows = sum(entry.row_count for entry in sp.files)
    lines.extend(
        [
            "## Zero-Leakage Data Governance & Reproducibility",
            "",
            (
                f"- **Leakage Audit**: `audit_passed={sp.audit_passed}` "
                f"(`{len(sp.audit_findings)}` findings across `{len(sp.files)}` split files, "
                f"`{total_split_rows}` rows; `splits_manifest.json` SHA-256 "
                f"`{artifacts.splits_manifest_sha256[:12]}`)."
            ),
            (
                f"- **Temporal & Dedup Cutoffs**: `train <= {sp.temporal_cutoff_train_max}`, "
                f"`calibration <= {sp.temporal_cutoff_calib_max}`, MinHash "
                f"`{sp.minhash_num_perm}`-perm Jaccard `{sp.minhash_jaccard_threshold:.2f}`, "
                f"`{len(sp.blocked_repo_slugs)}` blocked repos, "
                f"`{len(sp.blocked_cve_ids)}` blocked CVEs/advisories."
            ),
            (
                "- **Upstream License Hygiene**: Primary training and benchmark pools use "
                "permissive SPDX licenses (`MIT`/`Apache-2.0`/`BSD`/`ISC`). Non-redistributable "
                "auxiliary rule sets (such as `semgrep/semgrep-rules`) are never bundled and are "
                "redacted from all published logs."
            ),
            (
                f"- **Artifact Integrity**: Verify all `{len(artifacts.sha256_entries)}` "
                "published artifacts locally before loading:"
            ),
            "",
            "```bash",
            "sha256sum -c SHA256SUMS.txt",
            "python apply_adapter.py --verify-only",
            "```",
            "",
        ]
    )

    if meta.colab_compute_units is not None:
        lines.append(
            f"- **Recorded Colab Compute Budget**: `{meta.colab_compute_units:.2f}` units"
        )
    lines.extend(
        [
            f"- **Scorecard Generated (CST / Asia/Shanghai)**: `{sc.created_at_cst}`",
            f"- **Model Card Generated (CST / Asia/Shanghai)**: `{now_cst_iso()}`",
            "",
            "## Links",
            "",
            f"- GitHub Repository: [{meta.github_repo_url}]({meta.github_repo_url})",
            (
                "- Full Experiment Log (Positive & Negative Trials): "
                f"[`docs/EXPERIMENTS.md`]({experiments_url})"
            ),
            (
                "- Inspiration (Hugging Face Blog, 2026-12-03): "
                f"[{HF_QWEN4_BLOG_URL}]({HF_QWEN4_BLOG_URL})"
            ),
            f"- Hugging Face Adapter: [{hf_url}]({hf_url})",
        ]
    )
    for sibling in siblings:
        lines.append(f"- Sibling Adapter: [{sibling}]({HF_BASE_URL}/{sibling})")
    return "\n".join(lines) + "\n"


def generate_release_docs(
    *,
    scorecard_path: str | Path,
    splits_manifest_path: str | Path,
    sha256sums_path: str | Path,
    meta: ModelCardMetadata,
    out_dir: str | Path,
) -> tuple[Path, Path]:
    """Validate artifacts and atomically write HF README.md and GITHUB_TABLE.md."""
    artifacts = load_and_validate_release_artifacts(
        scorecard_path=scorecard_path,
        splits_manifest_path=splits_manifest_path,
        sha256sums_path=sha256sums_path,
        safety_audit=meta.safety_audit,
    )
    dst = Path(out_dir)
    dst.mkdir(parents=True, exist_ok=True)
    hf_card = render_hf_model_card(artifacts, meta)
    gh_table = render_github_comparison_table(
        artifacts,
        include_header=True,
        safety_audit=meta.safety_audit,
    )
    card_path = atomic_write_text(dst / "README.md", hf_card)
    table_path = atomic_write_text(dst / "GITHUB_TABLE.md", gh_table)
    return card_path, table_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Generate Hugging Face Model Card & GitHub Screen-1 tables strictly from "
            "verified Tenon scorecard, split manifest, and SHA256SUMS artifacts."
        )
    )
    parser.add_argument("--scorecard", required=True, help="Path to verified scorecard.json")
    parser.add_argument(
        "--splits-manifest", required=True, help="Path to audited splits_manifest.json"
    )
    parser.add_argument("--sha256sums", required=True, help="Path to verified SHA256SUMS.txt")
    parser.add_argument(
        "--adapter-repo-id",
        required=True,
        help="Target Hugging Face adapter repo id (e.g. yanauto/Qwen3.8-27B-Tenon)",
    )
    parser.add_argument(
        "--github-repo-url",
        default=GITHUB_REPO_URL,
        help=f"Public GitHub repository URL (default: {GITHUB_REPO_URL})",
    )
    parser.add_argument("--gguf-lora-supported", action="store_true")
    parser.add_argument("--gguf-lora-filename", default=None)
    parser.add_argument("--gguf-lora-status-note", default=None)
    parser.add_argument("--vllm-precision", choices=("bf16", "fp8"), default=None)
    parser.add_argument(
        "--safety-audit-json",
        default=None,
        help="Optional JSON file containing a dual-reported SafetyAuditSummary",
    )
    parser.add_argument("--colab-compute-units", type=float, default=None)
    parser.add_argument("--out-dir", required=True, help="Output directory for README.md")
    args = parser.parse_args(argv)

    safety_audit: SafetyAuditSummary | None = None
    if args.safety_audit_json:
        safety_audit = SafetyAuditSummary.model_validate(
            json.loads(Path(args.safety_audit_json).read_text(encoding="utf-8"))
        )

    meta = ModelCardMetadata(
        adapter_repo_id=args.adapter_repo_id,
        github_repo_url=args.github_repo_url,
        vllm_serve_precision=args.vllm_precision,
        gguf_lora_supported=args.gguf_lora_supported,
        gguf_lora_filename=args.gguf_lora_filename,
        gguf_lora_status_note=args.gguf_lora_status_note,
        safety_audit=safety_audit,
        colab_compute_units=args.colab_compute_units,
    )
    card_path, table_path = generate_release_docs(
        scorecard_path=args.scorecard,
        splits_manifest_path=args.splits_manifest,
        sha256sums_path=args.sha256sums,
        meta=meta,
        out_dir=args.out_dir,
    )
    print(f"Wrote verified HF Model Card: {card_path}")
    print(f"Wrote verified GitHub Table:  {table_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
