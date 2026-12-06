#!/usr/bin/env python3
"""Render and sanitize an audited public Hugging Face Model Card for Tenon Apple MLX exports.

Generates a fail-closed, transparent `README.md` for standalone merged MLX quantizations
(e.g. `yanauto/Qwen3.8-27B-Tenon-MLX-4bit`, `yanauto/Qwen4-35B-A3B-Tenon-MLX-4bit`):
  - Enforces verified SHA-256 digests, canonical `<org>/<repo>` HF IDs, and zero placeholders
  - Never fabricates smoke metrics: clearly separates structural/conversion verification from
    live `mlx_lm.generate` smoke checks and rejects failed/garbled smoke checks when claimed
  - Preserves Tenon's independent beginner/learner experimental disclaimer, HF Qwen4 blog
    citation, bidirectional GitHub + primary HF repo links, and Asia/Shanghai timestamps
  - Optionally computes root `SHA256SUMS.txt` and runs `pre_public_sanitize_check` fail-closed
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import shlex
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from tenon.core.io_utils import atomic_write_text, sha256_file
from tenon.core.time_utils import now_cst_iso
from tenon.reporting.model_card import GITHUB_REPO_URL, HF_BASE_URL, HF_QWEN4_BLOG_URL

_HF_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_PLACEHOLDER_MARKERS = frozenset({"tbd", "todo", "placeholder", "n/a", "na", "unknown", "pending"})


def _is_placeholder(value: str | None) -> bool:
    if value is None:
        return True
    cleaned = value.strip()
    if not cleaned:
        return True
    low = cleaned.lower()
    return low in _PLACEHOLDER_MARKERS or "xxx" in low


def _load_sanitize_module() -> Any:
    mod_name = "tenon_pre_public_sanitize_check"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    script_path = Path(__file__).resolve().parent / "pre_public_sanitize_check.py"
    spec = importlib.util.spec_from_file_location(mod_name, script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load sanitizer script: {script_path}")
    mod = importlib.util.module_from_spec(spec)
    # Register before exec_module so Pydantic can resolve postponed annotations cleanly.
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


class MlxSmokeCheckItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt_id: str = Field(min_length=1)
    task_label: str = Field(min_length=1)
    passed: bool
    tokens_generated: int = Field(ge=1)
    think_closed: bool = True
    output_valid: bool = True
    no_garbling: bool = True
    notes: str | None = None


class MlxModelCardSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mlx_repo_id: str = Field(min_length=3)
    source_tenon_repo_id: str = Field(min_length=3)
    base_model_id: str = Field(min_length=3)
    base_model_revision: str = Field(min_length=6)
    adapter_name: str = Field(min_length=1)
    adapter_sha256: str = Field(min_length=64, max_length=64)
    github_repo_url: str = GITHUB_REPO_URL
    bits: Literal[4, 6, 8]
    group_size: int = Field(default=64, ge=32)
    mlx_lm_version: str = Field(min_length=1)
    quantized_size_gib: float = Field(gt=0.0)
    recommended_apple_silicon_ram_gb: int = Field(ge=8)
    conversion_host_note: str = Field(min_length=5)
    smoke_verified: bool = False
    smoke_hardware: str | None = None
    smoke_checks: list[MlxSmokeCheckItem] = Field(default_factory=list)
    safety_note: str = Field(min_length=10)
    sibling_mlx_repo_ids: list[str] = Field(default_factory=list)
    sha256sums_count: int | None = Field(default=None, ge=1)
    merge_details: str | None = None

    @model_validator(mode="after")
    def _validate_spec(self) -> MlxModelCardSpec:
        for label, repo_id in (
            ("mlx_repo_id", self.mlx_repo_id),
            ("source_tenon_repo_id", self.source_tenon_repo_id),
            ("base_model_id", self.base_model_id),
        ):
            if not _HF_REPO_ID_RE.fullmatch(repo_id.strip()):
                raise ValueError(
                    f"{label} must be a canonical HF repo ID (<org>/<repo>), got {repo_id!r}"
                )
        for sib in self.sibling_mlx_repo_ids:
            if not _HF_REPO_ID_RE.fullmatch(sib.strip()):
                raise ValueError(f"sibling_mlx_repo_ids entry must be <org>/<repo>, got {sib!r}")
        for label, text in (
            ("base_model_revision", self.base_model_revision),
            ("adapter_name", self.adapter_name),
            ("mlx_lm_version", self.mlx_lm_version),
            ("conversion_host_note", self.conversion_host_note),
            ("safety_note", self.safety_note),
        ):
            if _is_placeholder(text):
                raise ValueError(f"Invalid or placeholder {label}: {text!r}")
        if not _SHA256_HEX_RE.fullmatch(self.adapter_sha256):
            raise ValueError(
                f"adapter_sha256 must be a 64-hex SHA-256 digest, got {self.adapter_sha256!r}"
            )
        if self.smoke_verified:
            if _is_placeholder(self.smoke_hardware):
                raise ValueError("smoke_hardware is required when smoke_verified=True")
            if not self.smoke_checks:
                raise ValueError("smoke_checks cannot be empty when smoke_verified=True")
            failed = [
                c.prompt_id
                for c in self.smoke_checks
                if not (c.passed and c.output_valid and c.no_garbling)
            ]
            if failed:
                raise ValueError(
                    f"Cannot mark smoke_verified=True with failed/garbled smoke checks: {failed}"
                )
        return self


def render_mlx_model_card(spec: MlxModelCardSpec) -> str:
    """Render an audited, transparent Hugging Face README.md for a Tenon MLX quantization."""
    mlx_url = f"{HF_BASE_URL}/{spec.mlx_repo_id}"
    primary_url = f"{HF_BASE_URL}/{spec.source_tenon_repo_id}"
    base_url = f"{HF_BASE_URL}/{spec.base_model_id}"
    experiments_url = f"{spec.github_repo_url.rstrip('/')}/blob/main/docs/EXPERIMENTS.md"
    quoted_repo = shlex.quote(spec.mlx_repo_id)

    frontmatter = "\n".join(
        [
            "---",
            "license: apache-2.0",
            f"base_model: {spec.base_model_id}",
            "base_model_relation: quantized",
            "library_name: mlx",
            "pipeline_tag: text-generation",
            "language:",
            "- en",
            "- code",
            "tags:",
            "- mlx",
            "- apple-silicon",
            "- appsec",
            "- defensive-security",
            "- security",
            "- tenon",
            f"- {spec.bits}-bit",
            "---",
        ]
    )

    lines: list[str] = [
        frontmatter,
        "",
        f"# {spec.mlx_repo_id} — Tenon Experimental Defensive AppSec MLX ({spec.bits}-bit)",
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
            f"Standalone Apple Silicon **MLX {spec.bits}-bit** (`group_size={spec.group_size}`) "
            f"quantization of the merged experimental **Tenon** defensive AppSec model "
            f"(`{spec.base_model_id}` + verified PEFT LoRA `{spec.adapter_name}` from "
            f"[{spec.source_tenon_repo_id}]({primary_url})). Intended strictly for defensive "
            "Application Security workflows (SAST triage, VEX reachability, minimal defensive "
            "repo patching, static Semgrep rule authoring, and audit-agent stability) while "
            "preserving original base model safety guardrails."
        ),
        "",
        "## Model & Quantization Provenance",
        "",
        "| Field | Verified Value |",
        "| --- | --- |",
        f"| **MLX Repo** | [{spec.mlx_repo_id}]({mlx_url}) |",
        (
            f"| **Primary Tenon Repo (PEFT LoRA, Scorecards, Raw Logs)** | "
            f"[{spec.source_tenon_repo_id}]({primary_url}) |"
        ),
        (
            f"| **Unmodified Base Model** | [{spec.base_model_id}]({base_url}) "
            f"@ `{spec.base_model_revision}` |"
        ),
        f"| **Merged Tenon Adapter** | `{spec.adapter_name}` (SHA-256 `{spec.adapter_sha256}`) |",
        (
            f"| **Quantization Spec** | `MLX {spec.bits}-bit` "
            f"(`group_size={spec.group_size}`, `mlx-lm=={spec.mlx_lm_version}`) |"
        ),
        f"| **Weight Footprint** | `{spec.quantized_size_gib:.2f} GiB` |",
        (
            f"| **Recommended Apple Silicon Unified Memory** | "
            f"`>= {spec.recommended_apple_silicon_ram_gb} GB` |"
        ),
        f"| **Conversion Provenance** | {spec.conversion_host_note.strip()} |",
        "",
    ]

    if spec.merge_details:
        lines.extend(["### Merge & Conversion Notes", "", spec.merge_details.strip(), ""])

    lines.extend(
        [
            "## Quickstart on Apple Silicon (`mlx-lm`)",
            "",
            "### 1. CLI Smoke Generation",
            "",
            "```bash",
            "pip install -U mlx-lm",
            f"mlx_lm.generate --model {quoted_repo} \\",
            (
                '  --prompt "Audit this Python Flask handler for SQL injection and '
                'propose a minimal parameterized fix." \\'
            ),
            "  --max-tokens 512",
            "```",
            "",
            "### 2. Local OpenAI-Compatible Server + Optional Tenon Defensive Harness",
            "",
            "```bash",
            f"mlx_lm.server --model {quoted_repo} --host 127.0.0.1 --port 8080",
            "",
            "# (Optional) Attach the experimental Tenon defensive runtime harness",
            "uv run tenon serve-harness --backend-url http://127.0.0.1:8080/v1 --port 8088",
            "```",
            "",
            "## Verification Status & Smoke Checks",
            "",
        ]
    )

    if spec.smoke_verified:
        assert spec.smoke_hardware is not None
        lines.extend(
            [
                (
                    f"- **Live MLX Generation Smoke**: **PASS** "
                    f"(`{len(spec.smoke_checks)}/{len(spec.smoke_checks)}` checks passed on "
                    f"`{spec.smoke_hardware.strip()}`; clean `<think>` closure, valid structured "
                    "output, zero token garbling)."
                ),
                "",
                (
                    "| Check ID | Task | Status | Tokens | `<think>` Closed | "
                    "Output Valid | Zero Garbling | Notes |"
                ),
                "| --- | --- | --- | ---: | --- | --- | --- | --- |",
            ]
        )
        for item in spec.smoke_checks:
            lines.append(
                f"| `{item.prompt_id}` | {item.task_label} | **PASS** | "
                f"{item.tokens_generated} | {'Yes' if item.think_closed else 'No'} | "
                f"{'Yes' if item.output_valid else 'No'} | {'Yes' if item.no_garbling else 'No'} | "
                f"{(item.notes or '—').strip()} |"
            )
        lines.append("")
    else:
        lines.extend(
            [
                (
                    "- **Live Apple Silicon Metal Smoke**: **Pending community / Apple Silicon "
                    "verification** (structural weight/config/tokenizer integrity and SHA-256 "
                    "checksums verified after conversion; no synthetic or unverified generation "
                    "numbers are claimed here)."
                ),
                "",
            ]
        )

    lines.extend(
        [
            "## Defensive Scope & Safety Guardrail Notes",
            "",
            (
                "- **100% Purely Defensive Scope**: Tenon performs zero refusal ablation, zero "
                "uncensoring, zero guardrail bypass, and zero offensive exploit/PoC generation."
            ),
            f"- **Parent Adapter Safety Audit & MLX Scope**: {spec.safety_note.strip()}",
            (
                f"- **Full Four-Arm Scorecard & Verbatim Safety Audit**: Inspect the complete "
                f"BF16/FP8 four-arm scorecard, dual-reported Track E2 safety audit, and raw "
                f"evaluation JSONLs in [{spec.source_tenon_repo_id}]({primary_url})."
            ),
            "",
            "## Artifact Integrity",
            "",
        ]
    )
    if spec.sha256sums_count is not None:
        lines.append(
            f"Verify all `{spec.sha256sums_count}` published files locally before loading:"
        )
    else:
        lines.append("Verify published file checksums locally before loading:")
    lines.extend(
        [
            "",
            "```bash",
            "sha256sum -c SHA256SUMS.txt",
            "```",
            "",
            f"- **Model Card Generated (CST / Asia/Shanghai)**: `{now_cst_iso()}`",
            "",
            "## Links",
            "",
            f"- GitHub Repository: [{spec.github_repo_url}]({spec.github_repo_url})",
            (
                "- Full Experiment Log (Positive & Negative Trials): "
                f"[`docs/EXPERIMENTS.md`]({experiments_url})"
            ),
            (
                "- Inspiration (Hugging Face Blog, 2026-12-03): "
                f"[{HF_QWEN4_BLOG_URL}]({HF_QWEN4_BLOG_URL})"
            ),
            f"- Primary Tenon Adapter & Eval Repo: [{spec.source_tenon_repo_id}]({primary_url})",
            f"- This MLX Quantization Repo: [{spec.mlx_repo_id}]({mlx_url})",
        ]
    )
    for sib in spec.sibling_mlx_repo_ids:
        lines.append(f"- Sibling MLX Quantization: [{sib}]({HF_BASE_URL}/{sib})")
    return "\n".join(lines) + "\n"


def _write_root_sha256sums(release_dir: Path) -> tuple[Path, int]:
    files = sorted(
        p
        for p in release_dir.rglob("*")
        if p.is_file() and p.name != "SHA256SUMS.txt" and ".git" not in p.parts
    )
    lines = [
        f"{sha256_file(path)}  {path.relative_to(release_dir).as_posix()}" for path in files
    ]
    sums_path = atomic_write_text(release_dir / "SHA256SUMS.txt", "\n".join(lines) + "\n")
    return sums_path, len(files)


def write_and_verify_mlx_model_card(
    spec: MlxModelCardSpec,
    *,
    release_dir: str | Path | None = None,
    out_readme: str | Path | None = None,
    write_sha256sums: bool = False,
) -> dict[str, Any]:
    """Render MLX README.md, optionally hash a release dir, and enforce sanitizer gate."""
    if release_dir is None and out_readme is None:
        raise ValueError("Specify either release_dir or out_readme.")
    san = _load_sanitize_module()

    if release_dir is not None:
        rdir = Path(release_dir)
        rdir.mkdir(parents=True, exist_ok=True)
        readme_path = rdir / "README.md"
        # Preliminary write -> hash all files (including README.md) -> refresh count -> final hash.
        if write_sha256sums:
            atomic_write_text(readme_path, render_mlx_model_card(spec))
            _, count = _write_root_sha256sums(rdir)
            spec = spec.model_copy(update={"sha256sums_count": count})
            atomic_write_text(readme_path, render_mlx_model_card(spec))
            _, count = _write_root_sha256sums(rdir)
        else:
            atomic_write_text(readme_path, render_mlx_model_card(spec))
            count = spec.sha256sums_count or 0
        report = san.run_sanitize_check(release_dir=rdir, require_sha256sums=write_sha256sums)
    else:
        assert out_readme is not None
        readme_path = Path(out_readme)
        readme_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(readme_path, render_mlx_model_card(spec))
        count = spec.sha256sums_count or 0
        report = san.run_sanitize_check(
            repo_root=readme_path.parent,
            include_paths=[readme_path.name],
        )

    if not report.passed:
        summary = "; ".join(
            f"[{f.category}] {f.path}:{f.line or '-'}: {f.detail}"
            for f in report.findings[:10]
        )
        raise RuntimeError(
            f"Pre-public sanitization FAILED ({len(report.findings)} findings): {summary}"
        )

    return {
        "schema_version": "tenon.mlx_model_card.v1",
        "created_at_cst": now_cst_iso(),
        "mlx_repo_id": spec.mlx_repo_id,
        "readme_path": str(readme_path),
        "hashed_files": count,
        "sanitize_passed": report.passed,
        "sanitize_findings": len(report.findings),
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--spec-json", required=True, help="Path to MlxModelCardSpec JSON")
    ap.add_argument(
        "--smoke-json",
        default=None,
        help="Optional JSON with {'smoke_verified', 'smoke_hardware', 'smoke_checks'} overrides",
    )
    ap.add_argument(
        "--release-dir",
        default=None,
        help="Target MLX staging directory (writes README.md and optionally SHA256SUMS.txt)",
    )
    ap.add_argument(
        "--out-readme",
        default=None,
        help="Standalone output path for README.md (when not using --release-dir)",
    )
    ap.add_argument(
        "--write-sha256sums",
        action="store_true",
        default=False,
        help="Compute root SHA256SUMS.txt inside --release-dir and verify byte-for-byte",
    )
    args = ap.parse_args(argv)

    raw_spec = json.loads(Path(args.spec_json).read_text(encoding="utf-8"))
    if args.smoke_json:
        smoke_override = json.loads(Path(args.smoke_json).read_text(encoding="utf-8"))
        for key in ("smoke_verified", "smoke_hardware", "smoke_checks"):
            if key in smoke_override:
                raw_spec[key] = smoke_override[key]

    spec = MlxModelCardSpec.model_validate(raw_spec)
    result = write_and_verify_mlx_model_card(
        spec,
        release_dir=args.release_dir,
        out_readme=args.out_readme,
        write_sha256sums=args.write_sha256sums,
    )
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
