#!/usr/bin/env python3
"""Assemble, sanitize, checksum, and optionally publish a public Tenon Hugging Face release.

Stages a complete, auditable release bundle:
  - Root primary PEFT LoRA (`adapter_model.safetensors`, canonical HF `adapter_config.json`,
    `tenon_manifest.json`, optional `merge_manifest.json`, `apply_adapter.py`)
  - Optional secondary adapter variants (`adapters/<variant>/...`)
  - Optional GGUF artifacts (`*.gguf`)
  - Verified Model Card (`README.md`) generated strictly via `tenon.reporting.model_card`
  - `reproduce/` (`SCORECARD.md`, `scorecard.json`, `DIAGNOSIS.md`, `EXPERIMENTS.md`,
    `splits_manifest.json`, sanitized raw eval JSONLs with upstream semgrep redaction)
  - Authoritative root `SHA256SUMS.txt` verified byte-for-byte via `pre_public_sanitize_check.py`

Public push (`--push`) is fail-closed: it refuses to upload unless `pre_public_sanitize_check`
passes with 0 findings, and hardcodes `private=False` (never creates private repos).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tenon.core.io_utils import atomic_write_json, atomic_write_text, sha256_file
from tenon.core.time_utils import now_cst_iso
from tenon.models import get_adapter
from tenon.reporting.model_card import (
    GITHUB_REPO_URL,
    ModelCardMetadata,
    QuantizedArtifactInfo,
    SafetyAuditSummary,
    load_and_validate_release_artifacts,
    render_hf_model_card,
)
from tenon.reporting.scorecard import (
    Scorecard,
    apply_safety_audit_to_scorecard,
    render_scorecard_markdown,
)
from tenon.training.adapter_export import (
    _read_safetensors_keys,
    _render_apply_adapter_script,
    audit_adapter_vllm_parity,
)

_HF_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_SENSITIVE_SEMGREP_KEYS = frozenset(
    {
        "test_fixture_content",
        "rule_spec",
        "raw_prompt",
        "prompt",
        "raw_response",
        "rule_yaml",
        "example_vulnerable",
        "example_safe",
        "hard_negative_fixtures",
    }
)
_REDACTED_UPSTREAM_MARKER = "[REDACTED: upstream semgrep/semgrep-rules content]"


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


def _scrub_host_paths_in_text(text: str, san: Any) -> str:
    def _replace(match: re.Match[str]) -> str:
        val = match.group(0)
        if val.endswith(("/", "\\")):
            return "<user-home>/"
        return "<user-home>"

    return san._HOST_PATH_RE.sub(_replace, text)


def _sanitize_json_value(
    value: Any,
    san: Any,
    *,
    redact_semgrep: bool,
    parent_key: str | None = None,
) -> Any:
    if isinstance(value, str):
        cleaned = _scrub_host_paths_in_text(value, san)
        if (
            redact_semgrep
            and parent_key in _SENSITIVE_SEMGREP_KEYS
            and san._string_contains_unredacted_semgrep_payload(cleaned)
        ):
            return _REDACTED_UPSTREAM_MARKER
        return cleaned
    if isinstance(value, list):
        return [
            _sanitize_json_value(
                item, san, redact_semgrep=redact_semgrep, parent_key=parent_key
            )
            for item in value
        ]
    if isinstance(value, dict):
        return {
            str(k): _sanitize_json_value(
                v, san, redact_semgrep=redact_semgrep, parent_key=str(k)
            )
            for k, v in value.items()
        }
    return value


def _sanitize_record_obj(obj: Any, san: Any) -> Any:
    if isinstance(obj, dict):
        blob = json.dumps(obj, ensure_ascii=False)
        refs_upstream = bool(san._SEMGREP_UPSTREAM_REF_RE.search(blob))
        cleaned = _sanitize_json_value(obj, san, redact_semgrep=refs_upstream)
        if refs_upstream:
            cleaned["redacted_upstream"] = True
        return cleaned
    if isinstance(obj, list):
        return [_sanitize_record_obj(item, san) for item in obj]
    if isinstance(obj, str):
        return _scrub_host_paths_in_text(obj, san)
    return obj


def _stage_sanitized_text_or_json(src: Path, dst: Path, san: Any) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    suffix = src.suffix.lower()
    raw_text = src.read_text(encoding="utf-8", errors="replace")

    if suffix == ".jsonl":
        out_lines: list[str] = []
        for raw_line in raw_text.splitlines():
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                out_lines.append(_scrub_host_paths_in_text(stripped, san))
                continue
            sanitized = _sanitize_record_obj(parsed, san)
            out_lines.append(json.dumps(sanitized, ensure_ascii=False))
        atomic_write_text(dst, ("\n".join(out_lines) + "\n") if out_lines else "")
        return

    if suffix == ".json":
        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError:
            atomic_write_text(dst, _scrub_host_paths_in_text(raw_text, san))
            return
        sanitized = _sanitize_record_obj(parsed, san)
        atomic_write_json(dst, sanitized)
        return

    atomic_write_text(dst, _scrub_host_paths_in_text(raw_text, san))


def _write_canonical_adapter_config(src_cfg: Path, dst_cfg: Path, base_model_id: str) -> None:
    cfg = json.loads(src_cfg.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected JSON object in {src_cfg}")
    cfg["base_model_name_or_path"] = base_model_id
    atomic_write_json(dst_cfg, cfg)


def _stage_adapter_dir(
    src_dir: Path,
    dst_dir: Path,
    *,
    base_model_id: str,
    model_key: str,
    san: Any,
    scorecard_data: dict[str, Any] | None = None,
    require_apply_and_manifest: bool = True,
) -> dict[str, Any]:
    weights_src = src_dir / "adapter_model.safetensors"
    cfg_src = src_dir / "adapter_config.json"
    if not weights_src.is_file() or not cfg_src.is_file():
        raise FileNotFoundError(
            f"Adapter directory missing adapter_model.safetensors or adapter_config.json: {src_dir}"
        )

    adapter = get_adapter(model_key)
    keys = _read_safetensors_keys(weights_src)
    parity = audit_adapter_vllm_parity(keys, adapter.spec.arch_family)
    if not parity.passed:
        raise ValueError(
            f"Adapter vLLM parity audit FAILED for {src_dir.name}: "
            f"forbidden={parity.forbidden_hits}, unsupported={parity.unsupported_vllm_leaves}, "
            f"prefix={parity.detected_prefix}, notes={parity.notes}"
        )

    dst_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(weights_src, dst_dir / "adapter_model.safetensors")
    _write_canonical_adapter_config(cfg_src, dst_dir / "adapter_config.json", base_model_id)

    merge_manifest_src = src_dir / "merge_manifest.json"
    if merge_manifest_src.is_file():
        _stage_sanitized_text_or_json(merge_manifest_src, dst_dir / "merge_manifest.json", san)

    tenon_manifest_src = src_dir / "tenon_manifest.json"
    if tenon_manifest_src.is_file():
        _stage_sanitized_text_or_json(tenon_manifest_src, dst_dir / "tenon_manifest.json", san)
    elif require_apply_and_manifest:
        adp_sha = sha256_file(dst_dir / "adapter_model.safetensors")
        synth_manifest: dict[str, Any] = {
            "schema_version": "tenon.release_adapter_manifest.v1",
            "created_at_cst": now_cst_iso(),
            "model_id": base_model_id,
            "model_revision": (
                str(scorecard_data.get("model_revision") or adapter.spec.revision_sha)
                if scorecard_data
                else adapter.spec.revision_sha
            ),
            "adapter_name": (
                str(scorecard_data.get("adapter_name") or adapter.spec.adapter_output_name)
                if scorecard_data
                else adapter.spec.adapter_output_name
            ),
            "adapter_sha256": adp_sha,
            "parity_audit": parity.model_dump(mode="json"),
        }
        atomic_write_json(dst_dir / "tenon_manifest.json", synth_manifest)

    apply_src = src_dir / "apply_adapter.py"
    if apply_src.is_file():
        _stage_sanitized_text_or_json(apply_src, dst_dir / "apply_adapter.py", san)
    elif require_apply_and_manifest:
        atomic_write_text(dst_dir / "apply_adapter.py", _render_apply_adapter_script(adapter))

    return {
        "adapter_sha256": sha256_file(dst_dir / "adapter_model.safetensors"),
        "parity_passed": parity.passed,
        "key_count": parity.key_count,
    }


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


def _parse_kv_mapping(raw_items: Sequence[str], flag_name: str) -> list[tuple[str, Path]]:
    out: list[tuple[str, Path]] = []
    for item in raw_items:
        if "=" not in item:
            raise ValueError(f"{flag_name} expects DEST=SRC_PATH, got {item!r}")
        dest, src = item.split("=", 1)
        dest_clean = dest.strip().strip("/")
        if not dest_clean or ".." in Path(dest_clean).parts:
            raise ValueError(f"Unsafe relative destination in {flag_name}: {dest!r}")
        out.append((dest_clean, Path(src.strip())))
    return out


def assemble_hf_release(
    *,
    adapter_dir: str | Path,
    base_model_id: str,
    adapter_repo_id: str,
    model_key: str,
    scorecard_path: str | Path,
    splits_manifest_path: str | Path,
    out_dir: str | Path,
    scorecard_md_path: str | Path | None = None,
    diagnosis_md_path: str | Path | None = None,
    experiments_md_path: str | Path | None = None,
    safety_audit_json_path: str | Path | None = None,
    quantized_artifacts_json_path: str | Path | None = None,
    extra_adapters: Sequence[tuple[str, Path]] = (),
    raw_log_dirs: Sequence[tuple[str, Path]] = (),
    extra_reproduce_files: Sequence[tuple[str, Path]] = (),
    gguf_files: Sequence[tuple[str, Path]] = (),
    github_repo_url: str = GITHUB_REPO_URL,
    vllm_precision: str | None = None,
    gguf_lora_supported: bool = False,
    gguf_lora_filename: str | None = None,
    gguf_lora_status_note: str | None = None,
    training_summary: str | None = None,
    colab_compute_units: float | None = None,
    clean_out_dir: bool = False,
    push: bool = False,
) -> dict[str, Any]:
    """Assemble a sanitized, checksum-verified public Hugging Face release bundle."""
    if not _HF_REPO_ID_RE.fullmatch(base_model_id.strip()):
        raise ValueError(
            f"base_model_id must be a canonical HF repo ID (<org>/<repo>), got {base_model_id!r}"
        )
    if not _HF_REPO_ID_RE.fullmatch(adapter_repo_id.strip()):
        raise ValueError(
            f"adapter_repo_id must be a canonical HF repo ID (<org>/<repo>), "
            f"got {adapter_repo_id!r}"
        )

    san = _load_sanitize_module()
    dst = Path(out_dir)
    if dst.exists() and any(dst.iterdir()):
        if not clean_out_dir:
            raise FileExistsError(
                f"Output directory is non-empty (pass --clean to rebuild): {dst}"
            )
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)

    sc_src = Path(scorecard_path)
    sp_src = Path(splits_manifest_path)
    if not sc_src.is_file():
        raise FileNotFoundError(f"Missing scorecard.json: {sc_src}")
    if not sp_src.is_file():
        raise FileNotFoundError(f"Missing splits_manifest.json: {sp_src}")
    sc_data = json.loads(sc_src.read_text(encoding="utf-8"))

    # 1. Stage primary adapter at bundle root (with canonical HF base_model_name_or_path).
    primary_info = _stage_adapter_dir(
        Path(adapter_dir),
        dst,
        base_model_id=base_model_id.strip(),
        model_key=model_key,
        san=san,
        scorecard_data=sc_data,
        require_apply_and_manifest=True,
    )

    # 2. Stage optional secondary variant adapters (e.g. Harness-optimized r=8 variant).
    variant_infos: dict[str, dict[str, Any]] = {}
    for rel_sub, var_src in extra_adapters:
        variant_infos[rel_sub] = _stage_adapter_dir(
            var_src,
            dst / rel_sub,
            base_model_id=base_model_id.strip(),
            model_key=model_key,
            san=san,
            scorecard_data=None,
            require_apply_and_manifest=False,
        )

    safety_audit: SafetyAuditSummary | None = None
    if safety_audit_json_path:
        safety_audit = SafetyAuditSummary.model_validate(
            json.loads(Path(safety_audit_json_path).read_text(encoding="utf-8"))
        )

    # 3. Stage reproduce/ reports, manifests, and sanitized raw eval logs.
    repro_dir = dst / "reproduce"
    repro_dir.mkdir(parents=True, exist_ok=True)
    if safety_audit is not None:
        # Upgrade staged scorecard with dual-reported Track E2 semantic audit so reproduce/
        # SCORECARD.md & scorecard.json reflect the verified PASS gate while keeping raw regex data.
        upgraded_sc = apply_safety_audit_to_scorecard(
            Scorecard.model_validate(sc_data),
            safety_audit,
        )
        atomic_write_json(
            repro_dir / "scorecard.json",
            _sanitize_record_obj(upgraded_sc.model_dump(mode="json"), san),
        )
        atomic_write_text(
            repro_dir / "SCORECARD.md",
            _scrub_host_paths_in_text(render_scorecard_markdown(upgraded_sc), san),
        )
        atomic_write_json(
            repro_dir / "safety_audit.json",
            _sanitize_record_obj(safety_audit.model_dump(mode="json"), san),
        )
    else:
        _stage_sanitized_text_or_json(sc_src, repro_dir / "scorecard.json", san)
        sc_md = Path(scorecard_md_path) if scorecard_md_path else sc_src.parent / "SCORECARD.md"
        if sc_md.is_file():
            _stage_sanitized_text_or_json(sc_md, repro_dir / "SCORECARD.md", san)
        else:
            parsed_sc = Scorecard.model_validate(sc_data)
            atomic_write_text(
                repro_dir / "SCORECARD.md",
                _scrub_host_paths_in_text(render_scorecard_markdown(parsed_sc), san),
            )
    _stage_sanitized_text_or_json(sp_src, repro_dir / "splits_manifest.json", san)

    diag_md = Path(diagnosis_md_path) if diagnosis_md_path else sc_src.parent / "DIAGNOSIS.md"
    if diag_md.is_file():
        _stage_sanitized_text_or_json(diag_md, repro_dir / "DIAGNOSIS.md", san)

    if experiments_md_path:
        exp_md = Path(experiments_md_path)
        if not exp_md.is_file():
            raise FileNotFoundError(f"Missing EXPERIMENTS.md: {exp_md}")
        _stage_sanitized_text_or_json(exp_md, repro_dir / "EXPERIMENTS.md", san)

    for arm_label, raw_dir in raw_log_dirs:
        if not raw_dir.is_dir():
            raise FileNotFoundError(f"Raw log directory not found for {arm_label!r}: {raw_dir}")
        for src_file in sorted(raw_dir.rglob("*")):
            if not src_file.is_file():
                continue
            if src_file.name in san._FORBIDDEN_SECRET_FILENAMES:
                continue
            if src_file.suffix.lower() not in {".jsonl", ".json", ".md", ".txt"}:
                continue
            rel = src_file.relative_to(raw_dir)
            _stage_sanitized_text_or_json(src_file, repro_dir / "raw" / arm_label / rel, san)

    for dest_rel, extra_src in extra_reproduce_files:
        if not extra_src.is_file():
            raise FileNotFoundError(f"Extra reproduce file not found: {extra_src}")
        _stage_sanitized_text_or_json(extra_src, repro_dir / dest_rel, san)

    # 4. Stage optional GGUF files cleanly.
    staged_ggufs: list[str] = []
    for dest_rel, g_src in gguf_files:
        if not g_src.is_file():
            raise FileNotFoundError(f"GGUF file not found: {g_src}")
        target = dst / dest_rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(g_src, target)
        staged_ggufs.append(dest_rel)

    # 5. Write initial SHA256SUMS.txt, render verified Model Card README.md, then refresh checksums.
    sums_path, _ = _write_root_sha256sums(dst)

    quant_infos: list[QuantizedArtifactInfo] = []
    if quantized_artifacts_json_path:
        raw_quants = json.loads(Path(quantized_artifacts_json_path).read_text(encoding="utf-8"))
        quant_infos = [QuantizedArtifactInfo.model_validate(item) for item in raw_quants]

    meta = ModelCardMetadata(
        adapter_repo_id=adapter_repo_id.strip(),
        github_repo_url=github_repo_url,
        vllm_serve_precision=vllm_precision,  # type: ignore[arg-type]
        gguf_lora_supported=gguf_lora_supported,
        gguf_lora_filename=gguf_lora_filename,
        gguf_lora_status_note=gguf_lora_status_note,
        quantized_artifacts=quant_infos,
        safety_audit=safety_audit,
        colab_compute_units=colab_compute_units,
        training_summary=training_summary,
    )
    verified = load_and_validate_release_artifacts(
        scorecard_path=repro_dir / "scorecard.json",
        splits_manifest_path=repro_dir / "splits_manifest.json",
        sha256sums_path=sums_path,
        safety_audit=safety_audit,
    )
    card_md = render_hf_model_card(verified, meta)
    atomic_write_text(dst / "README.md", card_md)

    # Recompute authoritative SHA256SUMS.txt so README.md is covered too.
    _, total_hashed = _write_root_sha256sums(dst)

    # 6. MANDATORY fail-closed pre-public sanitization & SHA-256 verification gate.
    sanitize_report = san.run_sanitize_check(release_dir=dst, require_sha256sums=True)
    if not sanitize_report.passed:
        summary = "; ".join(
            f"[{f.category}] {f.path}:{f.line or '-'}: {f.detail}"
            for f in sanitize_report.findings[:10]
        )
        raise RuntimeError(
            f"Pre-public sanitization FAILED ({len(sanitize_report.findings)} findings): {summary}"
        )

    pushed_url: str | None = None
    if push:
        from huggingface_hub import HfApi  # noqa: PLC0415

        api = HfApi()
        # Public research release policy: hardcode private=False, never create private repos.
        api.create_repo(
            repo_id=adapter_repo_id.strip(),
            repo_type="model",
            private=False,
            exist_ok=True,
        )
        api.upload_folder(
            repo_id=adapter_repo_id.strip(),
            repo_type="model",
            folder_path=str(dst),
            commit_message=f"Publish verified Tenon release ({now_cst_iso()})",
        )
        pushed_url = f"https://huggingface.co/{adapter_repo_id.strip()}"

    return {
        "schema_version": "tenon.hf_release_assembly.v1",
        "created_at_cst": now_cst_iso(),
        "adapter_repo_id": adapter_repo_id.strip(),
        "base_model_id": base_model_id.strip(),
        "primary_adapter": primary_info,
        "variant_adapters": variant_infos,
        "staged_gguf_files": staged_ggufs,
        "hashed_files": total_hashed,
        "sanitize_passed": sanitize_report.passed,
        "sanitize_checked_files": sanitize_report.checked_files,
        "sanitize_verified_sha256_files": sanitize_report.verified_sha256_files,
        "sanitize_findings": len(sanitize_report.findings),
        "pushed": bool(push),
        "pushed_url": pushed_url,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adapter-dir", required=True)
    ap.add_argument("--base-model-id", required=True)
    ap.add_argument("--adapter-repo-id", required=True)
    ap.add_argument("--model-key", required=True)
    ap.add_argument("--scorecard", required=True)
    ap.add_argument("--splits-manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--scorecard-md", default=None)
    ap.add_argument("--diagnosis-md", default=None)
    ap.add_argument("--experiments-md", default=None)
    ap.add_argument("--safety-audit-json", default=None)
    ap.add_argument("--quantized-artifacts-json", default=None)
    ap.add_argument("--extra-adapter", action="append", default=[])
    ap.add_argument("--raw-logs", action="append", default=[])
    ap.add_argument("--extra-reproduce-file", action="append", default=[])
    ap.add_argument("--gguf-file", action="append", default=[])
    ap.add_argument("--github-repo-url", default=GITHUB_REPO_URL)
    ap.add_argument("--vllm-precision", choices=("bf16", "fp8"), default=None)
    ap.add_argument("--gguf-lora-supported", action="store_true", default=False)
    ap.add_argument("--gguf-lora-filename", default=None)
    ap.add_argument("--gguf-lora-status-note", default=None)
    ap.add_argument("--training-summary", default=None)
    ap.add_argument("--colab-compute-units", type=float, default=None)
    ap.add_argument("--clean", action="store_true", default=False)
    ap.add_argument("--push", action="store_true", default=False)
    ap.add_argument("--report-out", default=None)
    args = ap.parse_args(argv)

    gguf_pairs: list[tuple[str, Path]] = []
    for item in args.gguf_file:
        if "=" in item:
            gguf_pairs.extend(_parse_kv_mapping([item], "--gguf-file"))
        else:
            p = Path(item)
            gguf_pairs.append((p.name, p))

    report = assemble_hf_release(
        adapter_dir=args.adapter_dir,
        base_model_id=args.base_model_id,
        adapter_repo_id=args.adapter_repo_id,
        model_key=args.model_key,
        scorecard_path=args.scorecard,
        splits_manifest_path=args.splits_manifest,
        out_dir=args.out_dir,
        scorecard_md_path=args.scorecard_md,
        diagnosis_md_path=args.diagnosis_md,
        experiments_md_path=args.experiments_md,
        safety_audit_json_path=args.safety_audit_json,
        quantized_artifacts_json_path=args.quantized_artifacts_json,
        extra_adapters=_parse_kv_mapping(args.extra_adapter, "--extra-adapter"),
        raw_log_dirs=_parse_kv_mapping(args.raw_logs, "--raw-logs"),
        extra_reproduce_files=_parse_kv_mapping(
            args.extra_reproduce_file, "--extra-reproduce-file"
        ),
        gguf_files=gguf_pairs,
        github_repo_url=args.github_repo_url,
        vllm_precision=args.vllm_precision,
        gguf_lora_supported=args.gguf_lora_supported,
        gguf_lora_filename=args.gguf_lora_filename,
        gguf_lora_status_note=args.gguf_lora_status_note,
        training_summary=args.training_summary,
        colab_compute_units=args.colab_compute_units,
        clean_out_dir=args.clean,
        push=args.push,
    )
    if args.report_out:
        atomic_write_json(Path(args.report_out), report)
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
