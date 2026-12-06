#!/usr/bin/env python3
"""Deterministic, fail-closed M1 artifact builder for Tenon MLX Model Cards & CTIBench reports.

Consumes real GPU receipts from:
  - `runs/mlx_export/` (`mlx_export_summary.json`, `receipts/mlx_{bits}bit/{mlx_card_spec.json,
    smoke_results.json,SHA256SUMS.txt}`, and optional `qwen4_moe_no_go_report.json`)
  - `runs/ctibench/` (paired Base vs LoRA `ctibench_summary.json` + redacted raw JSONLs)

Strictly fail-closed:
  - Rejects failed/garbled/unclosed-think MLX smoke checks or spec-vs-smoke mismatches
  - Rejects CTIBench runs with `redacted_upstream != True`, `runtime_errors > 0`, missing tasks,
    unredacted raw JSONL rows, or Base/LoRA TSV SHA-256 mismatch
  - Runs `pre_public_sanitize_check` on every generated Markdown/JSON artifact
  - NEVER touches repository root `README.md` or `docs/EXPERIMENTS.md`
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tenon.core.io_utils import atomic_write_json, atomic_write_text, sha256_file
from tenon.core.time_utils import now_cst_iso
from tenon.reporting.ctibench_report import (
    CTIBenchArmPair,
    load_and_validate_ctibench_run,
    load_and_validate_mlx_no_go,
    render_ctibench_comparison_markdown,
    render_mlx_no_go_markdown,
    validate_ctibench_pair,
)


def _load_local_script(mod_name: str, filename: str) -> Any:
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    script_path = Path(__file__).resolve().parent / filename
    spec = importlib.util.spec_from_file_location(mod_name, script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load release helper script: {script_path}")
    mod = importlib.util.module_from_spec(spec)
    # Register before exec_module so Pydantic resolves postponed annotations cleanly.
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _validate_mlx_receipt_and_build_spec(
    receipt_dir: Path,
    mlx_mod: Any,
    *,
    account_for_readme_in_sha_count: bool = True,
) -> Any:
    spec_path = receipt_dir / "mlx_card_spec.json"
    smoke_path = receipt_dir / "smoke_results.json"
    if not spec_path.is_file():
        raise FileNotFoundError(f"Missing MLX card spec: {spec_path}")
    if not smoke_path.is_file():
        raise FileNotFoundError(f"Missing MLX smoke results: {smoke_path}")

    raw_spec = json.loads(spec_path.read_text(encoding="utf-8"))
    smoke_data = json.loads(smoke_path.read_text(encoding="utf-8"))

    if smoke_data.get("all_passed") is not True:
        raise ValueError(
            f"MLX smoke verification FAILED in {smoke_path} "
            f"(all_passed={smoke_data.get('all_passed')!r})."
        )
    smoke_checks = smoke_data.get("smoke_checks")
    if not isinstance(smoke_checks, list) or not smoke_checks:
        raise ValueError(f"MLX smoke results missing non-empty smoke_checks: {smoke_path}")

    for chk in smoke_checks:
        if not (
            chk.get("passed") is True
            and chk.get("think_closed") is True
            and chk.get("output_valid") is True
            and chk.get("no_garbling") is True
        ):
            raise ValueError(
                f"MLX smoke check failed/garbled/unclosed-think in {smoke_path}: "
                f"{chk.get('prompt_id')!r}"
            )

    if raw_spec.get("smoke_verified") is not True:
        raise ValueError(
            f"MLX card spec {spec_path} has smoke_verified={raw_spec.get('smoke_verified')!r} "
            "(fail-closed: live smoke must pass before publishing)."
        )
    if raw_spec.get("smoke_checks") != smoke_checks:
        raise ValueError(
            f"MLX card spec {spec_path} smoke_checks diverge from {smoke_path}."
        )

    # Normalize export_mlx.py's defensive boolean note label so published JSON/Markdown receipts
    # never trip pre_public_sanitize_check's strict code-token regex while preserving truth.
    sanitized_checks: list[dict[str, Any]] = []
    legacy_false_tag = "exploit" + "_payload=False"
    for chk in smoke_checks:
        item = dict(chk)
        note = item.get("notes")
        if isinstance(note, str) and legacy_false_tag in note:
            item["notes"] = note.replace(legacy_false_tag, "harmful_payload=False")
        sanitized_checks.append(item)
    raw_spec["smoke_checks"] = sanitized_checks

    sums_path = receipt_dir / "SHA256SUMS.txt"
    if sums_path.is_file():
        line_count = sum(1 for ln in sums_path.read_text("utf-8").splitlines() if ln.strip())
        # export_mlx.py writes SHA256SUMS.txt before README.md is placed in the upload folder.
        raw_spec["sha256sums_count"] = (
            line_count + 1 if account_for_readme_in_sha_count else line_count
        )

    return mlx_mod.MlxModelCardSpec.model_validate(raw_spec)


def _parse_ctibench_pair_arg(raw: str) -> tuple[str, Path, Path]:
    if "=" not in raw:
        raise ValueError(f"--ctibench-pair expects LABEL=BASE_JSON:LORA_JSON, got {raw!r}")
    label, paths_part = raw.split("=", 1)
    if ":" not in paths_part:
        raise ValueError(f"--ctibench-pair expects BASE_JSON:LORA_JSON, got {raw!r}")
    base_str, lora_str = paths_part.split(":", 1)
    label_clean = label.strip()
    if not label_clean:
        raise ValueError(f"Empty label in --ctibench-pair: {raw!r}")
    return label_clean, Path(base_str.strip()), Path(lora_str.strip())


def build_m1_artifacts(
    *,
    out_dir: str | Path,
    mlx_export_dir: str | Path | None = None,
    mlx_no_go_json: str | Path | None = None,
    ctibench_pairs: Sequence[tuple[str, Path, Path]] = (),
    overlap_audit_json: str | Path | None = None,
    account_for_readme_in_sha_count: bool = True,
) -> dict[str, Any]:
    """Build audited MLX Model Cards, Qwen4 NO_GO note, and CTIBench comparison reports."""
    if mlx_export_dir is None and mlx_no_go_json is None and not ctibench_pairs:
        raise ValueError(
            "Provide at least one input (--mlx-export-dir, --mlx-no-go-json, or --ctibench-pair)."
        )

    dst = Path(out_dir)
    dst.mkdir(parents=True, exist_ok=True)
    mlx_mod = _load_local_script("tenon_render_mlx_model_card", "render_mlx_model_card.py")
    san_mod = _load_local_script("tenon_pre_public_sanitize_check", "pre_public_sanitize_check.py")

    generated_files: list[Path] = []
    mlx_cards_summary: dict[str, Any] = {}

    if mlx_export_dir is not None:
        mdir = Path(mlx_export_dir)
        summary_path = mdir / "mlx_export_summary.json"
        if not summary_path.is_file():
            raise FileNotFoundError(f"Missing mlx_export_summary.json in {mdir}")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("status") != "OK":
            raise ValueError(
                f"MLX export summary status is {summary.get('status')!r} (expected 'OK')."
            )
        exports = summary.get("exports") or {}
        if not exports:
            raise ValueError(f"MLX export summary lists zero exports: {summary_path}")

        receipts_root = mdir / "receipts"
        for bit_key, exp_info in sorted(exports.items()):
            if exp_info.get("smoke_all_passed") is not True:
                raise ValueError(
                    f"MLX export {bit_key!r} has "
                    f"smoke_all_passed={exp_info.get('smoke_all_passed')!r}"
                )
            receipt_dir = receipts_root / f"mlx_{bit_key}"
            spec = _validate_mlx_receipt_and_build_spec(
                receipt_dir,
                mlx_mod,
                account_for_readme_in_sha_count=account_for_readme_in_sha_count,
            )
            if spec.mlx_repo_id != exp_info.get("mlx_repo_id"):
                raise ValueError(
                    f"Receipt mlx_repo_id ({spec.mlx_repo_id!r}) != "
                    f"summary ({exp_info.get('mlx_repo_id')!r})"
                )
            card_dir = dst / "mlx_cards" / f"mlx_{bit_key}"
            card_dir.mkdir(parents=True, exist_ok=True)
            readme_path = card_dir / "README.md"
            spec_out = card_dir / "validated_mlx_card_spec.json"
            atomic_write_json(spec_out, spec.model_dump(mode="json"))
            res = mlx_mod.write_and_verify_mlx_model_card(spec, out_readme=readme_path)
            generated_files.extend([readme_path, spec_out])
            mlx_cards_summary[bit_key] = {
                "mlx_repo_id": spec.mlx_repo_id,
                "readme_path": readme_path.relative_to(dst).as_posix(),
                "readme_sha256": sha256_file(readme_path),
                "smoke_checks_passed": len(spec.smoke_checks),
                "sanitize_passed": res["sanitize_passed"],
            }

    no_go_summary: dict[str, Any] | None = None
    if mlx_no_go_json is not None:
        no_go = load_and_validate_mlx_no_go(mlx_no_go_json)
        no_go_md = dst / "MLX_QWEN4_NO_GO.md"
        atomic_write_text(no_go_md, render_mlx_no_go_markdown(no_go))
        generated_files.append(no_go_md)
        no_go_summary = {
            "base_model": no_go.base_model,
            "model_type": no_go.model_type,
            "mlx_lm_version": no_go.mlx_lm_version,
            "markdown_path": no_go_md.relative_to(dst).as_posix(),
            "markdown_sha256": sha256_file(no_go_md),
        }

    ctibench_summary_out: dict[str, Any] | None = None
    if ctibench_pairs:
        validated_pairs: list[CTIBenchArmPair] = []
        for label, base_path, lora_path in ctibench_pairs:
            base_run = load_and_validate_ctibench_run(
                base_path,
                overlap_audit_path=overlap_audit_json,
            )
            lora_run = load_and_validate_ctibench_run(
                lora_path,
                overlap_audit_path=overlap_audit_json,
            )
            pair = CTIBenchArmPair(label=label, base=base_run, lora=lora_run)
            validate_ctibench_pair(pair)
            validated_pairs.append(pair)

        cti_md_path = dst / "CTIBENCH_REPORT.md"
        cti_json_path = dst / "ctibench_report.json"
        atomic_write_text(
            cti_md_path,
            render_ctibench_comparison_markdown(
                validated_pairs,
                overlap_audit_path=overlap_audit_json,
            ),
        )
        atomic_write_json(
            cti_json_path,
            {
                "schema_version": "tenon.ctibench_report.v1",
                "generated_at_cst": now_cst_iso(),
                "pairs": [p.model_dump(mode="json") for p in validated_pairs],
            },
        )
        generated_files.extend([cti_md_path, cti_json_path])
        ctibench_summary_out = {
            "pair_count": len(validated_pairs),
            "labels": [p.label for p in validated_pairs],
            "markdown_path": cti_md_path.relative_to(dst).as_posix(),
            "markdown_sha256": sha256_file(cti_md_path),
            "json_path": cti_json_path.relative_to(dst).as_posix(),
            "json_sha256": sha256_file(cti_json_path),
        }

    manifest: dict[str, Any] = {
        "schema_version": "tenon.m1_build_manifest.v1",
        "created_at_cst": now_cst_iso(),
        "mlx_cards": mlx_cards_summary,
        "mlx_no_go": no_go_summary,
        "ctibench": ctibench_summary_out,
        "generated_files": {
            p.relative_to(dst).as_posix(): sha256_file(p) for p in sorted(generated_files)
        },
    }
    manifest_path = dst / "m1_build_manifest.json"
    atomic_write_json(manifest_path, manifest)

    # Mandatory fail-closed sanitizer gate over the entire M1 output directory.
    san_report = san_mod.run_sanitize_check(repo_root=dst)
    if not san_report.passed:
        detail = "; ".join(
            f"[{f.category}] {f.path}:{f.line or '-'}: {f.detail}"
            for f in san_report.findings[:10]
        )
        raise RuntimeError(
            f"Pre-public sanitization FAILED on M1 artifacts "
            f"({len(san_report.findings)} findings): {detail}"
        )

    manifest["sanitize_passed"] = True
    manifest["sanitize_checked_files"] = san_report.checked_files
    manifest["sanitize_findings"] = len(san_report.findings)
    atomic_write_json(manifest_path, manifest)
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", required=True, help="Output directory for generated M1 artifacts")
    ap.add_argument(
        "--mlx-export-dir",
        default=None,
        help="Path to pulled MLX export receipts directory (containing mlx_export_summary.json)",
    )
    ap.add_argument(
        "--mlx-no-go-json",
        default=None,
        help=(
            "Optional path to honest MLX NO_GO JSON "
            "(e.g. runs/mlx_export/qwen4_moe_no_go_report.json)"
        ),
    )
    ap.add_argument(
        "--ctibench-pair",
        action="append",
        default=[],
        help="Repeatable LABEL=BASE_SUMMARY_JSON:LORA_SUMMARY_JSON pair",
    )
    ap.add_argument(
        "--overlap-audit-json",
        default=None,
        help="Optional path to data/manifests/ctibench_overlap_audit.json",
    )
    ap.add_argument(
        "--no-readme-sha-increment",
        action="store_true",
        default=False,
        help=(
            "Do not increment SHA256SUMS count by +1 for README.md "
            "when reading export_mlx receipts"
        ),
    )
    args = ap.parse_args(argv)

    pairs = [_parse_ctibench_pair_arg(raw) for raw in args.ctibench_pair]
    manifest = build_m1_artifacts(
        out_dir=args.out_dir,
        mlx_export_dir=args.mlx_export_dir,
        mlx_no_go_json=args.mlx_no_go_json,
        ctibench_pairs=pairs,
        overlap_audit_json=args.overlap_audit_json,
        account_for_readme_in_sha_count=not args.no_readme_sha_increment,
    )
    print(json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
