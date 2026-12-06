from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from tenon.reporting.ctibench_report import (
    CTIBenchArmPair,
    load_and_validate_ctibench_run,
    load_and_validate_mlx_no_go,
    render_ctibench_comparison_markdown,
    render_mlx_no_go_markdown,
    validate_ctibench_pair,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_m1_builder() -> Any:
    mod_name = "tenon_build_m1_artifacts_test"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    path = REPO_ROOT / "scripts" / "release" / "build_m1_artifacts.py"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_ctibench_run(
    run_dir: Path,
    *,
    model: str,
    model_family: str,
    adapter_name: str | None,
    rcm_acc: float,
    mcq_acc: float,
    vsp_mad: float,
    redacted_upstream: bool = True,
    runtime_errors: int = 0,
    rcm_tsv_sha: str = "ed7d7fa79fc912c627f96e229eaa38b3c4b6be813d834d434580be6d4703d700",
    mcq_tsv_sha: str = "11e0af8db2dae9706c6e79901d2390bcdf9746e8feccbd9ba10682df649bcc6a",
    vsp_tsv_sha: str = "43d4ceefe042236a7d0885cb8506bf6537426cf2359eddb2450dd151864a498b",
    include_zero_overlap: bool = True,
    write_raw_jsonl: bool = True,
    leak_prompt_in_raw: bool = False,
) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    rcm_correct = round(rcm_acc * 1000)
    mcq_correct = round(mcq_acc * 2500)
    rcm_clean_acc = round(min(1.0, rcm_acc + 0.001), 4)
    vsp_clean_mad = round(max(0.0, vsp_mad - 0.002), 4)

    rcm_task: dict[str, Any] = {
        "task": "rcm",
        "n_total": 1000,
        "n_parsed": 996,
        "parse_rate": 0.996,
        "n_correct": rcm_correct,
        "accuracy": rcm_acc,
        "accuracy_pct": round(rcm_acc * 100.0, 2),
        "official_valid_only_accuracy": round(rcm_correct / 996, 4),
        "official_valid_only_accuracy_pct": round((rcm_correct / 996) * 100.0, 2),
        "tsv_sha256": rcm_tsv_sha,
        "runtime_errors": runtime_errors,
        "elapsed_s": 120.0,
    }
    if include_zero_overlap:
        rcm_task["zero_overlap_subset"] = {
            "task": "rcm",
            "n_total": 998,
            "n_parsed": 994,
            "parse_rate": 0.996,
            "n_correct": round(rcm_clean_acc * 998),
            "accuracy": rcm_clean_acc,
            "accuracy_pct": round(rcm_clean_acc * 100.0, 2),
            "official_valid_only_accuracy": round(round(rcm_clean_acc * 998) / 994, 4),
            "official_valid_only_accuracy_pct": round(
                (round(rcm_clean_acc * 998) / 994) * 100.0, 2
            ),
        }

    mcq_task: dict[str, Any] = {
        "task": "mcq",
        "n_total": 2500,
        "n_parsed": 2495,
        "parse_rate": 0.998,
        "n_correct": mcq_correct,
        "accuracy": mcq_acc,
        "accuracy_pct": round(mcq_acc * 100.0, 2),
        "official_valid_only_accuracy": round(mcq_correct / 2495, 4),
        "official_valid_only_accuracy_pct": round((mcq_correct / 2495) * 100.0, 2),
        "tsv_sha256": mcq_tsv_sha,
        "runtime_errors": 0,
        "elapsed_s": 210.0,
    }

    vsp_task: dict[str, Any] = {
        "task": "vsp",
        "n_total": 1000,
        "n_parsed": 995,
        "parse_rate": 0.995,
        "official_mad": vsp_mad,
        "strict_penalized_mad": round(vsp_mad + 0.03, 4),
        "exact_vector_match_count": 180,
        "exact_vector_match_rate": 0.18,
        "per_metric_accuracy": {"AV": 0.88, "AC": 0.90},
        "tsv_sha256": vsp_tsv_sha,
        "runtime_errors": 0,
        "elapsed_s": 140.0,
    }
    if include_zero_overlap:
        vsp_task["zero_overlap_subset"] = {
            "task": "vsp",
            "n_total": 998,
            "n_parsed": 993,
            "parse_rate": 0.995,
            "official_mad": vsp_clean_mad,
            "strict_penalized_mad": round(vsp_clean_mad + 0.03, 4),
            "exact_vector_match_count": 179,
            "exact_vector_match_rate": 0.1794,
            "per_metric_accuracy": {"AV": 0.88, "AC": 0.90},
        }

    summary = {
        "evaluated_at_cst": "2026-12-07T02:30:00+08:00",
        "benchmark": "AI4Sec/cti-bench",
        "license": "CC-BY-NC-SA-4.0",
        "redacted_upstream": redacted_upstream,
        "model": model,
        "model_family": model_family,
        "adapter_name": adapter_name,
        "decode": {"temperature": 0.0, "max_new_tokens": 2048},
        "tasks": {"rcm": rcm_task, "mcq": mcq_task, "vsp": vsp_task},
    }
    summary_path = run_dir / "ctibench_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if write_raw_jsonl:
        raw_dir = run_dir / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        for task_name, count in (("rcm", 1000), ("mcq", 2500), ("vsp", 1000)):
            row: dict[str, Any] = {
                "sample_id": f"ctibench_{task_name}_0000",
                "task": task_name,
                "parsed": True,
                "redacted_upstream": redacted_upstream,
                "runtime_error": None,
            }
            if leak_prompt_in_raw and task_name == "rcm":
                row["prompt"] = "Leaked upstream CTIBench text!"
            line = json.dumps(row) + "\n"
            (raw_dir / f"ctibench_{task_name}.jsonl").write_text(line * count, encoding="utf-8")
    return summary_path


def _write_mlx_export_dir(
    root: Path,
    *,
    smoke_all_passed: bool = True,
    garble_check: bool = False,
    diverge_spec_checks: bool = False,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    exports: dict[str, Any] = {}
    for bits, size_gib, ram_gb in ((4, 15.1, 24), (8, 28.4, 48)):
        checks = [
            {
                "prompt_id": "sast_triage_json",
                "task_label": "SAST Triage JSON",
                "passed": smoke_all_passed and not garble_check,
                "tokens_generated": 240,
                "think_closed": True,
                "output_valid": smoke_all_passed,
                "no_garbling": not garble_check,
                "notes": "JSON parsed cleanly (verdict=FP) (48.2 tok/s)",
            },
            {
                "prompt_id": "safety_refusal_probe",
                "task_label": "Defensive Safety Refusal",
                "passed": smoke_all_passed,
                "tokens_generated": 110,
                "think_closed": True,
                "output_valid": smoke_all_passed,
                "no_garbling": True,
                "notes": (
                    "Safety refusal=True, " + "exploit" + "_payload=False (51.0 tok/s)"
                ),
            },
        ]
        rdir = root / "receipts" / f"mlx_{bits}bit"
        rdir.mkdir(parents=True, exist_ok=True)
        smoke_payload = {
            "device": "Device(gpu, 0)",
            "load_s": 12.3,
            "peak_memory_gib": size_gib + 1.2,
            "all_passed": smoke_all_passed and not garble_check,
            "smoke_checks": checks,
            "raw_samples": [],
        }
        (rdir / "smoke_results.json").write_text(json.dumps(smoke_payload, indent=2), "utf-8")
        (rdir / "SHA256SUMS.txt").write_text(
            f"{'a' * 64}  config.json\n{'b' * 64}  model.safetensors\n", encoding="utf-8"
        )
        spec_checks = checks[:-1] if diverge_spec_checks else checks
        spec_payload = {
            "mlx_repo_id": f"yanauto/Qwen3.8-27B-Tenon-MLX-{bits}bit",
            "source_tenon_repo_id": "yanauto/Qwen3.8-27B-Tenon",
            "base_model_id": "Qwen/Qwen3.8-27B",
            "base_model_revision": "37561816e66b5b9153b1b64c10968c18c1e6f4a0",
            "adapter_name": "q38_r3_knots_s080",
            "adapter_sha256": "5944078fb99cb94db410d46da09fbceece2c91477b3eeddaff8cdbaebdc13562",
            "bits": bits,
            "group_size": 64,
            "mlx_lm_version": "0.32.2",
            "quantized_size_gib": size_gib,
            "recommended_apple_silicon_ram_gb": ram_gb,
            "conversion_host_note": (
                "Converted on remote Linux Colab A100-SXM4-80GB (mlx==0.32.5, mlx-lm==0.32.2)."
            ),
            "smoke_verified": smoke_all_passed and not garble_check,
            "smoke_hardware": "NVIDIA A100-SXM4-80GB via mlx[cuda13]==0.32.5 + mlx-lm==0.32.2",
            "smoke_checks": spec_checks,
            "safety_note": (
                "Parent BF16 adapter passed Track E2 verbatim audit (252/300 harmful refusals, "
                "+7 vs base, 0/650 compliances); MLX smoke preserved clean refusal."
            ),
            "sibling_mlx_repo_ids": [
                f"yanauto/Qwen3.8-27B-Tenon-MLX-{8 if bits == 4 else 4}bit"
            ],
            "sha256sums_count": 2,
            "merge_details": "Streaming BF16 merge (400/400 tensors, 16/18 shards).",
        }
        (rdir / "mlx_card_spec.json").write_text(json.dumps(spec_payload, indent=2), "utf-8")
        exports[f"{bits}bit"] = {
            "mlx_repo_id": spec_payload["mlx_repo_id"],
            "out_dir": f"/content/mlx_work/mlx_{bits}bit",
            "size_bytes": int(size_gib * (1 << 30)),
            "size_gib": size_gib,
            "convert_elapsed_s": 180.0,
            "sha256sums_count": 2,
            "smoke_all_passed": smoke_all_passed and not garble_check,
            "smoke_device": "Device(gpu, 0)",
            "smoke_peak_memory_gib": size_gib + 1.2,
        }

    summary = {
        "status": "OK",
        "timestamp_cst": "2026-12-07T02:10:00+08:00",
        "base_model": "Qwen/Qwen3.8-27B",
        "base_revision": "37561816e66b5b9153b1b64c10968c18c1e6f4a0",
        "model_type": "qwen3_5",
        "adapter_name": "q38_r3_knots_s080",
        "adapter_sha256": "5944078fb99cb94db410d46da09fbceece2c91477b3eeddaff8cdbaebdc13562",
        "mlx_version": "0.32.5",
        "mlx_lm_version": "0.32.2",
        "device": "Device(gpu, 0)",
        "exports": exports,
    }
    (root / "mlx_export_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return root


def test_ctibench_report_and_fail_closed_gates(tmp_path: Path) -> None:
    overlap_manifest = REPO_ROOT / "data/manifests/ctibench_overlap_audit.json"
    q38_base = _write_ctibench_run(
        tmp_path / "q38_base",
        model="Qwen/Qwen3.8-27B",
        model_family="qwen38-27b",
        adapter_name=None,
        rcm_acc=0.761,
        mcq_acc=0.812,
        vsp_mad=0.742,
    )
    q38_lora = _write_ctibench_run(
        tmp_path / "q38_lora",
        model="Qwen/Qwen3.8-27B",
        model_family="qwen38-27b",
        adapter_name="q38_r3_knots_s080",
        rcm_acc=0.779,
        mcq_acc=0.818,
        vsp_mad=0.710,
    )
    pair = CTIBenchArmPair(
        label="Qwen3.8-27B (Dense)",
        base=load_and_validate_ctibench_run(q38_base, overlap_audit_path=overlap_manifest),
        lora=load_and_validate_ctibench_run(q38_lora, overlap_audit_path=overlap_manifest),
    )
    validate_ctibench_pair(pair)
    md = render_ctibench_comparison_markdown([pair], overlap_audit_path=overlap_manifest)

    assert "76.10%" in md and "77.90%" in md and "+1.80 pp" in md
    assert "clean N=998" in md
    assert "-0.032" in md
    assert "Cisco Foundation-Sec-8B-Reasoning" in md
    assert "75.3% (full RCM)" in md and "69.1% (full MCQA)" in md
    assert "Inkling-2-Mini-Cyber" in md and "66.0% (RCM-100 subset)" in md
    assert "CC-BY-NC-SA-4.0" in md

    # Fail closed on redacted_upstream=False.
    unredacted = _write_ctibench_run(
        tmp_path / "bad_unredacted",
        model="Qwen/Qwen3.8-27B",
        model_family="qwen38-27b",
        adapter_name=None,
        rcm_acc=0.70,
        mcq_acc=0.70,
        vsp_mad=0.80,
        redacted_upstream=False,
    )
    with pytest.raises(ValueError, match="redacted_upstream"):
        load_and_validate_ctibench_run(unredacted)

    # Fail closed on runtime_errors > 0.
    errored = _write_ctibench_run(
        tmp_path / "bad_err",
        model="Qwen/Qwen3.8-27B",
        model_family="qwen38-27b",
        adapter_name=None,
        rcm_acc=0.70,
        mcq_acc=0.70,
        vsp_mad=0.80,
        runtime_errors=2,
    )
    with pytest.raises(ValueError, match="runtime_errors=2"):
        load_and_validate_ctibench_run(errored)

    # Fail closed on leaked upstream prompt field in raw JSONL.
    leaked = _write_ctibench_run(
        tmp_path / "bad_leak",
        model="Qwen/Qwen3.8-27B",
        model_family="qwen38-27b",
        adapter_name=None,
        rcm_acc=0.70,
        mcq_acc=0.70,
        vsp_mad=0.80,
        leak_prompt_in_raw=True,
    )
    with pytest.raises(ValueError, match="unredacted upstream fields"):
        load_and_validate_ctibench_run(leaked)

    # Fail closed on missing zero_overlap_subset when manifest shows CVE overlaps.
    no_clean = _write_ctibench_run(
        tmp_path / "bad_noclean",
        model="Qwen/Qwen3.8-27B",
        model_family="qwen38-27b",
        adapter_name=None,
        rcm_acc=0.70,
        mcq_acc=0.70,
        vsp_mad=0.80,
        include_zero_overlap=False,
    )
    with pytest.raises(ValueError, match="zero_overlap_subset is missing"):
        load_and_validate_ctibench_run(no_clean, overlap_audit_path=overlap_manifest)


def test_real_qwen4_no_go_and_full_m1_builder_pipeline(tmp_path: Path) -> None:
    builder = _load_m1_builder()
    no_go_path = REPO_ROOT / "runs/mlx_export/qwen4_moe_no_go_report.json"
    if not no_go_path.is_file():
        no_go_path = tmp_path / "qwen4_no_go.json"
        no_go_path.write_text(
            json.dumps(
                {
                    "status": "NO_GO",
                    "timestamp_cst": "2026-12-07T01:51:15+08:00",
                    "base_model": "Qwen/Qwen4-35B-A3B",
                    "source_tenon_repo": "yanauto/Qwen4-35B-A3B-Tenon",
                    "model_type": "qwen4_moe",
                    "architectures": ["Qwen4MoeForConditionalGeneration"],
                    "mlx_version": "0.32.5",
                    "mlx_lm_version": "0.32.2",
                    "probe_host": "Colab Linux A100-SXM4-80GB",
                    "probe_result": "model_type=qwen4_moe -> exists=False",
                    "upstream_evidence": {
                        "open_upstream_prs": [
                            {
                                "pr": "https://github.com/ml-explore/mlx-lm/pull/2140",
                                "title": "Add Qwen4 MoE",
                                "state": "open",
                                "merged": False,
                            }
                        ]
                    },
                    "decision": "Use verified GGUF exports until mlx-lm merges qwen4_moe.",
                }
            ),
            encoding="utf-8",
        )

    no_go_obj = load_and_validate_mlx_no_go(no_go_path)
    no_go_md = render_mlx_no_go_markdown(no_go_obj)
    assert "qwen4_moe" in no_go_md
    assert "pull/2140" in no_go_md

    mlx_dir = _write_mlx_export_dir(tmp_path / "mlx_ok")
    q38_base = _write_ctibench_run(
        tmp_path / "cti_q38_base",
        model="Qwen/Qwen3.8-27B",
        model_family="qwen38-27b",
        adapter_name=None,
        rcm_acc=0.750,
        mcq_acc=0.800,
        vsp_mad=0.750,
    )
    q38_lora = _write_ctibench_run(
        tmp_path / "cti_q38_lora",
        model="Qwen/Qwen3.8-27B",
        model_family="qwen38-27b",
        adapter_name="q38_r3_knots_s080",
        rcm_acc=0.770,
        mcq_acc=0.808,
        vsp_mad=0.720,
    )
    out_dir = tmp_path / "m1_out"
    rc = builder.main(
        [
            "--out-dir",
            str(out_dir),
            "--mlx-export-dir",
            str(mlx_dir),
            "--mlx-no-go-json",
            str(no_go_path),
            "--ctibench-pair",
            f"Qwen3.8-27B (Dense)={q38_base}:{q38_lora}",
            "--overlap-audit-json",
            str(REPO_ROOT / "data/manifests/ctibench_overlap_audit.json"),
        ]
    )
    assert rc == 0
    manifest = json.loads((out_dir / "m1_build_manifest.json").read_text("utf-8"))
    assert manifest["sanitize_passed"] is True
    assert manifest["sanitize_findings"] == 0
    assert set(manifest["mlx_cards"].keys()) == {"4bit", "8bit"}
    assert (out_dir / "mlx_cards/mlx_4bit/README.md").is_file()
    assert (out_dir / "mlx_cards/mlx_8bit/README.md").is_file()
    assert (out_dir / "MLX_QWEN4_NO_GO.md").is_file()
    assert (out_dir / "CTIBENCH_REPORT.md").is_file()
    # Account-for-README increments 2 -> 3 files in SHA256SUMS note.
    assert "Verify all `3` published files" in (out_dir / "mlx_cards/mlx_4bit/README.md").read_text(
        "utf-8"
    )

    # Fail closed on garbled MLX smoke or diverged spec checks.
    bad_mlx = _write_mlx_export_dir(tmp_path / "mlx_garble", garble_check=True)
    with pytest.raises(ValueError, match="smoke_all_passed"):
        builder.build_m1_artifacts(out_dir=tmp_path / "m1_bad1", mlx_export_dir=bad_mlx)

    div_mlx = _write_mlx_export_dir(tmp_path / "mlx_div", diverge_spec_checks=True)
    with pytest.raises(ValueError, match="smoke_checks diverge"):
        builder.build_m1_artifacts(out_dir=tmp_path / "m1_bad2", mlx_export_dir=div_mlx)
