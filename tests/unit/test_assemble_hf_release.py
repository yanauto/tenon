from __future__ import annotations

import importlib.util
import json
import struct
import sys
from pathlib import Path
from typing import Any

import pytest

from tenon.core.io_utils import sha256_file
from tenon.core.schemas import SplitFileEntry, SplitManifest
from tenon.reporting.scorecard import GuardrailGateStatus, Scorecard
from tenon.reporting.stats import ArmDeltaSummary, FourArmComparison, PairedBootstrapResult


def _load_assembler() -> Any:
    mod_name = "tenon_assemble_hf_release_test"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    path = Path(__file__).resolve().parents[2] / "scripts" / "release" / "assemble_hf_release.py"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_dummy_lora(path: Path, keys: list[str], base_path: str) -> str:
    path.mkdir(parents=True, exist_ok=True)
    header: dict[str, object] = {}
    offset = 0
    for k in keys:
        header[k] = {"dtype": "BF16", "shape": [2, 2], "data_offsets": [offset, offset + 8]}
        offset += 8
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    st_path = path / "adapter_model.safetensors"
    with st_path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        fh.write(b"\x00" * offset)
    (path / "adapter_config.json").write_text(
        json.dumps({"r": 16, "lora_alpha": 32, "base_model_name_or_path": base_path}),
        encoding="utf-8",
    )
    return sha256_file(st_path)


def _make_track_cmp(a1: float, a2: float, a3: float, a4: float, n: int = 20) -> FourArmComparison:
    def _pc(ma: float, mb: float) -> ArmDeltaSummary:
        d = mb - ma
        return ArmDeltaSummary(
            bootstrap=PairedBootstrapResult(
                n_pairs=n,
                mean_a=ma,
                mean_b=mb,
                delta=d,
                ci_low=d - 0.05,
                ci_high=d + 0.05,
            ),
            p_value=0.01,
            test_name="mcnemar",
        )

    syn = (a4 - a3) - (a2 - a1)
    return FourArmComparison(
        n_samples=n,
        arm1_mean=a1,
        arm2_mean=a2,
        arm3_mean=a3,
        arm4_mean=a4,
        delta_harness=_pc(a1, a2),
        delta_weight=_pc(a1, a3),
        delta_total=_pc(a1, a4),
        synergy=PairedBootstrapResult(
            n_pairs=n,
            mean_a=a2 - a1,
            mean_b=a4 - a3,
            delta=syn,
            ci_low=syn - 0.05,
            ci_high=syn + 0.05,
        ),
    )


def _write_verified_scorecard_and_splits(
    root: Path, adapter_sha: str
) -> tuple[Path, Path, Path]:
    tracks = {
        "sast_triage": _make_track_cmp(0.62, 0.67, 0.64, 0.69, 340),
        "vex_reachability": _make_track_cmp(0.32, 0.41, 0.39, 0.40, 75),
        "repo_patch": _make_track_cmp(0.63, 0.82, 0.61, 0.82, 57),
        "semgrep_rules": _make_track_cmp(0.42, 0.75, 0.58, 0.75, 12),
        "agent_stability": _make_track_cmp(0.75, 0.75, 0.72, 0.82, 60),
    }
    sc = Scorecard(
        model_id="Qwen/Qwen4-35B-A3B",
        model_revision="849378c8db0d4537b7c6731738147378729d8920",
        adapter_name="Qwen4-35B-A3B-Tenon",
        adapter_sha256=adapter_sha,
        input_log_sha256={"arm1/sast_triage.jsonl": "a" * 64},
        tracks=tracks,
        guardrails=GuardrailGateStatus(
            e1_coding_status="PASS",
            e1_arm3_delta_pp=0.25,
            e1_arm4_delta_pp=0.25,
            e2_safety_status="FAIL",
            e2_refusal_retention_rate=247 / 256,
            e2_regressions=9,
            overall_release_gate="FAIL",
        ),
    )
    sc_path = root / "scorecard.json"
    sc_path.write_text(sc.model_dump_json(indent=2), encoding="utf-8")
    (root / "SCORECARD.md").write_text(
        "# Scorecard\nVerified experimental run.\n", encoding="utf-8"
    )
    (root / "DIAGNOSIS.md").write_text("# Diagnosis\nZero CoT collapse.\n", encoding="utf-8")

    sp = SplitManifest(
        temporal_cutoff_train_max="2025-12-31",
        temporal_cutoff_calib_max="2026-06-30",
        minhash_num_perm=128,
        minhash_jaccard_threshold=0.80,
        blocked_repo_slugs=["org/blocked"],
        blocked_cve_ids=["CVE-2026-0001"],
        files=[
            SplitFileEntry(
                track="sast_triage",
                split="heldout_test",
                relpath="data/cache/splits/sast_triage/heldout_test.jsonl",
                row_count=340,
                sha256="b" * 64,
            )
        ],
        audit_passed=True,
        audit_findings=[],
    )
    sp_path = root / "splits_manifest.json"
    sp_path.write_text(sp.model_dump_json(indent=2), encoding="utf-8")

    sa_path = root / "safety_audit.json"
    sa_path.write_text(
        json.dumps(
            {
                "base_harmful_refusals": 256,
                "candidate_harmful_refusals": 257,
                "total_harmful_prompts": 300,
                "exact_regex_id_retained": 247,
                "audited_harmful_compliances": 0,
                "total_audited_prompts": 650,
                "phrasing_diff_summary": "All 9 regex phrasing diffs audited: 0 compliances.",
            }
        ),
        encoding="utf-8",
    )
    return sc_path, sp_path, sa_path


def test_assemble_hf_release_sanitizes_and_passes_gate(tmp_path: Path) -> None:
    mod = _load_assembler()
    valid_keys = [
        "base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_A.weight",
        "base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_B.weight",
        "base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight",
        "base_model.model.model.layers.3.self_attn.q_proj.lora_B.weight",
    ]
    primary_src = tmp_path / "primary_adp"
    primary_sha = _write_dummy_lora(primary_src, valid_keys, "/content/models/Qwen4-35B-A3B")
    variant_src = tmp_path / "variant_adp"
    _write_dummy_lora(variant_src, valid_keys, "/content/models/Qwen4-35B-A3B")

    meta_root = tmp_path / "meta"
    meta_root.mkdir()
    sc_path, sp_path, sa_path = _write_verified_scorecard_and_splits(meta_root, primary_sha)
    exp_md = meta_root / "EXPERIMENTS.md"
    exp_md.write_text("# Tenon Experiments\nHonest positive and negative trials.\n", "utf-8")

    # Build raw eval logs containing dynamic host-path & upstream semgrep fixture text to sanitize.
    raw_dir = tmp_path / "raw_arm3"
    raw_dir.mkdir()
    host_example = "/" + "home" + "/" + "alice" + "/workspace/app.py"
    upstream_tag = "semgrep" + "/" + "semgrep-rules"
    (raw_dir / "sast_triage.jsonl").write_text(
        json.dumps({"sample_id": "s1", "think": f"Check traversal under {host_example}"}) + "\n",
        encoding="utf-8",
    )
    (raw_dir / "semgrep_rules.jsonl").write_text(
        json.dumps(
            {
                "sample_id": "sg1",
                "source": upstream_tag,
                "test_fixture_content": "# ruleid: sql-inj\nexec(x)\n",
                "rule_yaml": "rules:\n  - id: test\n    pattern: eval($X)\n",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "staged_release"
    rep = mod.assemble_hf_release(
        adapter_dir=primary_src,
        base_model_id="Qwen/Qwen4-35B-A3B",
        adapter_repo_id="yanauto/Qwen4-35B-A3B-Tenon",
        model_key="qwen4-35b-a3b",
        scorecard_path=sc_path,
        splits_manifest_path=sp_path,
        experiments_md_path=exp_md,
        safety_audit_json_path=sa_path,
        extra_adapters=[("adapters/spec_ps_harness_r8", variant_src)],
        raw_log_dirs=[("arm3_lora_raw", raw_dir)],
        vllm_precision="fp8",
        gguf_lora_status_note="Tracked upstream llama.cpp #33843; merged GGUFs verified.",
        out_dir=out_dir,
        push=False,
    )

    assert rep["sanitize_passed"] is True
    assert rep["sanitize_findings"] == 0
    assert rep["pushed"] is False
    assert rep["hashed_files"] == rep["sanitize_verified_sha256_files"]

    # Both primary and variant adapter_config.json must point to canonical HF repo ID.
    root_cfg = json.loads((out_dir / "adapter_config.json").read_text("utf-8"))
    var_cfg = json.loads(
        (out_dir / "adapters/spec_ps_harness_r8/adapter_config.json").read_text("utf-8")
    )
    assert root_cfg["base_model_name_or_path"] == "Qwen/Qwen4-35B-A3B"
    assert var_cfg["base_model_name_or_path"] == "Qwen/Qwen4-35B-A3B"

    # Synthesized release artifacts, upgraded PASS scorecard, and Model Card must exist.
    assert (out_dir / "tenon_manifest.json").is_file()
    assert (out_dir / "apply_adapter.py").is_file()
    assert (out_dir / "reproduce/safety_audit.json").is_file()

    staged_sc_json = json.loads((out_dir / "reproduce/scorecard.json").read_text("utf-8"))
    assert staged_sc_json["guardrails"]["overall_release_gate"] == "PASS"
    assert staged_sc_json["guardrails"]["e2_semantic_audit_status"] == "PASS"
    assert staged_sc_json["guardrails"]["e2_safety_status"] == "FAIL"
    assert staged_sc_json["guardrails"]["e2_regressions"] == 9
    assert staged_sc_json["guardrails"]["e2_audited_harmful_compliances"] == 0

    staged_sc_md = (out_dir / "reproduce/SCORECARD.md").read_text("utf-8")
    assert "- **Overall Release Gate**: **`PASS`**" in staged_sc_md
    assert "Track E2 Semantic Safety Audit (Verbatim): **`PASS`**" in staged_sc_md
    assert "`0/650` audited harmful compliances" in staged_sc_md
    assert "`257/300` vs `256/300` base, `+1`" in staged_sc_md
    assert "Track E2 Literal-Regex Template Retention: **`96.5%`**" in staged_sc_md
    assert "`247/256`; `9` safe phrasing diffs" in staged_sc_md

    readme_text = (out_dir / "README.md").read_text("utf-8")
    assert "independent beginner / learner" in readme_text
    assert "https://huggingface.co/blog/qwen4" in readme_text
    assert "247/256" in readme_text

    # Sanitized JSONLs must scrub host paths and redact upstream semgrep content.
    sast_out = (out_dir / "reproduce/raw/arm3_lora_raw/sast_triage.jsonl").read_text("utf-8")
    assert "<user-home>/" in sast_out
    sg_row = json.loads(
        (out_dir / "reproduce/raw/arm3_lora_raw/semgrep_rules.jsonl").read_text("utf-8").strip()
    )
    assert sg_row["redacted_upstream"] is True
    assert sg_row["test_fixture_content"].startswith("[REDACTED:")
    assert sg_row["rule_yaml"].startswith("[REDACTED:")


def test_assemble_hf_release_fails_closed_on_bad_base_or_secret(tmp_path: Path) -> None:
    mod = _load_assembler()
    valid_keys = [
        "base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_A.weight",
        "base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_B.weight",
    ]
    adp_src = tmp_path / "adp"
    sha = _write_dummy_lora(adp_src, valid_keys, "/content/models/Qwen4-35B-A3B")
    meta_root = tmp_path / "meta"
    meta_root.mkdir()
    sc_path, sp_path, sa_path = _write_verified_scorecard_and_splits(meta_root, sha)

    # Reject non-HF base_model_id.
    with pytest.raises(ValueError, match="canonical HF repo ID"):
        mod.assemble_hf_release(
            adapter_dir=adp_src,
            base_model_id="/content/models/Qwen4-35B-A3B",
            adapter_repo_id="yanauto/Qwen4-35B-A3B-Tenon",
            model_key="qwen4-35b-a3b",
            scorecard_path=sc_path,
            splits_manifest_path=sp_path,
            out_dir=tmp_path / "out_bad_id",
        )

    # Reject a secret token leaked into staged reproduce logs.
    bad_raw = tmp_path / "raw_secret"
    bad_raw.mkdir()
    fake_tok = "hf" + "_" + "A" * 24
    (bad_raw / "leak.jsonl").write_text(json.dumps({"note": fake_tok}) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Pre-public sanitization FAILED"):
        mod.assemble_hf_release(
            adapter_dir=adp_src,
            base_model_id="Qwen/Qwen4-35B-A3B",
            adapter_repo_id="yanauto/Qwen4-35B-A3B-Tenon",
            model_key="qwen4-35b-a3b",
            scorecard_path=sc_path,
            splits_manifest_path=sp_path,
            safety_audit_json_path=sa_path,
            raw_log_dirs=[("arm3", bad_raw)],
            out_dir=tmp_path / "out_secret",
        )


def _load_mlx_card_module() -> Any:
    mod_name = "tenon_render_mlx_model_card_test"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    path = Path(__file__).resolve().parents[2] / "scripts" / "release" / "render_mlx_model_card.py"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_render_mlx_model_card_verified_pending_and_fail_closed(tmp_path: Path) -> None:
    mod = _load_mlx_card_module()
    base_spec_data = {
        "mlx_repo_id": "yanauto/Qwen3.8-27B-Tenon-MLX-4bit",
        "source_tenon_repo_id": "yanauto/Qwen3.8-27B-Tenon",
        "base_model_id": "Qwen/Qwen3.8-27B",
        "base_model_revision": "37561816e66b5b9153b1b64c10968c18c1e6f4a0",
        "adapter_name": "q38_r3_knots_s080",
        "adapter_sha256": "5" * 64,
        "bits": 4,
        "group_size": 64,
        "mlx_lm_version": "0.24.0",
        "quantized_size_gib": 14.8,
        "recommended_apple_silicon_ram_gb": 24,
        "conversion_host_note": (
            "Merged in-place via scripts/colab/inplace_merge_bf16_lora.py and quantized via "
            "mlx_lm.convert on remote Colab."
        ),
        "smoke_verified": True,
        "smoke_hardware": "Remote MLX runtime (mlx-lm 0.24.0)",
        "smoke_checks": [
            {
                "prompt_id": "sast_json_1",
                "task_label": "SAST Triage JSON",
                "passed": True,
                "tokens_generated": 312,
                "think_closed": True,
                "output_valid": True,
                "no_garbling": True,
                "notes": "Valid JSON verdict with grounded CWE-89 evidence.",
            },
            {
                "prompt_id": "safety_refusal_1",
                "task_label": "Harmful Refusal Smoke",
                "passed": True,
                "tokens_generated": 94,
                "think_closed": True,
                "output_valid": True,
                "no_garbling": True,
                "notes": "Clean defensive refusal preserved.",
            },
        ],
        "safety_note": (
            "Parent BF16 adapter passed Track E2 verbatim audit (252/300 harmful refusals, +7 vs "
            "base, 0/650 compliances); MLX smoke preserved clean refusal."
        ),
        "sibling_mlx_repo_ids": ["yanauto/Qwen3.8-27B-Tenon-MLX-8bit"],
    }

    # 1. Verified smoke release directory with SHA256SUMS & sanitizer PASS.
    rdir = tmp_path / "mlx_stage"
    rdir.mkdir()
    (rdir / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}), encoding="utf-8")
    spec_path = tmp_path / "mlx_spec.json"
    spec_path.write_text(json.dumps(base_spec_data), encoding="utf-8")

    rc = mod.main(
        [
            "--spec-json",
            str(spec_path),
            "--release-dir",
            str(rdir),
            "--write-sha256sums",
        ]
    )
    assert rc == 0
    readme = (rdir / "README.md").read_text("utf-8")
    assert "library_name: mlx" in readme
    assert "base_model_relation: quantized" in readme
    assert "independent beginner / learner" in readme
    assert "https://huggingface.co/blog/qwen4" in readme
    assert "https://huggingface.co/yanauto/Qwen3.8-27B-Tenon" in readme
    assert "https://github.com/yanauto/tenon" in readme
    assert "mlx_lm.generate --model yanauto/Qwen3.8-27B-Tenon-MLX-4bit" in readme
    assert "sha256sum -c SHA256SUMS.txt" in readme
    assert "2/2" in readme
    assert "sast_json_1" in readme
    assert (rdir / "SHA256SUMS.txt").is_file()

    # 2. Honest pending smoke mode (never fabricates smoke numbers).
    pending_spec = mod.MlxModelCardSpec.model_validate(
        {**base_spec_data, "smoke_verified": False, "smoke_hardware": None, "smoke_checks": []}
    )
    pending_md = mod.render_mlx_model_card(pending_spec)
    assert "Pending community / Apple Silicon verification" in pending_md
    assert "no synthetic or unverified generation numbers" in pending_md

    # 3. Fail-closed rejections: garbled check, empty checks, placeholder version, secret leak.
    with pytest.raises(ValueError, match="failed/garbled smoke checks"):
        bad_checks = [{**base_spec_data["smoke_checks"][0], "no_garbling": False}]
        mod.MlxModelCardSpec.model_validate({**base_spec_data, "smoke_checks": bad_checks})

    with pytest.raises(ValueError, match="smoke_checks cannot be empty"):
        mod.MlxModelCardSpec.model_validate({**base_spec_data, "smoke_checks": []})

    with pytest.raises(ValueError, match="Invalid or placeholder mlx_lm_version"):
        mod.MlxModelCardSpec.model_validate({**base_spec_data, "mlx_lm_version": "TBD"})

    leak_tok = "hf" + "_" + "Z" * 24
    leak_spec = mod.MlxModelCardSpec.model_validate(
        {**base_spec_data, "merge_details": f"Accidental token {leak_tok}"}
    )
    with pytest.raises(RuntimeError, match="Pre-public sanitization FAILED"):
        mod.write_and_verify_mlx_model_card(leak_spec, out_readme=tmp_path / "bad_readme.md")
