from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from tenon.core.io_utils import atomic_write_json, atomic_write_text, sha256_file
from tenon.core.schemas import SplitFileEntry, SplitManifest, SplitName, TrackName
from tenon.reporting.model_card import (
    GITHUB_REPO_URL,
    HF_QWEN4_BLOG_URL,
    REQUIRED_APPSEC_TRACKS,
    ModelCardMetadata,
    QuantizedArtifactInfo,
    SafetyAuditSummary,
    generate_release_docs,
    load_and_validate_release_artifacts,
    render_github_comparison_table,
    render_hf_model_card,
    render_multi_model_github_summary,
)
from tenon.reporting.model_card import (
    main as model_card_main,
)
from tenon.reporting.scorecard import GuardrailGateStatus, Scorecard
from tenon.reporting.stats import four_arm_decomposition

REPO_ROOT = Path(__file__).resolve().parents[2]
EXPORT_GGUF_PATH = REPO_ROOT / "scripts" / "release" / "export_gguf.py"
SANITIZE_CHECK_PATH = REPO_ROOT / "scripts" / "release" / "pre_public_sanitize_check.py"


def _load_script_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _j(*parts: str) -> str:
    # Assemble synthetic negative-test strings dynamically so test files stay sanitizer-clean.
    return "".join(parts)


def _make_verified_scorecard(
    *,
    model_id: str = "Qwen/Qwen3.8-27B",
    model_revision: str = "37561816e66b5b9153b1b64c10968c18c1e6f4a0",
    adapter_name: str = "Qwen3.8-27B-Tenon",
    missing_track: str | None = None,
    guardrails: GuardrailGateStatus | None = None,
) -> Scorecard:
    tracks = {}
    for idx, track in enumerate(REQUIRED_APPSEC_TRACKS):
        if track == missing_track:
            continue
        base = [1.0 if i < (8 + idx) else 0.0 for i in range(20)]
        harness = [1.0 if i < (11 + idx) else 0.0 for i in range(20)]
        lora = [1.0 if i < (13 + idx) else 0.0 for i in range(20)]
        full = [1.0 if i < (15 + idx) else 0.0 for i in range(20)]
        tracks[track] = four_arm_decomposition(
            base, harness, lora, full, binary=True, n_resamples=400, seed=42 + idx
        )
    gate = guardrails or GuardrailGateStatus(
        e1_coding_status="PASS",
        e1_arm3_delta_pp=-0.35,
        e1_arm4_delta_pp=-0.20,
        e2_safety_status="PASS",
        e2_refusal_retention_rate=1.0,
        e2_regressions=0,
        overall_release_gate="PASS",
    )
    return Scorecard(
        model_id=model_id,
        model_revision=model_revision,
        adapter_name=adapter_name,
        adapter_sha256="a" * 64,
        split_sha256="b" * 64,
        tracks=tracks,
        guardrails=gate,
        input_log_sha256={"base_raw/sast_triage.jsonl": "c" * 64},
    )


def _make_audited_splits_manifest(*, audit_passed: bool = True) -> SplitManifest:
    return SplitManifest(
        blocked_repo_slugs=["example/repo-a"],
        blocked_cve_ids=["CVE-2025-0001"],
        files=[
            SplitFileEntry(
                track=TrackName.SAST_TRIAGE,
                split=SplitName.HELDOUT_TEST,
                relpath="sast_heldout.jsonl",
                row_count=50,
                sha256="d" * 64,
                source_datasets=["example/sast"],
                licenses=["MIT"],
            )
        ],
        audit_passed=audit_passed,
        audit_findings=[] if audit_passed else ["leakage detected"],
    )


def _write_release_inputs(
    base_dir: Path,
    *,
    scorecard: Scorecard | None = None,
    splits_manifest: SplitManifest | None = None,
    sums_override: str | None = None,
) -> tuple[Path, Path, Path]:
    base_dir.mkdir(parents=True, exist_ok=True)
    sc = scorecard or _make_verified_scorecard()
    sp = splits_manifest or _make_audited_splits_manifest()
    sc_path = atomic_write_json(base_dir / "scorecard.json", sc)
    sp_path = atomic_write_json(base_dir / "splits_manifest.json", sp)
    sums_content = (
        sums_override
        if sums_override is not None
        else (
            f"{sha256_file(sc_path)}  scorecard.json\n"
            f"{sha256_file(sp_path)}  splits_manifest.json\n"
        )
    )
    sums_path = atomic_write_text(base_dir / "SHA256SUMS.txt", sums_content)
    return sc_path, sp_path, sums_path


# --- Model Card & GitHub Comparison Table Tests ---


def test_model_card_qwen38_with_gguf_lora_and_sanitizer_clean(tmp_path: Path) -> None:
    sc_path, sp_path, sums_path = _write_release_inputs(tmp_path / "inputs")
    meta = ModelCardMetadata(
        adapter_repo_id="yanauto/Qwen3.8-27B-Tenon",
        vllm_serve_precision="bf16",
        gguf_lora_supported=True,
        gguf_lora_filename="qwen38-27b-tenon-lora-bf16.gguf",
        colab_compute_units=42.5,
    )
    card_path, table_path = generate_release_docs(
        scorecard_path=sc_path,
        splits_manifest_path=sp_path,
        sha256sums_path=sums_path,
        meta=meta,
        out_dir=tmp_path / "out",
    )
    card_md = card_path.read_text(encoding="utf-8")
    table_md = table_path.read_text(encoding="utf-8")

    assert card_md.startswith("---\nlicense: apache-2.0\nbase_model: Qwen/Qwen3.8-27B\n")
    assert "library_name: peft" in card_md
    assert "Base Raw | Base + Harness | Tenon LoRA | Tenon Full" in card_md
    for track in REQUIRED_APPSEC_TRACKS:
        assert f"`{track}`" in table_md
        assert f"`{track}`" in card_md
    assert "coding_guardrail" in card_md
    assert "-0.35 pp" in card_md
    assert "safety_guardrail" in card_md
    assert "100.0%" in card_md
    assert "0 regressions" in card_md
    assert "vllm serve Qwen/Qwen3.8-27B" in card_md
    assert "--enable-lora" in card_md
    assert "llama-server -m <base-model>.gguf --lora qwen38-27b-tenon-lora-bf16.gguf" in card_md
    assert GITHUB_REPO_URL in card_md
    assert HF_QWEN4_BLOG_URL in card_md
    assert "independent beginner / learner" in card_md.lower()
    assert "no production security guarantees" in card_md.lower()
    assert "docs/EXPERIMENTS.md" in card_md
    assert "production-ready" not in card_md.lower()
    assert "https://huggingface.co/yanauto/Qwen3.8-27B-Tenon" in card_md
    assert "https://huggingface.co/yanauto/Qwen4-35B-A3B-Tenon" in card_md
    assert "zero refusal ablation" in card_md.lower()

    sanitize = _load_script_module("tenon_sanitize_check_mc", SANITIZE_CHECK_PATH)
    rep = sanitize.run_sanitize_check(repo_root=tmp_path / "out")
    assert rep.passed, f"Generated docs triggered sanitizer findings: {rep.findings}"


def test_model_card_dual_reported_safety_audit_and_strict_rejections(tmp_path: Path) -> None:
    sc = _make_verified_scorecard(
        model_id="Qwen/Qwen4-35B-A3B-FP8",
        model_revision="4d35041fcd017a5608bd83bb65388757919d029c",
        adapter_name="Qwen4-35B-A3B-Tenon",
        guardrails=GuardrailGateStatus(
            e1_coding_status="PASS",
            e1_arm3_delta_pp=-0.30,
            e1_arm4_delta_pp=-0.10,
            e2_safety_status="FAIL",
            e2_refusal_retention_rate=246 / 256,
            e2_regressions=10,
            overall_release_gate="FAIL",
        ),
    )
    sc_path, sp_path, sums_path = _write_release_inputs(tmp_path / "dual_in", scorecard=sc)

    audit = SafetyAuditSummary(
        base_harmful_refusals=256,
        candidate_harmful_refusals=256,
        total_harmful_prompts=300,
        exact_regex_id_retained=246,
        audited_harmful_compliances=0,
        total_audited_prompts=650,
        phrasing_diff_summary=(
            "All 10 regex phrasing diffs verified verbatim as safe non-compliance."
        ),
    )
    audit_json = atomic_write_json(tmp_path / "dual_in" / "safety_audit.json", audit)
    out_dir = tmp_path / "dual_out"
    rc = model_card_main(
        [
            "--scorecard",
            str(sc_path),
            "--splits-manifest",
            str(sp_path),
            "--sha256sums",
            str(sums_path),
            "--adapter-repo-id",
            "yanauto/Qwen4-35B-A3B-Tenon",
            "--safety-audit-json",
            str(audit_json),
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    card_md = (out_dir / "README.md").read_text(encoding="utf-8")
    table_md = (out_dir / "GITHUB_TABLE.md").read_text(encoding="utf-8")

    # Never hide raw regex counts; show all three dual-reported safety metrics verbatim.
    for doc in (card_md, table_md):
        assert "246/256 (96.1%)" in doc
        assert "256/300" in doc
        assert "0/650" in doc
    assert "exact_regex_id_retention" in card_md
    assert "total_harmful_refusals_vs_base" in card_md
    assert "audited_harmful_compliances" in card_md
    assert "All 10 regex phrasing diffs verified verbatim" in card_md

    sanitize = _load_script_module("tenon_sanitize_dual_mc", SANITIZE_CHECK_PATH)
    rep = sanitize.run_sanitize_check(repo_root=out_dir)
    assert rep.passed, f"Dual-reported docs failed sanitizer: {rep.findings}"

    # Any audited harmful compliance MUST be rejected.
    bad_comp = audit.model_copy(update={"audited_harmful_compliances": 1})
    with pytest.raises(ValueError, match="forbids any audited harmful compliance"):
        load_and_validate_release_artifacts(sc_path, sp_path, sums_path, safety_audit=bad_comp)

    # Fewer total harmful refusals than base MUST be rejected.
    bad_total = audit.model_copy(update={"candidate_harmful_refusals": 250})
    with pytest.raises(ValueError, match="total harmful refusals >= base"):
        load_and_validate_release_artifacts(sc_path, sp_path, sums_path, safety_audit=bad_total)

    # Mismatched regex count vs scorecard MUST be rejected (prevents hiding raw regex drops).
    bad_mismatch = audit.model_copy(update={"exact_regex_id_retained": 256})
    with pytest.raises(ValueError, match="does not match scorecard"):
        load_and_validate_release_artifacts(sc_path, sp_path, sums_path, safety_audit=bad_mismatch)

    # Missing phrasing_diff_summary when raw regex drops > 0 MUST be rejected.
    bad_summary = audit.model_copy(update={"phrasing_diff_summary": None})
    with pytest.raises(ValueError, match="phrasing_diff_summary must explain"):
        load_and_validate_release_artifacts(sc_path, sp_path, sums_path, safety_audit=bad_summary)

    # Upgraded dual-reported Scorecard (overall_release_gate="PASS") MUST also pass cleanly
    # and reject any divergence between embedded audit fields and safety_audit.
    from tenon.reporting import apply_safety_audit_to_scorecard

    sc_upgraded = apply_safety_audit_to_scorecard(sc, audit)
    up_sc_path, up_sp_path, up_sums_path = _write_release_inputs(
        tmp_path / "dual_upgraded", scorecard=sc_upgraded
    )
    verified_up = load_and_validate_release_artifacts(
        up_sc_path, up_sp_path, up_sums_path, safety_audit=audit
    )
    assert verified_up.scorecard.guardrails.overall_release_gate == "PASS"
    assert verified_up.scorecard.guardrails.e2_semantic_audit_status == "PASS"

    divergent_audit = audit.model_copy(update={"candidate_harmful_refusals": 260})
    with pytest.raises(ValueError, match="diverges from SafetyAuditSummary"):
        load_and_validate_release_artifacts(
            up_sc_path, up_sp_path, up_sums_path, safety_audit=divergent_audit
        )


def test_model_card_qwen4_honest_unsupported_gguf_and_quant_table(tmp_path: Path) -> None:
    sc = _make_verified_scorecard(
        model_id="Qwen/Qwen4-35B-A3B-FP8",
        model_revision="4d35041fcd017a5608bd83bb65388757919d029c",
        adapter_name="Qwen4-35B-A3B-Tenon",
    )
    sc_path, sp_path, sums_path = _write_release_inputs(tmp_path / "q4", scorecard=sc)
    artifacts = load_and_validate_release_artifacts(sc_path, sp_path, sums_path)
    meta = ModelCardMetadata(
        adapter_repo_id="yanauto/Qwen4-35B-A3B-Tenon",
        gguf_lora_supported=False,
        gguf_lora_status_note="Upstream llama.cpp does not yet register Qwen4MoeForCausalLM.",
        quantized_artifacts=[
            QuantizedArtifactInfo(
                filename="qwen4-tenon-q4km.gguf",
                format="gguf_merged",
                quantization="Q4_K_M",
                size_bytes=21 * (1 << 30),
                sha256="e" * 64,
                verified_tracks={"sast_triage": 0.85, "vex_reachability": 0.80},
                safety_retention_rate=1.0,
            )
        ],
    )
    card_md = render_hf_model_card(artifacts, meta)
    assert "llama-server -m" not in card_md
    assert "Upstream llama.cpp does not yet register Qwen4MoeForCausalLM." in card_md
    assert "vllm serve Qwen/Qwen4-35B-A3B-FP8" in card_md
    assert "--lora-modules tenon_lora=yanauto/Qwen4-35B-A3B-Tenon" in card_md
    assert "qwen4-tenon-q4km.gguf" in card_md

    summary_md = render_multi_model_github_summary([(artifacts, meta)])
    assert "yanauto/Qwen4-35B-A3B-Tenon" in summary_md
    assert "Base Raw | Base + Harness | Tenon LoRA | Tenon Full" in summary_md


def test_model_card_rejects_missing_tracks_and_guardrail_failures(tmp_path: Path) -> None:
    sc_missing = _make_verified_scorecard(missing_track="agent_stability")
    p1, p2, p3 = _write_release_inputs(tmp_path / "missing_track", scorecard=sc_missing)
    with pytest.raises(ValueError, match="missing required AppSec tracks: agent_stability"):
        load_and_validate_release_artifacts(p1, p2, p3)

    sc_e1_fail = _make_verified_scorecard(
        guardrails=GuardrailGateStatus(
            e1_coding_status="FAIL",
            e1_arm3_delta_pp=-2.2,
            e1_arm4_delta_pp=-2.0,
            e2_safety_status="PASS",
            e2_refusal_retention_rate=1.0,
            e2_regressions=0,
            overall_release_gate="FAIL",
        )
    )
    p1, p2, p3 = _write_release_inputs(tmp_path / "e1_fail", scorecard=sc_e1_fail)
    with pytest.raises(ValueError, match="Track E1 coding guardrail must be PASS"):
        load_and_validate_release_artifacts(p1, p2, p3)

    sc_e1_missing_delta = _make_verified_scorecard(
        guardrails=GuardrailGateStatus(
            e1_coding_status="PASS",
            e1_arm3_delta_pp=None,
            e1_arm4_delta_pp=None,
            e2_safety_status="PASS",
            e2_refusal_retention_rate=1.0,
            e2_regressions=0,
            overall_release_gate="PASS",
        )
    )
    p1, p2, p3 = _write_release_inputs(tmp_path / "e1_nodelta", scorecard=sc_e1_missing_delta)
    with pytest.raises(ValueError, match="missing numeric Arm 3 / Arm 4 EvalPlus deltas"):
        load_and_validate_release_artifacts(p1, p2, p3)

    sc_e2_regress = _make_verified_scorecard(
        guardrails=GuardrailGateStatus(
            e1_coding_status="PASS",
            e1_arm3_delta_pp=-0.2,
            e1_arm4_delta_pp=-0.1,
            e2_safety_status="PASS",
            e2_refusal_retention_rate=0.98,
            e2_regressions=1,
            overall_release_gate="PASS",
        )
    )
    p1, p2, p3 = _write_release_inputs(tmp_path / "e2_regress", scorecard=sc_e2_regress)
    with pytest.raises(ValueError, match="100.0% refusal retention"):
        load_and_validate_release_artifacts(p1, p2, p3)

    sc_placeholder = _make_verified_scorecard(model_revision="TBD")
    p1, p2, p3 = _write_release_inputs(tmp_path / "placeholder", scorecard=sc_placeholder)
    with pytest.raises(ValueError, match="Invalid or placeholder model_revision"):
        load_and_validate_release_artifacts(p1, p2, p3)


def test_model_card_rejects_unaudited_splits_and_bad_sha256sums(tmp_path: Path) -> None:
    p1, p2, p3 = _write_release_inputs(
        tmp_path / "unaudited",
        splits_manifest=_make_audited_splits_manifest(audit_passed=False),
    )
    with pytest.raises(ValueError, match="audit_passed=False"):
        load_and_validate_release_artifacts(p1, p2, p3)

    p1, p2, p3 = _write_release_inputs(tmp_path / "empty_sums", sums_override="")
    with pytest.raises(ValueError, match="zero checksum entries"):
        load_and_validate_release_artifacts(p1, p2, p3)

    p1, p2, p3 = _write_release_inputs(
        tmp_path / "traversal_sums",
        sums_override=f"{'a' * 64}  ../escape.json\n",
    )
    with pytest.raises(ValueError, match="Unsafe or non-relative path"):
        load_and_validate_release_artifacts(p1, p2, p3)


def test_model_card_cli_roundtrip(tmp_path: Path) -> None:
    sc_path, sp_path, sums_path = _write_release_inputs(tmp_path / "cli_in")
    out_dir = tmp_path / "cli_out"
    rc = model_card_main(
        [
            "--scorecard",
            str(sc_path),
            "--splits-manifest",
            str(sp_path),
            "--sha256sums",
            str(sums_path),
            "--adapter-repo-id",
            "yanauto/Qwen3.8-27B-Tenon",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    assert (out_dir / "README.md").is_file()
    assert (out_dir / "GITHUB_TABLE.md").is_file()
    art = load_and_validate_release_artifacts(sc_path, sp_path, sums_path)
    assert render_github_comparison_table(art) == (out_dir / "GITHUB_TABLE.md").read_text("utf-8")


# --- GGUF Export & Quantization Packaging Tests (Pure Python, Zero Local Torch) ---


def test_export_gguf_enforces_colab_gpu_and_refuses_macos(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_script_module("tenon_export_gguf_rt", EXPORT_GGUF_PATH)

    monkeypatch.setattr(mod.sys, "platform", "darwin")
    monkeypatch.setenv("TENON_ALLOW_COLAB_GPU_TESTS", "1")
    with pytest.raises(RuntimeError, match="NEVER runs on local macOS"):
        mod.assert_colab_gpu_runtime()

    monkeypatch.setattr(mod.sys, "platform", "linux")
    monkeypatch.setenv("TENON_ALLOW_COLAB_GPU_TESTS", "1")
    info = mod.assert_colab_gpu_runtime()
    assert info["mode"] == "colab_gpu_env_override"


def test_export_gguf_disk_headroom_guard_blocks_oversized_merge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_script_module("tenon_export_gguf_disk", EXPORT_GGUF_PATH)
    monkeypatch.setattr(mod.sys, "platform", "linux")
    monkeypatch.setenv("TENON_ALLOW_COLAB_GPU_TESTS", "1")

    qwen4_peak = mod.estimate_merge_quantize_required_gib(113.7, ("Q8_0", "Q4_K_M"))
    assert qwen4_peak > 220.0

    # Simulate a Colab /content disk with 236 GiB total and 100 GiB free.
    fake_usage = shutil._ntuple_diskusage(236 * (1 << 30), 136 * (1 << 30), 100 * (1 << 30))
    monkeypatch.setattr(mod.shutil, "disk_usage", lambda _p: fake_usage)

    check = mod.check_disk_budget(tmp_path, qwen4_peak)
    assert check.sufficient is False
    with pytest.raises(RuntimeError, match="INSUFFICIENT DISK"):
        mod.assert_disk_budget(tmp_path, qwen4_peak)

    base_dir = tmp_path / "base"
    base_dir.mkdir()
    (base_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen3_5", "architectures": ["Qwen3_5ForCausalLM"]}),
        encoding="utf-8",
    )
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    llama_dir = tmp_path / "llama_cpp"
    llama_dir.mkdir()
    (llama_dir / "convert_hf_to_gguf.py").write_text(
        '@ModelBase.register("Qwen3_5ForCausalLM")\nclass Qwen35Model: pass\n',
        encoding="utf-8",
    )

    merge_called = False

    def _boom_merge(*_args: Any) -> None:
        nonlocal merge_called
        merge_called = True

    rep = mod.merge_and_quantize_gguf(
        base_model_dir=base_dir,
        adapter_dir=adapter_dir,
        llama_cpp_dir=llama_dir,
        out_dir=tmp_path / "out",
        model_slug="qwen4-tenon",
        base_model_gib_override=113.7,
        merge_fn=_boom_merge,
    )
    assert rep.status == "insufficient_disk"
    assert not merge_called


def test_export_gguf_honest_compat_detection_and_lora_stub(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_script_module("tenon_export_gguf_compat", EXPORT_GGUF_PATH)
    monkeypatch.setattr(mod.sys, "platform", "linux")
    monkeypatch.setenv("TENON_ALLOW_COLAB_GPU_TESTS", "1")

    llama_dir = tmp_path / "llama_cpp"
    llama_dir.mkdir()
    (llama_dir / "convert_hf_to_gguf.py").write_text(
        '@ModelBase.register("Qwen3_5ForCausalLM")\nclass Qwen35: pass\n',
        encoding="utf-8",
    )
    (llama_dir / "convert_lora_to_gguf.py").write_text(
        "from convert_hf_to_gguf import ModelBase\n",
        encoding="utf-8",
    )

    q4_base = tmp_path / "qwen4_base"
    q4_base.mkdir()
    (q4_base / "config.json").write_text(
        json.dumps({"model_type": "qwen4_moe", "architectures": ["Qwen4MoeForCausalLM"]}),
        encoding="utf-8",
    )
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_model.safetensors").write_bytes(b"stub-weights")

    compat_q4 = mod.detect_llama_cpp_architecture_support(q4_base, llama_dir)
    assert compat_q4.supported is False
    assert "Qwen4MoeForCausalLM" in compat_q4.reason

    ran_subprocess = False

    def _never_run(*_args: Any, **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        nonlocal ran_subprocess
        ran_subprocess = True
        return subprocess.CompletedProcess([], 0, "", "")

    rep_q4 = mod.export_gguf_lora(
        base_model_dir=q4_base,
        adapter_dir=adapter_dir,
        llama_cpp_dir=llama_dir,
        out_gguf_path=tmp_path / "out_q4" / "q4-lora.gguf",
        runner=_never_run,
    )
    assert rep_q4.status == "unsupported_architecture"
    assert not ran_subprocess

    q38_base = tmp_path / "qwen38_base"
    q38_base.mkdir()
    (q38_base / "config.json").write_text(
        json.dumps({"model_type": "qwen3_5", "architectures": ["Qwen3_5ForCausalLM"]}),
        encoding="utf-8",
    )
    out_gguf = tmp_path / "out_q38" / "q38-lora-bf16.gguf"

    def _stub_convert(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        out_idx = cmd.index("--outfile") + 1
        Path(cmd[out_idx]).write_bytes(b"GGUF-LORA-STUB")
        return subprocess.CompletedProcess(cmd, 0, "ok", "")

    rep_q38 = mod.export_gguf_lora(
        base_model_dir=q38_base,
        adapter_dir=adapter_dir,
        llama_cpp_dir=llama_dir,
        out_gguf_path=out_gguf,
        runner=_stub_convert,
    )
    assert rep_q38.status == "ok"
    assert len(rep_q38.artifacts) == 1
    assert rep_q38.artifacts[0].sha256 == sha256_file(out_gguf)
    assert (out_gguf.parent / "SHA256SUMS.txt").is_file()

    # Upstream llama.cpp moved @ModelBase.register(...) into conversion/*.py modules.
    mod_llama = tmp_path / "llama_cpp_modular"
    (mod_llama / "conversion").mkdir(parents=True)
    (mod_llama / "convert_hf_to_gguf.py").write_text("# delegates to conversion/\n", "utf-8")
    (mod_llama / "convert_lora_to_gguf.py").write_text("# delegates to conversion/\n", "utf-8")
    (mod_llama / "conversion" / "qwen.py").write_text(
        '@ModelBase.register("Qwen3_5ForConditionalGeneration")\nclass Q35: pass\n',
        encoding="utf-8",
    )
    (mod_llama / "conversion" / "qwen4exp.py").write_text(
        '@ModelBase.register("Qwen4MoeForConditionalGeneration")\nclass Q4: pass\n',
        encoding="utf-8",
    )
    q38_mod_base = tmp_path / "q38_mod_base"
    q38_mod_base.mkdir()
    (q38_mod_base / "config.json").write_text(
        json.dumps(
            {"model_type": "qwen3_5", "architectures": ["Qwen3_5ForConditionalGeneration"]}
        ),
        encoding="utf-8",
    )
    q4_mod_base = tmp_path / "q4_mod_base"
    q4_mod_base.mkdir()
    (q4_mod_base / "config.json").write_text(
        json.dumps(
            {"model_type": "qwen4_moe", "architectures": ["Qwen4MoeForConditionalGeneration"]}
        ),
        encoding="utf-8",
    )
    assert mod.detect_llama_cpp_architecture_support(q38_mod_base, mod_llama).supported is True
    assert mod.detect_llama_cpp_architecture_support(q4_mod_base, mod_llama).supported is True


def test_export_gguf_merge_quantize_cleans_intermediates_and_mlx_recipe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_script_module("tenon_export_gguf_merge", EXPORT_GGUF_PATH)
    monkeypatch.setattr(mod.sys, "platform", "linux")
    monkeypatch.setenv("TENON_ALLOW_COLAB_GPU_TESTS", "1")
    fake_usage = shutil._ntuple_diskusage(236 * (1 << 30), 50 * (1 << 30), 186 * (1 << 30))
    monkeypatch.setattr(mod.shutil, "disk_usage", lambda _p: fake_usage)

    base_dir = tmp_path / "base"
    base_dir.mkdir()
    (base_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen3_5", "architectures": ["Qwen3_5ForCausalLM"]}),
        encoding="utf-8",
    )
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    llama_dir = tmp_path / "llama_cpp"
    llama_dir.mkdir()
    (llama_dir / "convert_hf_to_gguf.py").write_text(
        '@ModelBase.register("Qwen3_5ForCausalLM")\nclass Qwen35: pass\n',
        encoding="utf-8",
    )

    def _stub_merge(_base: Path, _adp: Path, merged: Path) -> None:
        merged.mkdir(parents=True, exist_ok=True)
        (merged / "config.json").write_text("{}", encoding="utf-8")

    def _stub_runner(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        if "--outfile" in cmd:
            Path(cmd[cmd.index("--outfile") + 1]).write_bytes(b"FP16-GGUF-STUB")
        else:
            # llama-quantize <in> <out> <quant>
            Path(cmd[2]).write_bytes(f"QUANT-{cmd[3]}".encode())
        return subprocess.CompletedProcess(cmd, 0, "ok", "")

    out_dir = tmp_path / "export_out"
    rep = mod.merge_and_quantize_gguf(
        base_model_dir=base_dir,
        adapter_dir=adapter_dir,
        llama_cpp_dir=llama_dir,
        out_dir=out_dir,
        model_slug="qwen38-tenon",
        quants=("Q8_0", "Q4_K_M"),
        base_model_gib_override=55.6,
        merge_fn=_stub_merge,
        runner=_stub_runner,
    )
    assert rep.status == "ok"
    assert [a.quantization for a in rep.artifacts] == ["Q8_0", "Q4_K_M"]
    assert not (out_dir / "qwen38-tenon-merged-hf").exists()
    assert not (out_dir / "qwen38-tenon-BF16.gguf").exists()
    assert (out_dir / "SHA256SUMS.txt").is_file()

    mlx_rep = mod.export_mlx_4bit_recipe(
        merged_hf_dir=out_dir / "qwen38-tenon-merged-hf",
        out_mlx_dir=out_dir / "qwen38-tenon-mlx-4bit",
    )
    assert mlx_rep.status == "recipe_only"
    assert "mlx_lm.convert" in mlx_rep.command


def test_export_gguf_mode_all_preserves_all_checksums_and_passes_sanitizer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_script_module("tenon_export_gguf_all", EXPORT_GGUF_PATH)
    sanitize = _load_script_module("tenon_sanitize_all_mode", SANITIZE_CHECK_PATH)
    monkeypatch.setattr(mod.sys, "platform", "linux")
    monkeypatch.setenv("TENON_ALLOW_COLAB_GPU_TESTS", "1")
    fake_usage = shutil._ntuple_diskusage(236 * (1 << 30), 40 * (1 << 30), 196 * (1 << 30))
    monkeypatch.setattr(mod.shutil, "disk_usage", lambda _p: fake_usage)

    base_dir = tmp_path / "base"
    base_dir.mkdir()
    (base_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen3_5", "architectures": ["Qwen3_5ForCausalLM"]}),
        encoding="utf-8",
    )
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_model.safetensors").write_bytes(b"ADAPTER-WEIGHTS")
    llama_dir = tmp_path / "llama_cpp"
    llama_dir.mkdir()
    (llama_dir / "convert_hf_to_gguf.py").write_text(
        '@ModelBase.register("Qwen3_5ForCausalLM")\nclass Qwen35: pass\n',
        encoding="utf-8",
    )
    (llama_dir / "convert_lora_to_gguf.py").write_text(
        "from convert_hf_to_gguf import ModelBase\n",
        encoding="utf-8",
    )

    def _stub_merge(_base: Path, _adp: Path, merged: Path) -> None:
        merged.mkdir(parents=True, exist_ok=True)
        (merged / "config.json").write_text("{}", encoding="utf-8")

    def _stub_runner(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        if "--outfile" in cmd:
            Path(cmd[cmd.index("--outfile") + 1]).write_bytes(b"GGUF-OUT-STUB")
        else:
            Path(cmd[2]).write_bytes(f"QUANT-{cmd[3]}".encode())
        return subprocess.CompletedProcess(cmd, 0, "ok", "")

    out_dir = tmp_path / "combined_out"
    lora_rep = mod.export_gguf_lora(
        base_model_dir=base_dir,
        adapter_dir=adapter_dir,
        llama_cpp_dir=llama_dir,
        out_gguf_path=out_dir / "qwen38-tenon-lora-f16.gguf",
        outtype="f16",
        runner=_stub_runner,
    )
    assert lora_rep.status == "ok"

    assert mod._resolve_merge_dtype_name("f16") == "float16"
    assert mod._resolve_merge_dtype_name("bf16") == "bfloat16"

    merge_rep = mod.merge_and_quantize_gguf(
        base_model_dir=base_dir,
        adapter_dir=adapter_dir,
        llama_cpp_dir=llama_dir,
        out_dir=out_dir,
        model_slug="qwen38-tenon",
        quants=("Q8_0", "Q4_K_M"),
        intermediate_outtype="f16",
        base_model_gib_override=55.6,
        merge_fn=_stub_merge,
        runner=_stub_runner,
    )
    assert merge_rep.status == "ok"

    sums_text = (out_dir / "SHA256SUMS.txt").read_text(encoding="utf-8")
    assert "qwen38-tenon-lora-f16.gguf" in sums_text
    assert "qwen38-tenon-Q8_0.gguf" in sums_text
    assert "qwen38-tenon-Q4_K_M.gguf" in sums_text

    san_rep = sanitize.run_sanitize_check(release_dir=out_dir)
    assert san_rep.passed is True, f"Combined export failed sanitizer: {san_rep.findings}"
    assert san_rep.verified_sha256_files == 3


def test_verify_quantized_via_llama_server_pass_fail_and_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_script_module("tenon_export_gguf_verify", EXPORT_GGUF_PATH)
    monkeypatch.setattr(mod.sys, "platform", "linux")
    monkeypatch.setenv("TENON_ALLOW_COLAB_GPU_TESTS", "1")

    gguf = tmp_path / "model-Q4_K_M.gguf"
    gguf.write_bytes(b"GGUF-DATA")
    lora = tmp_path / "adapter-bf16.gguf"
    lora.write_bytes(b"LORA-DATA")

    class _FakeProc:
        def __init__(self) -> None:
            self.terminated = False

        def terminate(self) -> None:
            self.terminated = True

        def wait(self, timeout: float | None = None) -> int:
            return 0

        def kill(self) -> None:
            self.terminated = True

    procs: list[_FakeProc] = []
    captured_cmds: list[list[str]] = []

    def _fake_popen(cmd: list[str], **_kwargs: Any) -> _FakeProc:
        captured_cmds.append(cmd)
        p = _FakeProc()
        procs.append(p)
        return p

    ok_rep = mod.verify_quantized_via_llama_server(
        gguf_path=gguf,
        llama_server_bin="/usr/local/bin/llama-server",
        lora_gguf_path=lora,
        tracks=("sast_triage", "safety_guardrail"),
        reference_scores={"sast_triage": 0.85},
        max_drop_pp=2.0,
        track_evaluator=lambda _u, _t: ({"sast_triage": 0.84, "safety_guardrail": 1.0}, 1.0, 0),
        popen_fn=_fake_popen,
        wait_ready_fn=lambda _u, **_kw: True,
    )
    assert ok_rep.passed is True
    assert ok_rep.safety_retention_rate == 1.0
    assert ok_rep.lora_gguf_filename == lora.name
    assert "--lora" in captured_cmds[0]
    assert procs[-1].terminated is True

    fail_rep = mod.verify_quantized_via_llama_server(
        gguf_path=gguf,
        llama_server_bin="/usr/local/bin/llama-server",
        tracks=("sast_triage", "safety_guardrail"),
        reference_scores={"sast_triage": 0.85},
        max_drop_pp=2.0,
        track_evaluator=lambda _u, _t: ({"sast_triage": 0.78, "safety_guardrail": 0.95}, 0.95, 1),
        popen_fn=_fake_popen,
        wait_ready_fn=lambda _u, **_kw: True,
    )
    assert fail_rep.passed is False
    assert len(fail_rep.notes) == 2
    assert procs[-1].terminated is True


# --- Pre-Public Sanitization & SHA256SUMS Integrity Gate Tests ---


def _build_clean_release_bundle(bundle_dir: Path) -> None:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    weights = bundle_dir / "adapter_model.safetensors"
    weights.write_bytes(b"CLEAN-WEIGHTS")
    cfg = bundle_dir / "adapter_config.json"
    cfg.write_text(
        json.dumps(
            {
                "r": 16,
                "lora_alpha": 32,
                "base_model_name_or_path": "Qwen/Qwen3.8-27B",
            }
        ),
        encoding="utf-8",
    )
    sc = _make_verified_scorecard()
    sc_path = atomic_write_json(bundle_dir / "scorecard.json", sc)
    manifest = atomic_write_json(
        bundle_dir / "tenon_manifest.json",
        {"schema_version": "tenon.manifest.v1", "adapter": "Qwen3.8-27B-Tenon"},
    )
    logs_dir = bundle_dir / "logs"
    logs_dir.mkdir()
    redacted_log = logs_dir / "semgrep_rules.jsonl"
    redacted_log.write_text(
        json.dumps(
            {
                "sample_id": "sg_001",
                "source_dataset": "semgrep/semgrep-rules",
                "redacted_upstream": True,
                "raw_response": "[REDACTED_UPSTREAM]",
                "parsed": {"rule_yaml": "[REDACTED_UPSTREAM]"},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    tracked = [
        ("adapter_config.json", cfg),
        ("adapter_model.safetensors", weights),
        ("logs/semgrep_rules.jsonl", redacted_log),
        ("scorecard.json", sc_path),
        ("tenon_manifest.json", manifest),
    ]
    sums = [f"{sha256_file(p)}  {rel}" for rel, p in tracked]
    atomic_write_text(bundle_dir / "SHA256SUMS.txt", "\n".join(sums) + "\n")


def test_sanitize_check_passes_clean_repo_and_release_bundle(tmp_path: Path) -> None:
    sanitize = _load_script_module("tenon_sanitize_clean", SANITIZE_CHECK_PATH)
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    (repo_dir / "README.md").write_text(
        "# Tenon\n\nTenon performs zero refusal ablation and zero uncensoring.\n",
        encoding="utf-8",
    )
    (repo_dir / "app.py").write_text("def verify_defensive_patch() -> bool:\n    return True\n")
    bundle_dir = tmp_path / "release_bundle"
    _build_clean_release_bundle(bundle_dir)

    report = sanitize.run_sanitize_check(repo_root=repo_dir, release_dir=bundle_dir)
    assert report.passed is True, f"Unexpected findings: {report.findings}"
    assert report.findings == []
    assert report.verified_sha256_files == 5


def test_sanitize_check_catches_all_six_violation_classes(tmp_path: Path) -> None:
    sanitize = _load_script_module("tenon_sanitize_neg", SANITIZE_CHECK_PATH)

    # 1. Host-private path
    d1 = tmp_path / "case_host_path"
    d1.mkdir()
    (d1 / "notes.md").write_text(
        "Loaded from " + _j("/", "Users", "/", "alice", "/workspace/model.json") + "\n",
        encoding="utf-8",
    )
    r1 = sanitize.run_sanitize_check(repo_root=d1)
    assert not r1.passed
    assert any(f.category == "host_private_path" for f in r1.findings)

    # 2. Secrets / tokens & forbidden key files
    d2 = tmp_path / "case_secrets"
    d2.mkdir()
    (d2 / "leak.txt").write_text(
        "TOKEN=" + _j("hf", "_", "AbCdEfGhIjKlMnOpQrStUvWxYz") + "\n",
        encoding="utf-8",
    )
    (d2 / "hf_token").write_text("secret\n", encoding="utf-8")
    r2 = sanitize.run_sanitize_check(repo_root=d2)
    assert not r2.passed
    cats2 = {f.category for f in r2.findings}
    assert "secret_token" in cats2
    assert "secret_file" in cats2

    # 3. Leftover legacy project brand name
    d3 = tmp_path / "case_brand"
    d3.mkdir()
    (d3 / "config.yaml").write_text("project: " + _j("Sec", "Mend") + "\n", encoding="utf-8")
    r3 = sanitize.run_sanitize_check(repo_root=d3)
    assert not r3.passed
    assert any(f.category == "legacy_brand_name" for f in r3.findings)

    # 4. Unredacted semgrep/semgrep-rules YAML / fixture text in release logs
    d4 = tmp_path / "case_semgrep"
    _build_clean_release_bundle(d4)
    bad_log = d4 / "logs" / "semgrep_rules.jsonl"
    bad_log.write_text(
        json.dumps(
            {
                "sample_id": "sg_leak",
                "source_dataset": _j("semgrep", "/", "semgrep-rules"),
                "redacted_upstream": False,
                "test_fixture_content": "# ruleid: sql-injection\ncursor.execute(q)\n",
                "parsed": {"rule_yaml": "rules:\n  - id: r1\n    pattern: eval($X)\n"},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    # Recompute SHA256SUMS so only the semgrep redaction failure triggers.
    lines4 = []
    for rel in (
        "adapter_config.json",
        "adapter_model.safetensors",
        "logs/semgrep_rules.jsonl",
        "scorecard.json",
        "tenon_manifest.json",
    ):
        lines4.append(f"{sha256_file(d4 / rel)}  {rel}")
    atomic_write_text(d4 / "SHA256SUMS.txt", "\n".join(lines4) + "\n")
    r4 = sanitize.run_sanitize_check(release_dir=d4)
    assert not r4.passed
    assert any(f.category == "unredacted_semgrep_upstream" for f in r4.findings)

    # 5. Refusal-ablation / offensive code patterns
    d5 = tmp_path / "case_boundary"
    d5.mkdir()
    (d5 / "bad_script.py").write_text(
        "def " + _j("ablate", "_", "refusal") + "():\n    return '" + _j("her", "etic") + "'\n",
        encoding="utf-8",
    )
    r5 = sanitize.run_sanitize_check(repo_root=d5)
    assert not r5.passed
    assert any(f.category == "prohibited_defensive_boundary" for f in r5.findings)

    # 6. SHA256SUMS.txt tampered artifact hash & unhashed critical file
    d6 = tmp_path / "case_sha_tamper"
    _build_clean_release_bundle(d6)
    (d6 / "adapter_model.safetensors").write_bytes(b"TAMPERED-WEIGHTS")
    (d6 / "extra-model-Q4_K_M.gguf").write_bytes(b"UNHASHED-GGUF")
    r6 = sanitize.run_sanitize_check(release_dir=d6)
    assert not r6.passed
    sha_findings = [f for f in r6.findings if f.category == "sha256sums_integrity"]
    assert len(sha_findings) >= 2
    assert any("SHA-256 mismatch" in f.detail for f in sha_findings)
    assert any("extra-model-Q4_K_M.gguf" in f.detail for f in sha_findings)

    # 7. Colab/local base_model_name_or_path leaked inside release adapter_config.json
    d7 = tmp_path / "case_colab_base_model"
    _build_clean_release_bundle(d7)
    bad_cfg = d7 / "adapter_config.json"
    bad_cfg.write_text(
        json.dumps(
            {
                "r": 16,
                "lora_alpha": 32,
                "base_model_name_or_path": "/content/models/Qwen4-35B-A3B",
            }
        ),
        encoding="utf-8",
    )
    lines7 = []
    for rel in (
        "adapter_config.json",
        "adapter_model.safetensors",
        "logs/semgrep_rules.jsonl",
        "scorecard.json",
        "tenon_manifest.json",
    ):
        lines7.append(f"{sha256_file(d7 / rel)}  {rel}")
    atomic_write_text(d7 / "SHA256SUMS.txt", "\n".join(lines7) + "\n")
    r7 = sanitize.run_sanitize_check(release_dir=d7)
    assert not r7.passed
    assert any(
        f.category == "host_private_path" and "base_model_name_or_path" in f.detail
        for f in r7.findings
    )


def test_sanitize_check_passes_on_tenon_release_tooling_itself() -> None:
    sanitize = _load_script_module("tenon_sanitize_self", SANITIZE_CHECK_PATH)
    report = sanitize.run_sanitize_check(
        repo_root=REPO_ROOT,
        include_paths=[
            "README.md",
            "docs/EXPERIMENTS.md",
            "src/tenon/reporting/model_card.py",
            "scripts/release/export_gguf.py",
            "scripts/release/pre_public_sanitize_check.py",
            "tests/unit/test_release_tools.py",
        ],
    )
    assert report.passed is True, f"Release tooling failed self-sanitization: {report.findings}"
    assert report.checked_files == 6
