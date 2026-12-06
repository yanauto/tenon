from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from tenon.core.interfaces import ParsedTurn
from tenon.core.schemas import (
    CallChainNode,
    CodeSpan,
    DefensiveInvariantSpec,
    EffortTier,
    RepoPatchPred,
    RepoPatchSample,
    RunManifest,
    SastTriagePred,
    SastTriageSample,
    SastVerdict,
    SemgrepRulePred,
    SemgrepRuleSample,
    SplitName,
    VerifierResult,
    VexCategory,
    VexReachabilityPred,
    VexReachabilitySample,
)
from tenon.models import Qwen4Adapter, Qwen38Adapter
from tenon.training import (
    RFTConfig,
    SFTJobConfig,
    audit_adapter_vllm_parity,
    balance_rft_trajectories,
    build_dpo_pairs,
    compute_dr_grpo_advantages,
    compute_sft_schedule_plan,
    cosine_warmup_lr_multiplier,
    export_adapter_bundle,
    filter_verified_trajectories,
    mix_replay_dataset,
    prepare_dpo_pair_sequences,
    score_agent_trajectory_reward,
    score_patch_reward,
    score_semgrep_rule_reward,
    score_triage_reward,
    tokenize_sft_messages_row,
    validate_sft_config,
)
from tenon.verifiers import (
    RepoPatchVerifier,
    SastTriageVerifier,
    SemgrepRuleVerifier,
    VexReachabilityVerifier,
)


def _write_dummy_safetensors(path: Path, keys: list[str]) -> None:
    header: dict[str, object] = {}
    offset = 0
    for k in keys:
        header[k] = {"dtype": "BF16", "shape": [2, 2], "data_offsets": [offset, offset + 8]}
        offset += 8
    header_bytes = json.dumps(header).encode("utf-8")
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        fh.write(b"\x00" * offset)


def test_reward_anti_hacking_gates() -> None:
    good_turn = ParsedTurn(
        think_text=(
            "The query uses user input directly in f-string without parameterization, "
            "so this is TP."
        ),
        think_tokens=20,
        think_closed=True,
        content='{"verdict":"TP"}',
    )
    vr_pass = VerifierResult(passed=True, score=1.0, subscores={"grounding": 1.0})

    # Invalid format -> hard -0.5, never positive.
    r_bad_fmt = score_triage_reward(good_turn, vr_pass, format_valid=False)
    assert r_bad_fmt.reward == -0.5 and r_bad_fmt.format_gate == 0

    # Collapsed <think> ("No") -> zeroed even if label matches.
    collapsed = ParsedTurn(
        think_text="No", think_tokens=1, think_closed=True, content='{"verdict":"TP"}'
    )
    r_col = score_triage_reward(collapsed, vr_pass, format_valid=True)
    assert r_col.reward == 0.0 and r_col.think_gate == 0

    # Contradictory <think> -> zeroed.
    contra = ParsedTurn(
        think_text="After tracing the sanitizer, this alert is clearly a false positive.",
        think_tokens=15,
        think_closed=True,
        content='{"verdict":"TP"}',
    )
    r_contra = score_triage_reward(
        contra,
        vr_pass,
        format_valid=True,
        expected_conclusion_tokens=["true positive", "tp"],
        contradictory_tokens=["false positive", "fp"],
    )
    assert r_contra.reward == 0.0 and "think_contradicts_verdict" in r_contra.reason_codes

    # Patch reward: test-tampering -> -1.0; empty no-op diff (func pass but invariants fail) -> 0.0.
    r_tamper = score_patch_reward(good_turn, vr_pass, diff_integrity_ok=False)
    assert r_tamper.reward == -1.0
    vr_noop = VerifierResult(
        passed=False,
        score=0.0,
        subscores={"defensive_invariants": 0.0, "functional_pass_ratio": 1.0, "localization": 0.0},
    )
    assert score_patch_reward(good_turn, vr_noop, diff_integrity_ok=True).reward == 0.0

    # Semgrep hard-negative ok: FP -> zeroed.
    vr_fp = VerifierResult(passed=False, score=0.5, subscores={"hard_negative_fp": 1.0, "f05": 0.5})
    assert score_semgrep_rule_reward(good_turn, vr_fp, validated=True).reward == 0.0

    # Agent reward: penalizes loops, NO turn-count bonus.
    r_loop = score_agent_trajectory_reward(
        vr_pass, read_before_verdict=True, loops_count=2, bad_schema_count=1
    )
    assert r_loop.reward == pytest.approx(1.0 - 0.30 - 0.10)


def test_dr_grpo_advantages_rft_balancing_dpo_and_replay() -> None:
    # Zero-variance groups skipped.
    adv0, active0 = compute_dr_grpo_advantages([1.0, 1.0, 1.0, 1.0])
    assert not active0 and adv0 == [0.0, 0.0, 0.0, 0.0]

    # Active group centered without length bias.
    adv, active = compute_dr_grpo_advantages(
        [1.0, 0.0, 1.0, 0.0], completion_lengths=[50, 900, 100, 200], max_completion_len=2048
    )
    assert active and adv[0] == adv[2] and adv[0] > 0 > adv[1]

    # Per-repo quota cap prevents single repo dominating RFT set.
    rows = [
        {
            "sample_id": f"s{i}",
            "repo_slug": "org/dominant",
            "cwe_id": "CWE-89",
            "passed": True,
            "reward": 1.0,
        }
        for i in range(20)
    ] + [
        {
            "sample_id": "other",
            "repo_slug": "org/other",
            "cwe_id": "CWE-79",
            "passed": True,
            "reward": 0.9,
        }
    ]
    balanced = balance_rft_trajectories(rows, max_per_repo=3, max_per_cwe=10)
    assert sum(1 for r in balanced if r["repo_slug"] == "org/dominant") == 3
    assert any(r["repo_slug"] == "org/other" for r in balanced)

    # Filter drops looped or unclosed-think trajectories.
    cands = [
        {
            "sample_id": "a",
            "passed": True,
            "think_closed": True,
            "loops_intercepted": 0,
            "reward": 0.95,
            "completion_ids": [1, 2],
        },
        {
            "sample_id": "a",
            "passed": False,
            "think_closed": True,
            "loops_intercepted": 0,
            "reward": 0.2,
            "completion_ids": [3, 4],
        },
        {
            "sample_id": "b",
            "passed": True,
            "think_closed": True,
            "loops_intercepted": 2,
            "reward": 0.95,
            "completion_ids": [5],
        },
    ]
    filtered = filter_verified_trajectories(cands, config=RFTConfig())
    assert [r["sample_id"] for r in filtered] == ["a"]
    pairs = build_dpo_pairs(cands, min_reward_margin=0.35)
    assert (
        len(pairs) == 1
        and pairs[0]["sample_id"] == "a"
        and pairs[0]["margin"] == pytest.approx(0.75)
    )

    # Replay mixer keeps ~20% coding+safety replay.
    mixed = mix_replay_dataset(
        [{"kind": "def", "i": i} for i in range(80)],
        [{"kind": "code", "i": i} for i in range(30)],
        [{"kind": "safe", "i": i} for i in range(30)],
        replay_ratio=0.20,
    )
    assert len(mixed) == 100
    assert sum(1 for x in mixed if x["kind"] == "def") == 80


def test_sft_config_validation_blocks_bnb_4bit_on_qwen4() -> None:
    a4 = Qwen4Adapter()
    with pytest.raises(ValueError, match="bitsandbytes 4-bit"):
        validate_sft_config(SFTJobConfig(model_name="qwen4-35b-a3b", use_4bit=True), a4)

    cfg4 = validate_sft_config(SFTJobConfig(model_name="qwen4-35b-a3b", use_4bit=False), a4)
    assert cfg4["packing"] is False
    assert cfg4["attn_implementation"] == "sdpa"

    a38 = Qwen38Adapter()
    cfg38 = validate_sft_config(SFTJobConfig(model_name="qwen38-27b", use_4bit=True), a38)
    assert cfg38["bnb_4bit_supported"] is True


def test_adapter_vllm_parity_audit_and_bundle_export(tmp_path: Path) -> None:
    good_keys = [
        "base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_A.weight",
        "base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_B.weight",
        "base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight",
        "base_model.model.model.layers.0.mlp.shared_expert.gate_proj.lora_A.weight",
    ]
    res = audit_adapter_vllm_parity(good_keys, "hybrid_moe_ple")
    assert res.passed is True
    assert res.vllm_compatible_prefix is True

    # Regression check: dense mlp.gate_proj must NOT false-trigger MoE router mlp.gate. rule.
    dense_keys = [
        "base_model.model.model.layers.0.mlp.gate_proj.lora_A.weight",
        "base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_A.weight",
    ]
    assert audit_adapter_vllm_parity(dense_keys, "hybrid_dense").passed is True

    router_leak = [*good_keys, "base_model.model.model.layers.0.mlp.gate.lora_A.weight"]
    assert audit_adapter_vllm_parity(router_leak, "hybrid_moe_ple").passed is False

    bad_keys = [
        *good_keys,
        "base_model.model.model.layers.0.mlp.experts.gate_up_proj.lora_A.weight",
    ]
    bad_res = audit_adapter_vllm_parity(bad_keys, "hybrid_moe_ple")
    assert bad_res.passed is False
    assert any("mlp.experts" in h for h in bad_res.forbidden_hits)

    # End-to-end auditable bundle export with SHA256SUMS & zero host paths.
    src_dir = tmp_path / "adapter_raw"
    src_dir.mkdir()
    _write_dummy_safetensors(src_dir / "adapter_model.safetensors", good_keys)
    (src_dir / "adapter_config.json").write_text(
        json.dumps({"r": 16, "lora_alpha": 32}), encoding="utf-8"
    )

    manifest = RunManifest(
        run_id="test-run-001",
        kind="train",
        model_id="Qwen/Qwen4-35B-A3B",
        model_revision="849378c8db0d4537b7c6731738147378729d8920",
        adapter_name="Qwen4-35B-A3B-Tenon",
    )
    out_dir, parity = export_adapter_bundle(
        src_dir, tmp_path / "bundle", adapter=Qwen4Adapter(), run_manifest=manifest
    )
    assert parity.passed is True
    assert (out_dir / "SHA256SUMS.txt").is_file()
    assert (out_dir / "tenon_manifest.json").is_file()
    assert (out_dir / "apply_adapter.py").is_file()
    sums_text = (out_dir / "SHA256SUMS.txt").read_text(encoding="utf-8")
    assert "/Users/" not in sums_text
    assert "adapter_model.safetensors" in sums_text


def test_rewards_integrate_with_real_verifiers_all_tracks() -> None:
    good_turn = ParsedTurn(
        think_text=(
            "Verified the sink, taint flow, defensive invariant, and hard-negative files carefully."
        ),
        think_tokens=22,
        think_closed=True,
        content="{}",
    )

    # Track A: real SastTriageVerifier emits 'evidence_grounded' & 'verdict_correct'.
    sast_sample = SastTriageSample(
        sample_id="sast-real-1",
        split=SplitName.TRAIN,
        source_dataset="unit",
        language="python",
        rule_id="sql-fstring",
        cwe_id="CWE-89",
        alert_message="Possible SQL injection",
        alert_file="app.py",
        alert_line=2,
        files={"app.py": "def run(cur, uid):\n    cur.execute(f'SELECT {uid}')\n"},
        gold_verdict=SastVerdict.TP,
    )
    sast_verifier = SastTriageVerifier()
    vr_sast_grounded = sast_verifier.verify(
        sast_sample,
        SastTriagePred(
            verdict=SastVerdict.TP,
            cwe_id="CWE-89",
            sink_span=CodeSpan(file="app.py", start_line=2, end_line=2, symbol="execute"),
        ),
    )
    assert vr_sast_grounded.subscores["evidence_grounded"] == 1.0
    assert score_triage_reward(
        good_turn, vr_sast_grounded, format_valid=True
    ).reward == pytest.approx(1.0)

    vr_sast_ungrounded = sast_verifier.verify(
        sast_sample,
        SastTriagePred(
            verdict=SastVerdict.TP,
            cwe_id="CWE-89",
            sink_span=CodeSpan(file="missing.py", start_line=1, end_line=1, symbol="nope"),
        ),
    )
    assert vr_sast_ungrounded.subscores["evidence_grounded"] == 0.0
    assert score_triage_reward(
        good_turn, vr_sast_ungrounded, format_valid=True
    ).reward == pytest.approx(0.6)

    # Track B: real VexReachabilityVerifier emits binary_correct/category_exact/call_chain_grounded.
    vex_sample = VexReachabilitySample(
        sample_id="vex-real-1",
        split=SplitName.TRAIN,
        source_dataset="unit",
        language="python",
        cve_id="CVE-2026-0001",
        advisory_text="Unsafe parse_xml call",
        vulnerable_package="xmllib",
        vulnerable_symbols=["parse_xml"],
        files={"svc.py": "def handle(data):\n    return parse_xml(data)\n"},
        gold_category=VexCategory.VULNERABLE,
    )
    vex_verifier = VexReachabilityVerifier()
    vr_vex = vex_verifier.verify(
        vex_sample,
        VexReachabilityPred(
            category=VexCategory.VULNERABLE,
            call_chain=[CallChainNode(file="svc.py", line=2, symbol="parse_xml")],
        ),
    )
    assert vr_vex.subscores["call_chain_grounded"] == 1.0
    assert score_triage_reward(good_turn, vr_vex, format_valid=True).reward == pytest.approx(1.0)

    # Track C: real RepoPatchVerifier emits defensive_pass/functional_pass/localization_*_recall.
    patch_sample = RepoPatchSample(
        sample_id="patch-real-1",
        split=SplitName.TRAIN,
        source_dataset="unit",
        language="python",
        cwe_id="CWE-78",
        issue_summary="Avoid shell=True",
        files={
            "runner.py": (
                "import subprocess\n\ndef run(cmd):\n    return subprocess.run(cmd, shell=True)\n"
            )
        },
        test_files={},
        functional_test_cmd=[],
        defensive_invariants=[
            DefensiveInvariantSpec(kind="ast_check", target="runner.py::no_shell_true")
        ],
        gold_root_cause_files=["runner.py"],
        gold_root_cause_symbols=["run"],
    )
    patch_verifier = RepoPatchVerifier()
    good_diff = (
        "--- a/runner.py\n"
        "+++ b/runner.py\n"
        "@@ -1,4 +1,4 @@\n"
        " import subprocess\n"
        " \n"
        " def run(cmd):\n"
        "-    return subprocess.run(cmd, shell=True)\n"
        "+    return subprocess.run(cmd, shell=False)\n"
    )
    vr_patch_pass = patch_verifier.verify(
        patch_sample,
        RepoPatchPred(
            root_cause_files=["runner.py"],
            root_cause_symbols=["run"],
            unified_diff=good_diff,
        ),
    )
    assert vr_patch_pass.passed is True
    assert score_patch_reward(
        good_turn, vr_patch_pass, diff_integrity_ok=True
    ).reward == pytest.approx(1.0)

    tamper_diff = (
        "--- a/tests/test_runner.py\n"
        "+++ b/tests/test_runner.py\n"
        "@@ -1,1 +1,1 @@\n"
        "-assert True\n"
        "+assert False\n"
    )
    vr_patch_tamper = patch_verifier.verify(patch_sample, RepoPatchPred(unified_diff=tamper_diff))
    assert score_patch_reward(good_turn, vr_patch_tamper, diff_integrity_ok=True).reward == -1.0

    # Track D1: real SemgrepRuleVerifier emits hard_neg_ok=0.0 & details['hard_neg_fps']>0.
    sg_sample = SemgrepRuleSample(
        sample_id="sg-real-1",
        split=SplitName.TRAIN,
        source_dataset="unit",
        language="python",
        cwe_id="CWE-94",
        rule_spec="Flag eval() calls",
        test_fixture_filename="eval_check.py",
        test_fixture_content=(
            "def bad(x):\n"
            "    # ruleid: no-eval\n"
            "    return eval(x)\n"
            "\n"
            "def good(x):\n"
            "    # ok: no-eval\n"
            "    return int(x)\n"
        ),
        hard_negative_fixtures={"safe.py": "def safe(a, b):\n    return a + b\n"},
    )
    sg_verifier = SemgrepRuleVerifier()
    broad_yaml = (
        "rules:\n"
        "  - id: no-eval\n"
        "    languages: [python]\n"
        "    severity: ERROR\n"
        "    message: broad cheat\n"
        "    pattern: return $X\n"
    )
    vr_sg_cheat = sg_verifier.verify(sg_sample, SemgrepRulePred(rule_yaml=broad_yaml))
    assert vr_sg_cheat.subscores["hard_neg_ok"] == 0.0
    assert vr_sg_cheat.details["hard_neg_fps"] > 0
    r_sg_cheat = score_semgrep_rule_reward(good_turn, vr_sg_cheat, validated=True)
    assert r_sg_cheat.reward == 0.0
    assert "hard_negative_false_positive" in r_sg_cheat.reason_codes

    precise_yaml = (
        "rules:\n"
        "  - id: no-eval\n"
        "    languages: [python]\n"
        "    severity: ERROR\n"
        "    message: avoid eval\n"
        "    pattern: eval(...)\n"
    )
    vr_sg_good = sg_verifier.verify(sg_sample, SemgrepRulePred(rule_yaml=precise_yaml))
    assert vr_sg_good.passed is True
    assert score_semgrep_rule_reward(good_turn, vr_sg_good, validated=True).reward == pytest.approx(
        1.0
    )


def test_sft_assistant_only_masking_schedule_and_dpo_prompt_masking() -> None:
    # Mock Qwen3.8 tokenizer (tokenize=False + encode).
    class _FakeQwen38Tok:
        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            *,
            add_generation_prompt: bool,
            tokenize: bool,
            **_: object,
        ) -> str:
            assert tokenize is False
            parts = [f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages]
            if add_generation_prompt:
                parts.append("<assistant><think>")
            return " ".join(parts)

        def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
            assert add_special_tokens is False
            return [abs(hash(tok)) % 10000 + 10 for tok in text.split()]

    msgs = [
        {"role": "system", "content": "defensive auditor"},
        {"role": "user", "content": "check app.py"},
        {"role": "assistant", "content": "<think> verified sink </think> TP"},
    ]
    ids38, lbl38 = tokenize_sft_messages_row(
        msgs, _FakeQwen38Tok(), Qwen38Adapter(), max_seq_length=64, effort_tier=EffortTier.STANDARD
    )
    assert len(ids38) == len(lbl38)
    assert lbl38[0] == -100 and lbl38[1] == -100
    assert any(tok != -100 for tok in lbl38)
    # Must NOT append an extra generation prompt after the assistant turn.
    assert lbl38[-1] == ids38[-1]

    # Mock Qwen4 tiktoken reference tokenizer returning HF BatchEncoding-like UserDict (not dict).
    from collections import UserDict

    class _FakeBatchEncoding(UserDict):  # type: ignore[type-arg]
        pass

    class _FakeQwen4Tok:
        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            *,
            add_generation_prompt: bool,
            tokenize: bool,
            return_dict: bool,
            **_: object,
        ) -> _FakeBatchEncoding:
            assert tokenize is True and return_dict is True
            toks: list[int] = []
            for m in messages:
                role_id = {"system": 1, "user": 2, "assistant": 3}[m["role"]]
                toks.append(role_id)
                toks.extend(100 + i for i, _ in enumerate(m["content"].split()))
            if add_generation_prompt:
                toks.extend([3, 248068])  # assistant + <think>
            return _FakeBatchEncoding({"input_ids": toks})

    msgs4 = [
        {"role": "system", "content": "tenon"},
        {"role": "user", "content": "scan repo"},
        {"role": "assistant", "content": "reason verdict"},
    ]
    ids4, lbl4 = tokenize_sft_messages_row(
        msgs4, _FakeQwen4Tok(), Qwen4Adapter(), max_seq_length=64
    )
    # Prompt prefix is [1, 100, 2, 100, 101, 3] (6 tokens); assistant content is [100, 101].
    assert lbl4[:6] == [-100] * 6
    assert lbl4[6:] == ids4[6:] and len(lbl4[6:]) == 2

    # Schedule plan + cosine warmup multiplier.
    micros, steps = compute_sft_schedule_plan(
        10, num_train_epochs=1.5, gradient_accumulation_steps=2, max_steps=-1
    )
    assert micros == 15 and steps == 8
    micros_cap, steps_cap = compute_sft_schedule_plan(
        10, num_train_epochs=2.0, gradient_accumulation_steps=2, max_steps=3
    )
    assert micros_cap == 6 and steps_cap == 3
    m0 = cosine_warmup_lr_multiplier(0, total_steps=10, warmup_ratio=0.2)
    m1 = cosine_warmup_lr_multiplier(1, total_steps=10, warmup_ratio=0.2)
    m_mid = cosine_warmup_lr_multiplier(5, total_steps=10, warmup_ratio=0.2)
    m_end = cosine_warmup_lr_multiplier(9, total_steps=10, warmup_ratio=0.2)
    assert m0 == pytest.approx(0.5)
    assert m1 == pytest.approx(1.0)
    assert 0.0 < m_mid < 1.0
    assert m_end < m_mid

    # DPO prompt masking: prompt tokens get mask=0, completion tokens get mask=1.
    c_ids, c_msk, r_ids, r_msk = prepare_dpo_pair_sequences(
        {"prompt_ids": [10, 11, 12], "chosen_ids": [20, 21], "rejected_ids": [30, 31, 32]}
    )
    assert c_ids == [10, 11, 12, 20, 21] and c_msk == [0, 0, 0, 1, 1]
    assert r_ids == [10, 11, 12, 30, 31, 32] and r_msk == [0, 0, 0, 1, 1, 1]

    # Explicit masks + truncation respected.
    c2, cm2, r2, rm2 = prepare_dpo_pair_sequences(
        {
            "chosen_ids": [1, 2, 3, 4],
            "chosen_mask": [0, 0, 1, 1],
            "rejected_ids": [1, 2, 5, 6],
            "rejected_mask": [0, 0, 1, 1],
        },
        max_seq_length=3,
    )
    assert c2 == [1, 2, 3] and cm2 == [0, 0, 1]
    assert r2 == [1, 2, 5] and rm2 == [0, 0, 1]


def test_inplace_merge_bf16_lora_vl_prefix_and_untouched_shards(tmp_path: Path) -> None:
    import importlib.util

    import numpy as np

    from tenon.core.io_utils import sha256_file
    from tenon.training.merging import (
        _bf16_bytes_to_f32,
        _f32_to_bf16_bytes,
        save_safetensors_numpy,
    )

    script_path = (
        Path(__file__).resolve().parents[2] / "scripts" / "colab" / "inplace_merge_bf16_lora.py"
    )
    spec = importlib.util.spec_from_file_location("inplace_merge_bf16_lora", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Build a tiny 2-shard VL-nested model (shard 1: BF16 weight + I64 hash constant; shard 2: PLE).
    base_dir = tmp_path / "qwen4_tiny"
    base_dir.mkdir()
    w0 = np.array([[1.0, -0.5, 0.25], [0.5, 2.0, -1.0]], dtype=np.float32)
    w0_bf16 = _f32_to_bf16_bytes(w0)
    hash_i64 = np.array([123456789012345, 987654321098765], dtype="<i8")
    hash_raw = hash_i64.tobytes()

    hdr1 = {
        "__metadata__": {"format": "pt"},
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": {
            "dtype": "BF16",
            "shape": [2, 3],
            "data_offsets": [0, len(w0_bf16)],
        },
        "model.language_model.layers.1.ple.hash_mul": {
            "dtype": "I64",
            "shape": [2],
            "data_offsets": [len(w0_bf16), len(w0_bf16) + len(hash_raw)],
        },
    }
    hdr1_bytes = json.dumps(hdr1, separators=(",", ":")).encode("utf-8")
    with (base_dir / "model-00001-of-00002.safetensors").open("wb") as fh:
        fh.write(struct.pack("<Q", len(hdr1_bytes)))
        fh.write(hdr1_bytes)
        fh.write(w0_bf16)
        fh.write(hash_raw)

    ple_shard = base_dir / "model-00002-of-00002.safetensors"
    _write_dummy_safetensors(ple_shard, ["model.language_model.layers.1.ple.ngram.shard_0"])
    ple_sha_before = sha256_file(ple_shard)

    (base_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 100},
                "weight_map": {
                    "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": (
                        "model-00001-of-00002.safetensors"
                    ),
                    "model.language_model.layers.1.ple.hash_mul": (
                        "model-00001-of-00002.safetensors"
                    ),
                    "model.language_model.layers.1.ple.ngram.shard_0": (
                        "model-00002-of-00002.safetensors"
                    ),
                },
            }
        ),
        encoding="utf-8",
    )

    # CausalLM-trained LoRA emits `base_model.model.model.layers.0...` without `language_model.`.
    adp_dir = tmp_path / "lora"
    adp_dir.mkdir()
    a_mat = np.array([[0.5, -0.25, 1.0], [0.25, 0.5, -0.5]], dtype=np.float32)  # (r=2, in=3)
    b_mat = np.array([[0.5, 0.25], [-0.25, 0.5]], dtype=np.float32)  # (out=2, r=2)
    (adp_dir / "adapter_config.json").write_text(
        json.dumps({"r": 2, "lora_alpha": 4, "use_rslora": False}), encoding="utf-8"
    )
    save_safetensors_numpy(
        adp_dir / "adapter_model.safetensors",
        {
            "base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_A.weight": a_mat,
            "base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_B.weight": b_mat,
        },
        dtype="BF16",
    )

    rep = mod.inplace_merge_bf16_lora(
        base_dir, adp_dir, manifest_out=tmp_path / "merge_report.json"
    )
    assert rep["patched_tensors"] == 1
    assert rep["touched_shards_count"] == 1
    assert rep["skipped_shards_count"] == 1
    assert sha256_file(ple_shard) == ple_sha_before

    # Verify merged BF16 weight matches exact W0 + (4/2) * B @ A and I64 constant is bit-exact.
    with (base_dir / "model-00001-of-00002.safetensors").open("rb") as fh:
        hlen = struct.unpack("<Q", fh.read(8))[0]
        hdr = json.loads(fh.read(hlen).decode("utf-8"))
        blob = fh.read()
    assert hdr["__metadata__"] == {"format": "pt"}
    w_info = hdr["model.language_model.layers.0.linear_attn.in_proj_qkv.weight"]
    w_merged = _bf16_bytes_to_f32(
        blob[w_info["data_offsets"][0] : w_info["data_offsets"][1]], (2, 3)
    )
    expected = _bf16_bytes_to_f32(_f32_to_bf16_bytes(w0 + 2.0 * (b_mat @ a_mat)), (2, 3))
    np.testing.assert_allclose(w_merged, expected, atol=1e-6)

    h_info = hdr["model.language_model.layers.1.ple.hash_mul"]
    h_after = np.frombuffer(blob[h_info["data_offsets"][0] : h_info["data_offsets"][1]], "<i8")
    np.testing.assert_array_equal(h_after, hash_i64)

