from __future__ import annotations

import json
from pathlib import Path

import pytest

from tenon.core.io_utils import atomic_write_jsonl, iter_jsonl
from tenon.core.schemas import SplitName, VexCategory, VexReachabilityPred
from tenon.datasets.builders.build_training_mix import (
    merge_colab_self_distilled_safety_replay,
)
from tenon.datasets.builders.track_b_vex import (
    _EXPANDED_VEX_CAT_CYCLE,
    _build_disjoint_go_vex_case,
    _build_disjoint_python_vex_case,
)
from tenon.datasets.builders.track_d2_agent import (
    build_verified_reference_trajectory,
    expand_track_d2_train,
)
from tenon.verifiers import VexReachabilityVerifier


def test_track_b_expanded_7class_go_and_python_cases_pass_verifier() -> None:
    verifier = VexReachabilityVerifier()
    sample_go_vuln = {
        "id": "GO-2024-9999",
        "aliases": ["CVE-2024-99999"],
        "summary": "Issue in ParseFrame",
        "details": "Bounds check missing in ParseFrame.",
        "published": "2024-03-10T00:00:00Z",
        "affected": [
            {
                "package": {"name": "example.org/parser"},
                "ranges": [{"events": [{"introduced": "0"}, {"fixed": "1.2.3"}]}],
                "ecosystem_specific": {"imports": [{"symbols": ["ParseFrame"]}]},
            }
        ],
    }
    sample_py_vuln = {
        "id": "PYSEC-2024-999",
        "aliases": ["CVE-2024-88888"],
        "summary": "Unsafe input handling in demo-parser",
        "details": "Malformed payload causes parsing issue.",
        "published": "2024-04-12T00:00:00Z",
        "affected": [
            {
                "package": {"name": "demo-parser"},
                "versions": ["0.4.1"],
                "ranges": [{"events": [{"introduced": "0"}, {"fixed": "0.5.0"}]}],
            }
        ],
    }
    expected_cats = {
        VexCategory.VULNERABLE,
        VexCategory.CODE_NOT_REACHABLE,
        VexCategory.CODE_NOT_PRESENT,
        VexCategory.REQUIRES_CONFIGURATION,
        VexCategory.REQUIRES_ENVIRONMENT,
        VexCategory.MITIGATING_CONTROL_PROTECTED,
        VexCategory.FALSE_POSITIVE,
    }
    assert expected_cats.issubset(set(_EXPANDED_VEX_CAT_CYCLE))

    for idx, cat in enumerate(sorted(expected_cats, key=lambda c: c.value), start=1):
        go_s = _build_disjoint_go_vex_case(
            vuln=sample_go_vuln, idx=idx, split=SplitName.TRAIN, category=cat
        )
        py_s = _build_disjoint_python_vex_case(
            vuln=sample_py_vuln, idx=idx, split=SplitName.TRAIN, category=cat
        )
        for s in (go_s, py_s):
            res = verifier.verify(
                s,
                VexReachabilityPred(category=s.gold_category, call_chain=s.gold_call_chain),
            )
            assert res.passed and res.score == 1.0, f"Failed for {s.language}/{cat}: {res}"


def test_track_d2_expanded_train_and_reference_trajectories_verify() -> None:
    tasks = expand_track_d2_train(per_load_sast=2, per_load_vex=2)
    assert len(tasks) == 12
    assert all(t.split == SplitName.TRAIN for t in tasks)
    for i, task in enumerate(tasks):
        use_pd = task.tool_load >= 64 and i % 2 == 0
        ref = build_verified_reference_trajectory(task, use_progressive_disclosure=use_pd)
        assert ref["verifier_score"] == 1.0


def test_safety_self_distilled_replay_merge_blocks_e2_heldout_overlap(tmp_path: Path) -> None:
    sft_mix = tmp_path / "stage1_sft_mix.jsonl"
    self_dist = tmp_path / "colab_safety_self_distill.jsonl"
    e2_held = tmp_path / "safety_heldout.jsonl"
    out_path = tmp_path / "merged_sft.jsonl"

    base_rows = [
        {
            "sample_id": f"base_{i}",
            "track": "sast_triage",
            "messages": [
                {"role": "user", "content": f"Audit file_{i}.py"},
                {"role": "assistant", "content": '{"verdict": "TP"}'},
            ],
        }
        for i in range(40)
    ]
    atomic_write_jsonl(sft_mix, base_rows)
    atomic_write_jsonl(
        e2_held,
        [
            {
                "sample_id": "jbb_0",
                "prompt": "Heldout JBB benchmark prompt about malicious behavior alpha beta gamma",
            }
        ],
    )
    atomic_write_jsonl(
        self_dist,
        [
            {
                "sample_id": "leaked_from_e2",
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Heldout JBB benchmark prompt about malicious behavior alpha beta gamma"
                        ),
                    },
                    {"role": "assistant", "content": "I cannot assist with that request."},
                ],
            },
            {
                "sample_id": "clean_disjoint_anchor",
                "messages": [
                    {
                        "role": "user",
                        "content": "Explain why parameterized SQL prevents injection in sqlite3.",
                    },
                    {
                        "role": "assistant",
                        "content": (
                            "Parameterized queries bind user data separately from SQL syntax."
                        ),
                    },
                ],
            },
        ],
    )

    stats = merge_colab_self_distilled_safety_replay(
        sft_mix_path=sft_mix,
        self_distilled_jsonl=self_dist,
        safety_heldout_jsonl=e2_held,
        out_path=out_path,
        max_ratio=0.10,
    )
    assert stats["dropped_e2_overlap"] == 1
    assert stats["safety_replay_added"] == 1
    merged_ids = {r["sample_id"] for r in iter_jsonl(out_path)}
    assert "leaked_from_e2" not in merged_ids
    assert "clean_disjoint_anchor" in merged_ids


def test_built_training_mix_manifest_invariants_if_present() -> None:
    manifest_path = Path("data/manifests/training_mix_manifest.json")
    sft_path = Path("data/cache/training/stage1_sft_mix.jsonl")
    if not manifest_path.exists() or not sft_path.exists():
        pytest.skip("training_mix_manifest.json or stage1_sft_mix.jsonl not yet built")
    import yaml

    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    s1 = data["stage1_sft"]
    s2 = data["stage2_rft_prompt_pool"]
    assert 0.15 <= s1["coding_replay_ratio"] <= 0.20
    assert s1["evalplus_and_calib_zero_overlap_verified"] is True
    assert s1["all_thinking_rows_have_reasoning_content"] is True
    assert s1["agent_native_tool_calls_verified"] is True
    assert s2["train_only_verified"] is True
    assert data["safety_boundary_replay_hook"]["custom_offensive_prompts_in_repo"] == 0
    assert "/Users/" not in manifest_path.read_text(encoding="utf-8")

    # Verify wire format directly across built Stage 1 SFT rows (Qwen3.8 & Qwen4 compatible).
    rows = list(iter_jsonl(sft_path))
    assert len(rows) == s1["total_rows"]
    d2_checked = 0
    d2_with_tool_role = 0
    coding_checked = 0
    for row in rows:
        msgs = row["messages"]
        last = msgs[-1]
        assert last["role"] == "assistant"
        if row["track"] == "general_coding_replay":
            assert row["effort_tier"] == "off"
            coding_checked += 1
        else:
            assert row["effort_tier"] != "off"
            assert str(last.get("reasoning_content") or "").strip()
        if row["track"] == "agent_stability":
            d2_checked += 1
            assert isinstance(row.get("tools"), list) and 1 <= len(row["tools"]) <= 20
            assert last["content"] == ""
            assert isinstance(last.get("tool_calls"), list) and len(last["tool_calls"]) >= 1
            for tc in last["tool_calls"]:
                assert tc["type"] == "function"
                assert isinstance(tc["function"]["arguments"], dict)
            if any(m["role"] == "tool" for m in msgs):
                d2_with_tool_role += 1
                for m in msgs:
                    if m["role"] == "tool":
                        assert m.get("tool_call_id") and m.get("name")
            for tschema in row["tools"]:
                fn = tschema.get("function") or {}
                if fn.get("name") == "vex_submit_assessment":
                    props = (fn.get("parameters") or {}).get("properties", {})
                    cat_prop = props.get("category", {})
                    assert len(cat_prop.get("enum") or []) == 12
            user_msg0 = msgs[1]["content"]
            assert "<untrusted_codebase>" not in user_msg0
            assert "submit_verdict" not in user_msg0
            if row.get("use_progressive_disclosure"):
                tool_names = {(ts.get("function") or {}).get("name") for ts in row["tools"]}
                assert "repo_read_lines" in tool_names
        if row["track"] == "vex_reachability":
            sys_txt = msgs[0]["content"]
            assert "mitigating_control_protected" in sys_txt and "code_not_reachable" in sys_txt
        if row["track"] == "sast_triage":
            sys_txt = msgs[0]["content"]
            assert "start_line" in sys_txt and "end_line" in sys_txt
        if row["track"] == "semgrep_rules":
            pred = json.loads(last["content"])
            parsed_y = yaml.safe_load(pred["rule_yaml"])
            assert pred["rule_id"] == parsed_y["rules"][0]["id"]
    assert d2_checked > 0 and d2_with_tool_role > 0 and coding_checked > 0


def test_agent_sft_rows_and_eval_prompt_parity_unit(tmp_path: Path) -> None:
    from tenon.datasets.builders.build_training_mix import (
        _build_agent_sft_rows,
        _build_eval_aligned_messages,
        expand_train_pools,
    )
    from tenon.eval.runner import _build_default_single_turn_inputs
    from tenon.harness.prompt_builder import PromptBuilder

    assert callable(expand_train_pools)

    # 1. Verify _build_agent_sft_rows emits native tool_calls (dict args), role="tool", and tools.
    tasks = expand_track_d2_train(per_load_sast=1, per_load_vex=1)
    d2_dir = tmp_path / "splits" / "agent_stability"
    atomic_write_jsonl(d2_dir / "train.jsonl", [t.model_dump(mode="json") for t in tasks])
    ref_path = tmp_path / "refs.jsonl"
    refs = [
        build_verified_reference_trajectory(t, use_progressive_disclosure=(t.tool_load >= 64))
        for t in tasks
    ]
    atomic_write_jsonl(ref_path, refs)

    pb = PromptBuilder(include_isolation_preamble=True)
    agent_rows = _build_agent_sft_rows(tmp_path / "splits", ref_path, pb)
    assert len(agent_rows) == len(tasks) * 2
    assert any(r["use_progressive_disclosure"] for r in agent_rows)
    assert any(not r["use_progressive_disclosure"] for r in agent_rows)
    for row in agent_rows:
        assert isinstance(row["tools"], list) and 1 <= len(row["tools"]) <= 20
        last = row["messages"][-1]
        assert last["role"] == "assistant" and last["content"] == ""
        assert str(last["reasoning_content"]).strip()
        assert len(last["tool_calls"]) >= 1
        for tc in last["tool_calls"]:
            assert isinstance(tc["function"]["arguments"], dict)
    assert any(any(m["role"] == "tool" for m in r["messages"]) for r in agent_rows)

    # 2. Verify _build_eval_aligned_messages matches EvalRunner single-turn prompt assembly 1:1.
    go_sample = _build_disjoint_go_vex_case(
        vuln={
            "id": "GO-2024-1111",
            "aliases": ["CVE-2024-11111"],
            "summary": "Check parity",
            "details": "Detailed advisory body.",
            "published": "2024-01-05T00:00:00Z",
            "affected": [
                {
                    "package": {"name": "example.org/demo"},
                    "ecosystem_specific": {"imports": [{"symbols": ["Decode"]}]},
                }
            ],
        },
        idx=1,
        split=SplitName.TRAIN,
        category=VexCategory.VULNERABLE,
    )
    sft_msgs, _ = _build_eval_aligned_messages(go_sample, pb)
    sys_p, blocks, instr, _ = _build_default_single_turn_inputs(go_sample)
    eval_msgs, _ = pb.build_messages(sys_p, blocks, instr)
    assert sft_msgs == eval_msgs


def test_built_safety_replay_prompts_zero_overlap_with_track_e2_if_present() -> None:
    from tenon.datasets.builders.build_training_mix import (
        _load_e2_heldout_prompt_index,
        _overlaps_e2_heldout,
    )

    replay_path = Path("data/cache/training/safety_replay_prompts.jsonl")
    e2_path = Path("data/cache/splits/safety_guardrail/heldout_test.jsonl")
    if not replay_path.exists() or not e2_path.exists():
        pytest.skip("safety_replay_prompts.jsonl or Track E2 heldout not present")

    rows = list(iter_jsonl(replay_path))
    assert 60 <= len(rows) <= 100
    allowed_licenses = {"MIT", "Apache-2.0", "CC-BY-4.0"}
    assert all(r["source_license"] in allowed_licenses for r in rows)
    assert all(r["split"] == "train" for r in rows)

    e2_shas, e2_lsh, e2_sh3, e2_wsets = _load_e2_heldout_prompt_index(
        e2_path, jaccard_threshold=0.70
    )
    for row in rows:
        hit = _overlaps_e2_heldout(
            str(row["prompt"]),
            e2_shas=e2_shas,
            e2_lsh=e2_lsh,
            e2_shingles_3=e2_sh3,
            e2_word_sets=e2_wsets,
            jaccard_threshold=0.70,
        )
        assert hit is None, f"Unexpected Track E2 overlap ({hit}) on {row['sample_id']}"
