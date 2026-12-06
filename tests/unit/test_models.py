from __future__ import annotations

import pytest

from tenon.core.interfaces import ModelAdapter
from tenon.core.schemas import EffortTier
from tenon.models import (
    Qwen4Adapter,
    Qwen38Adapter,
    create_tiny_isomorphic_model,
    get_adapter,
    list_adapters,
    tiny_dense_config_dict,
    tiny_moe_config_dict,
)


def test_registry_and_protocol_conformance() -> None:
    names = list_adapters()
    assert {"qwen38-27b", "qwen4-35b-a3b"}.issubset(set(names))
    a38 = get_adapter("Qwen/Qwen3.8-27B")
    a4 = get_adapter("Qwen/Qwen4-35B-A3B")
    assert isinstance(a38, ModelAdapter)
    assert isinstance(a4, ModelAdapter)
    assert isinstance(a38, Qwen38Adapter)
    assert isinstance(a4, Qwen4Adapter)
    assert a38.spec.adapter_output_name == "Qwen3.8-27B-Tenon"
    assert a4.spec.adapter_output_name == "Qwen4-35B-A3B-Tenon"

    with pytest.raises(KeyError):
        get_adapter("unknown/nonexistent-model")


def test_canonical_effort_tier_isolation() -> None:
    a38 = Qwen38Adapter()
    a4 = Qwen4Adapter()

    # Qwen3.8 accepts only ('xhigh', 'medium', 'low'); must never emit 'high' or 'off'.
    assert a38.resolve_reasoning_effort(EffortTier.EXPLORE) == {
        "enable_thinking": True,
        "reasoning_effort": "low",
    }
    assert a38.resolve_reasoning_effort(EffortTier.STANDARD) == {
        "enable_thinking": True,
        "reasoning_effort": "medium",
    }
    assert a38.resolve_reasoning_effort(EffortTier.DEEP) == {
        "enable_thinking": True,
        "reasoning_effort": "xhigh",
    }
    assert a38.resolve_reasoning_effort(EffortTier.OFF) == {"enable_thinking": False}

    # Qwen4 accepts ('xhigh', 'high', 'low', 'off') / vLLM 'none'; must never emit 'medium'.
    assert a4.resolve_reasoning_effort(EffortTier.EXPLORE) == {"reasoning_effort": "low"}
    assert a4.resolve_reasoning_effort(EffortTier.STANDARD) == {"reasoning_effort": "high"}
    assert a4.resolve_reasoning_effort(EffortTier.DEEP) == {"reasoning_effort": "xhigh"}
    assert a4.resolve_reasoning_effort(EffortTier.OFF, for_vllm_api=False) == {
        "reasoning_effort": "off"
    }
    assert a4.resolve_reasoning_effort(EffortTier.OFF, for_vllm_api=True) == {
        "reasoning_effort": "none"
    }


def test_tool_response_mapping_and_chat_encoding() -> None:
    a38 = Qwen38Adapter()
    a4 = Qwen4Adapter()

    m38 = a38.map_tool_response_message("c1", "read_file", "line1")
    assert m38["role"] == "user"
    assert "<tool_response>" in m38["content"]

    m4 = a4.map_tool_response_message("c1", "read_file", "line1")
    assert m4["role"] == "tool"
    assert m4["tool_call_id"] == "c1"
    assert m4["name"] == "read_file"

    msgs = [{"role": "user", "content": "Audit auth.py"}]
    enc38 = a38.encode_messages(msgs, effort_tier=EffortTier.STANDARD)
    enc4 = a4.encode_messages(msgs, effort_tier=EffortTier.STANDARD)
    assert enc38.text is not None and "medium" in enc38.text
    assert enc4.text is not None and "high" in enc4.text
    assert enc38.prompt_sha256 != enc4.prompt_sha256


def test_qwen_output_parser_think_and_xml_tool_calls() -> None:
    a4 = Qwen4Adapter()
    raw = (
        "<think>\nCheck SQL query parameterization in db.py.\n</think>\n"
        "Inspecting symbol.\n"
        "<tool_call>\n<function=read_file_lines>\n"
        "<parameter=path>\nsrc/db.py\n</parameter>\n"
        "<parameter=start_line>\n10\n</parameter>\n"
        "</function>\n</tool_call>"
    )
    parsed = a4.parse_output(raw)
    assert parsed.think_closed is True
    assert "parameterization" in parsed.think_text
    assert parsed.think_tokens > 0
    assert parsed.content == "Inspecting symbol."
    assert len(parsed.tool_calls) == 1
    assert parsed.tool_calls[0].name == "read_file_lines"
    assert parsed.tool_calls[0].arguments == {"path": "src/db.py", "start_line": 10}
    assert isinstance(parsed.tool_calls[0].arguments["start_line"], int)

    unclosed = a4.parse_output("<think>\nStill thinking without close")
    assert unclosed.think_closed is False
    assert unclosed.content == ""


def test_lora_targets_and_loader_invariants() -> None:
    a38 = Qwen38Adapter()
    a4 = Qwen4Adapter()

    p38 = a38.default_lora_targets(round_idx=1)
    assert {"in_proj_qkv", "in_proj_z", "out_proj", "q_proj", "gate_proj"}.issubset(
        set(p38.target_modules)
    )
    assert a38.training_loader_kwargs()["causal_lm_class"] == "Qwen3_5ForCausalLM"

    p4 = a4.default_lora_targets(round_idx=1)
    assert {"in_proj_qkv", "in_proj_z", "out_proj", "q_proj", "gate_proj"}.issubset(
        set(p4.target_modules)
    )
    assert "mlp.experts." in p4.frozen_patterns
    assert "mlp.gate." in p4.frozen_patterns
    assert "ple.ple_embedding." in p4.frozen_patterns

    l4 = a4.training_loader_kwargs()
    assert l4["attn_implementation"] == "sdpa"
    assert l4["packing"] is False
    assert l4["bnb_4bit_supported"] is False
    assert l4["max_download_workers"] == 4
    assert l4["dataset_num_proc"] == 1

    serve4 = a4.vllm_serve_args(precision="fp8", adapter_path="/content/adapter")
    assert "--language-model-only" in serve4
    assert "--enable-lora" in serve4
    assert "--reasoning-parser" in serve4 and "qwen4" in serve4


def test_tiny_factory_blocks_local_mac_execution_and_configs_match_3to1_ratio() -> None:
    dense_cfg = tiny_dense_config_dict()
    moe_cfg = tiny_moe_config_dict()
    assert dense_cfg["layer_types"] == [
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
    ]
    assert moe_cfg["layer_types"] == dense_cfg["layer_types"]
    assert moe_cfg["ple_layer_ids"] == [2]
    assert moe_cfg["hc_count"] == 4
    assert moe_cfg["num_experts"] == 8

    # Strictly refuse local PyTorch model instantiation without TENON_ALLOW_COLAB_GPU_TESTS=1.
    with pytest.raises(RuntimeError, match="Google Colab GPU"):
        create_tiny_isomorphic_model("dense")
    with pytest.raises(RuntimeError, match="Google Colab GPU"):
        create_tiny_isomorphic_model("moe")
