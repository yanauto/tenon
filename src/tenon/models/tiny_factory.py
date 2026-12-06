from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

COLAB_GPU_ENV_VAR = "TENON_ALLOW_COLAB_GPU_TESTS"


def ensure_colab_gpu_allowed() -> None:
    # Enforce hard execution boundary: zero local PyTorch model execution on Mac.
    if os.environ.get(COLAB_GPU_ENV_VAR) != "1":
        raise RuntimeError(
            "Tiny isomorphic model instantiation/execution is restricted to Google Colab GPU VMs. "
            f"Set {COLAB_GPU_ENV_VAR}=1 on Colab only — NEVER run model forward/backward locally."
        )


def tiny_dense_config_dict() -> dict[str, Any]:
    """4-layer 3:1 hybrid dense config isomorphic to Qwen/Qwen3.8-27B (qwen3_5_text)."""
    return {
        "model_type": "qwen3_5_text",
        "vocab_size": 1024,
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 4,
        "full_attention_interval": 4,
        "layer_types": [
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
        ],
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 32,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_value_head_dim": 32,
        "attn_output_gate": True,
        "output_gate_type": "swish",
        "mamba_ssm_dtype": "float32",
        "partial_rotary_factor": 0.25,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 2048,
        "tie_word_embeddings": False,
        "use_cache": True,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0,
    }


def tiny_moe_config_dict() -> dict[str, Any]:
    """4-layer 3:1 hybrid MoE+PLE+QSA+HC config isomorphic to Qwen/Qwen4-35B-A3B."""
    return {
        "model_type": "qwen4_moe_text",
        "vocab_size": 1024,
        "hidden_size": 128,
        "num_hidden_layers": 4,
        "full_attention_interval": 4,
        "layer_types": [
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
        ],
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 32,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_value_head_dim": 32,
        "indexer_budget": 64,
        "indexer_compress_ratio": 4,
        "indexer_head_dim": 16,
        "indexer_kv_heads": 1,
        "indexer_n_heads": 2,
        "hc_count": 4,
        "hc_lowrank": 32,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 64,
        "shared_expert_intermediate_size": 64,
        "router_aux_loss_coef": 0.001,
        "ple_layer_ids": [2],
        "ple_embed_dim": 128,
        "ple_conv_kernel_size": 4,
        "ngram_size": 3,
        "ngram_vocab_size_base": 2048,
        "heads_per_ngram": 4,
        "make_ngram_vocab_size_divisible_by": 16,
        "split_ngram_parts": 4,
        "output_gate_type": "sigmoid",
        "mamba_ssm_dtype": "float32",
        "partial_rotary_factor": 0.25,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 2048,
        "tie_word_embeddings": False,
        "use_cache": True,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0,
    }


def create_tiny_isomorphic_model(
    topology: Literal["dense", "moe"],
    output_dir: str | Path | None = None,
    *,
    dtype: str = "bfloat16",
    seed: int = 42,
) -> Any:
    """Instantiate (and optionally save) a tiny isomorphic CausalLM on Colab GPU only."""
    ensure_colab_gpu_allowed()
    import torch
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM

    torch.manual_seed(seed)
    torch_dtype = getattr(torch, dtype)

    if topology == "dense":
        cfg = Qwen3_5TextConfig(**tiny_dense_config_dict())
        model = Qwen3_5ForCausalLM(cfg).to(dtype=torch_dtype)
    elif topology == "moe":
        cfg = Qwen4MoeTextConfig(**tiny_moe_config_dict())
        model = Qwen4MoeForCausalLM(cfg).to(dtype=torch_dtype)
    else:
        raise ValueError(f"Unsupported topology '{topology}'; expected 'dense' or 'moe'")

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(out, safe_serialization=True)
    return model
