"""Colab GPU smoke test for tiny isomorphic Dense (Qwen3.8) & MoE+PLE (Qwen4) topologies.

Run ONLY on Google Colab GPU (T4/L4):
    TENON_ALLOW_COLAB_GPU_TESTS=1 pytest -v -m colab_gpu tests/colab_smoke/test_e2e_tiny_models.py
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tenon.core.schemas import RunManifest
from tenon.models import Qwen4Adapter, Qwen38Adapter, create_tiny_isomorphic_model
from tenon.training import (
    DrGRPOConfig,
    RFTConfig,
    SFTJobConfig,
    attach_tenon_lora,
    export_adapter_bundle,
    run_dr_grpo_step,
    run_offline_dpo_step,
    run_sft_loop_on_model,
)


@pytest.mark.colab_gpu
@pytest.mark.parametrize("topology", ["dense", "moe"])
def test_tiny_isomorphic_sft_rft_grpo_and_export(topology: str, tmp_path: Path) -> None:
    import torch
    from peft import PeftModel
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    adapter = Qwen38Adapter() if topology == "dense" else Qwen4Adapter()
    base_dir = tmp_path / f"base_{topology}"
    model = create_tiny_isomorphic_model(topology, output_dir=base_dir, dtype="bfloat16", seed=42)

    # For Qwen4 MoE, test explicit PLE CPU placement matching _no_placement_params behavior.
    model = model.to(device)
    if topology == "moe":
        no_place = getattr(model, "_no_placement_params", [])
        assert any("ngram_embedding" in p for p in no_place)
        ple_emb = model.model.layers[1].ple.ple_embedding.ngram_embedding
        ple_emb.to("cpu")
        assert ple_emb.weight.device.type == "cpu"

    peft_model, param_stats = attach_tenon_lora(model, adapter, round_idx=1)
    assert param_stats["trainable_params"] > 0

    # Verify frozen invariants on MoE: 3D experts, router gate, and PLE n-gram table stay frozen.
    if topology == "moe":
        for name, param in peft_model.named_parameters():
            if any(k in name for k in ("mlp.experts", "mlp.gate", "ple.ple_embedding")):
                assert not param.requires_grad, f"Forbidden parameter trainable: {name}"

    torch.manual_seed(123)
    batches = []
    for _ in range(2):
        ids = torch.randint(4, 512, (1, 32), dtype=torch.long)
        labels = ids.clone()
        labels[:, :8] = -100
        batches.append({"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": labels})

    sft_dir = tmp_path / f"sft_{topology}"
    sft_cfg = SFTJobConfig(
        model_name=adapter.spec.name,
        max_seq_length=64,
        max_steps=2,
        learning_rate=1e-3,
        gradient_accumulation_steps=1,
        gradient_checkpointing=True,
        chunk_ce_size=32,
        optim="adamw_torch",
    )
    sft_res = run_sft_loop_on_model(
        peft_model, adapter, batches, config=sft_cfg, output_dir=sft_dir
    )
    assert sft_res["steps"] == 2
    assert all(g > 0.0 for g in sft_res["grad_norms"])

    # Verify Stage 2B Dr. GRPO step with zero-VRAM disable_adapter() KL anchoring.
    opt = torch.optim.AdamW([p for p in peft_model.parameters() if p.requires_grad], lr=5e-4)
    grp_ids = [torch.randint(4, 512, (1, 24), dtype=torch.long) for _ in range(4)]
    grp_masks = [
        torch.cat(
            [torch.zeros((1, 8), dtype=torch.long), torch.ones((1, 16), dtype=torch.long)], dim=1
        )
        for _ in range(4)
    ]
    grpo_res = run_dr_grpo_step(
        peft_model,
        opt,
        grp_ids,
        grp_masks,
        [1.0, 0.0, 0.8, 0.0],
        config=DrGRPOConfig(kl_beta=0.02, max_completion_len=64),
    )
    assert not grpo_res["skipped_zero_variance"]
    assert grpo_res["grad_norm"] > 0.0
    assert grpo_res["kl"] >= 0.0

    # Verify Stage 2A offline DPO step with disable_adapter() reference logprobs.
    dpo_res = run_offline_dpo_step(
        peft_model,
        opt,
        grp_ids[0],
        grp_masks[0],
        grp_ids[1],
        grp_masks[1],
        config=RFTConfig(dpo_beta=0.1),
    )
    assert dpo_res["grad_norm"] >= 0.0

    # Save, audit PEFT/vLLM parity, export auditable bundle, and verify reload numerical parity.
    final_raw = tmp_path / f"final_raw_{topology}"
    peft_model.save_pretrained(final_raw, safe_serialization=True)
    bundle_dir, parity = export_adapter_bundle(
        final_raw,
        tmp_path / f"bundle_{topology}",
        adapter=adapter,
        run_manifest=RunManifest(
            run_id=f"smoke-{topology}",
            kind="train",
            model_id=adapter.spec.repo_id,
            model_revision=adapter.spec.revision_sha,
            adapter_name=adapter.spec.adapter_output_name,
        ),
    )
    assert parity.passed is True

    peft_model.eval()
    probe_ids = torch.randint(4, 512, (1, 16), dtype=torch.long, device=device)
    with torch.no_grad():
        logits_orig = peft_model(input_ids=probe_ids, use_cache=False).logits

    cls = Qwen3_5ForCausalLM if topology == "dense" else Qwen4MoeForCausalLM
    reloaded_base = cls.from_pretrained(base_dir, torch_dtype=torch.bfloat16).to(device)
    if topology == "moe":
        reloaded_base.model.layers[1].ple.ple_embedding.ngram_embedding.to("cpu")
    reloaded = PeftModel.from_pretrained(reloaded_base, bundle_dir).eval()
    with torch.no_grad():
        logits_reloaded = reloaded(input_ids=probe_ids, use_cache=False).logits

    max_diff = float((logits_orig - logits_reloaded).abs().max().item())
    assert max_diff < 1e-2, f"Reload parity drift too large: {max_diff}"
