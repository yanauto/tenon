from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from tenon.models.tiny_factory import ensure_colab_gpu_allowed
from tenon.training.rewards import balance_rft_trajectories, compute_dr_grpo_advantages


class RFTConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    min_reward: float = Field(default=0.75, ge=0.0)
    max_per_repo: int = Field(default=12, ge=1)
    max_per_cwe: int = Field(default=40, ge=1)
    dpo_beta: float = Field(default=0.1, gt=0.0)
    dpo_margin_min: float = Field(default=0.35, gt=0.0)
    learning_rate: float = Field(default=1e-5, gt=0.0)
    max_grad_norm: float = Field(default=1.0, gt=0.0)
    chunk_ce_size: int = Field(default=512, ge=32)
    seed: int = 42


class DrGRPOConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kl_beta: float = Field(default=0.02, ge=0.0, le=0.2)
    clip_eps: float = Field(default=0.2, gt=0.0, le=0.5)
    max_completion_len: int = Field(default=2048, ge=16)
    learning_rate: float = Field(default=5e-6, gt=0.0)
    max_grad_norm: float = Field(default=1.0, gt=0.0)
    chunk_ce_size: int = Field(default=512, ge=32)


def filter_verified_trajectories(
    candidates: list[dict[str, Any]],
    *,
    config: RFTConfig,
) -> list[dict[str, Any]]:
    """Keep only fully verified, loop-free, non-collapsed positive trajectories with quotas."""
    passing: list[dict[str, Any]] = []
    for row in candidates:
        if not row.get("passed", False):
            continue
        if not row.get("think_closed", True):
            continue
        if int(row.get("loops_intercepted", 0) or 0) > 0:
            continue
        if float(row.get("reward", 0.0)) < config.min_reward:
            continue
        passing.append(row)
    return balance_rft_trajectories(
        passing,
        max_per_repo=config.max_per_repo,
        max_per_cwe=config.max_per_cwe,
        seed=config.seed,
    )


def build_dpo_pairs(
    candidates: list[dict[str, Any]],
    *,
    min_reward_margin: float = 0.35,
) -> list[dict[str, Any]]:
    """Pair verified winning trajectory with hard-negative failing trajectory per sample_id."""
    by_sample: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in candidates:
        sid = str(row.get("sample_id") or "")
        if sid:
            by_sample[sid].append(row)

    pairs: list[dict[str, Any]] = []
    for sid, rows in sorted(by_sample.items()):
        positives = [r for r in rows if r.get("passed") and r.get("think_closed", True)]
        negatives = [r for r in rows if not r.get("passed")]
        if not positives or not negatives:
            continue
        chosen = max(positives, key=lambda r: float(r.get("reward", 0.0)))
        # Prefer high-plausibility non-degenerate failures over trivial empty outputs.
        rejected = max(negatives, key=lambda r: float(r.get("reward", -1.0)))
        margin = float(chosen.get("reward", 0.0)) - float(rejected.get("reward", 0.0))
        if margin < min_reward_margin:
            continue
        pairs.append(
            {
                "sample_id": sid,
                "prompt_ids": chosen.get("prompt_ids"),
                "chosen_ids": chosen.get("completion_ids"),
                "rejected_ids": rejected.get("completion_ids"),
                "chosen_reward": float(chosen.get("reward", 0.0)),
                "rejected_reward": float(rejected.get("reward", 0.0)),
                "margin": round(margin, 6),
            }
        )
    return pairs


def prepare_dpo_pair_sequences(
    pair: dict[str, Any],
    *,
    max_seq_length: int | None = None,
) -> tuple[list[int], list[int], list[int], list[int]]:
    """Build (chosen_ids, chosen_mask, rejected_ids, rejected_mask) masking prompt tokens to 0."""
    if pair.get("chosen_mask") is not None and pair.get("rejected_mask") is not None:
        c_ids = [int(t) for t in pair["chosen_ids"]]
        c_mask = [int(m) for m in pair["chosen_mask"]]
        r_ids = [int(t) for t in pair["rejected_ids"]]
        r_mask = [int(m) for m in pair["rejected_mask"]]
        if len(c_ids) != len(c_mask) or len(r_ids) != len(r_mask):
            raise ValueError("Explicit DPO chosen_mask/rejected_mask length must match token ids.")
    else:
        prompt_ids = [int(t) for t in (pair.get("prompt_ids") or [])]
        chosen_comp = [int(t) for t in (pair.get("chosen_ids") or [])]
        rejected_comp = [int(t) for t in (pair.get("rejected_ids") or [])]
        c_ids = prompt_ids + chosen_comp
        c_mask = [0] * len(prompt_ids) + [1] * len(chosen_comp)
        r_ids = prompt_ids + rejected_comp
        r_mask = [0] * len(prompt_ids) + [1] * len(rejected_comp)

    if max_seq_length is not None and max_seq_length > 0:
        c_ids, c_mask = c_ids[:max_seq_length], c_mask[:max_seq_length]
        r_ids, r_mask = r_ids[:max_seq_length], r_mask[:max_seq_length]
    return c_ids, c_mask, r_ids, r_mask


def _resolve_backbone_and_lm_head(model: Any) -> tuple[Any, Any]:
    lm_head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    backbone = None
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        backbone = getattr(model.base_model.model, "model", None)
    elif hasattr(model, "model"):
        backbone = model.model
    return backbone, lm_head


def compute_completion_token_logprobs(
    model: Any,
    input_ids: Any,
    completion_mask: Any,
    *,
    chunk_size: int = 512,
) -> Any:
    """Return per-token log-probabilities masked to completion tokens via chunked lm_head.

    Computes log_softmax + gather strictly in `chunk_size` slices over masked completion tokens
    so (B, L, 248320) FP32 logits are never materialized simultaneously on 27B/35B models.
    """
    import torch
    import torch.nn.functional as F

    batch_size, seq_len = input_ids.shape
    if seq_len < 2:
        return torch.zeros((batch_size, 0), device=input_ids.device, dtype=torch.float32)

    targets = input_ids[:, 1:].contiguous()
    mask = completion_mask[:, 1:].to(torch.float32).contiguous()

    backbone, lm_head = _resolve_backbone_and_lm_head(model)
    if backbone is None or lm_head is None:
        out = model(input_ids=input_ids, use_cache=False)
        logits = out.logits[:, :-1, :].to(torch.float32)
        log_probs = F.log_softmax(logits, dim=-1)
        token_lp = log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
        return token_lp * mask

    outputs = backbone(input_ids=input_ids, use_cache=False)
    shift_hidden = outputs.last_hidden_state[:, :-1, :].contiguous()
    flat_hidden = shift_hidden.view(-1, shift_hidden.size(-1))
    flat_targets = targets.view(-1)
    flat_mask = mask.view(-1)
    n_tokens = flat_hidden.size(0)

    chunk_outputs: list[Any] = []
    any_active = False
    for start in range(0, n_tokens, chunk_size):
        end = min(start + chunk_size, n_tokens)
        sub_mask = flat_mask[start:end]
        if not bool(sub_mask.gt(0.0).any().item()):
            chunk_outputs.append(
                torch.zeros((end - start,), device=flat_hidden.device, dtype=torch.float32)
            )
            continue
        any_active = True
        sub_logits = lm_head(flat_hidden[start:end]).to(torch.float32)
        sub_lp = -F.cross_entropy(sub_logits, flat_targets[start:end], reduction="none")
        chunk_outputs.append(sub_lp * sub_mask)

    result = torch.cat(chunk_outputs, dim=0).view(batch_size, seq_len - 1)
    if not any_active:
        # Preserve autograd graph connectivity even on a zero-mask degenerate sequence.
        result = result + (shift_hidden[:, :1, :1].sum() * 0.0).to(torch.float32)
    return result


def run_dr_grpo_step(
    peft_model: Any,
    optimizer: Any,
    group_input_ids: list[Any],
    group_completion_masks: list[Any],
    group_rewards: list[float],
    *,
    config: DrGRPOConfig,
    difficulty_weight: float = 1.0,
) -> dict[str, Any]:
    """Execute one Dr. GRPO + zero-VRAM disable_adapter() KL-anchored update on Colab GPU."""
    ensure_colab_gpu_allowed()
    import torch

    advantages, active = compute_dr_grpo_advantages(
        group_rewards,
        max_completion_len=config.max_completion_len,
        difficulty_weight=difficulty_weight,
    )
    if not active:
        return {"skipped_zero_variance": True, "loss": 0.0, "kl": 0.0, "grad_norm": 0.0}

    device = next(p.device for p in peft_model.parameters() if p.requires_grad)
    peft_model.train()
    optimizer.zero_grad(set_to_none=True)

    total_loss = torch.zeros((), device=device, dtype=torch.float32)
    total_kl = 0.0
    norm_const = float(config.max_completion_len) * float(len(group_input_ids))

    for ids, mask, adv in zip(group_input_ids, group_completion_masks, advantages, strict=True):
        ids_d = ids.to(device)
        mask_d = mask.to(device)
        # Zero extra VRAM reference policy: temporarily disable LoRA on the frozen base.
        with torch.no_grad(), peft_model.disable_adapter():
            ref_lp = compute_completion_token_logprobs(
                peft_model, ids_d, mask_d, chunk_size=config.chunk_ce_size
            )

        policy_lp = compute_completion_token_logprobs(
            peft_model, ids_d, mask_d, chunk_size=config.chunk_ce_size
        )
        # Unbiased k3 KL estimator: exp(ref - pol) - (ref - pol) - 1 >= 0.
        log_ratio = (ref_lp - policy_lp).clamp(-20.0, 20.0)
        kl_per_tok = (torch.exp(log_ratio) - log_ratio - 1.0) * mask_d[:, 1:].to(torch.float32)
        pg_per_tok = -float(adv) * policy_lp
        seq_loss = (pg_per_tok + config.kl_beta * kl_per_tok).sum() / norm_const
        seq_loss.backward()
        total_loss = total_loss + seq_loss.detach()
        total_kl += float(kl_per_tok.sum().detach().item()) / max(
            1.0, float(mask_d[:, 1:].sum().item())
        )

    trainable = [p for p in peft_model.parameters() if p.requires_grad]
    grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, config.max_grad_norm))
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    return {
        "skipped_zero_variance": False,
        "loss": float(total_loss.item()),
        "kl": total_kl / float(len(group_input_ids)),
        "grad_norm": grad_norm,
        "advantages": advantages,
    }


def run_offline_dpo_step(
    peft_model: Any,
    optimizer: Any,
    chosen_ids: Any,
    chosen_mask: Any,
    rejected_ids: Any,
    rejected_mask: Any,
    *,
    config: RFTConfig,
) -> dict[str, Any]:
    """Execute one conservative offline DPO step using disable_adapter() reference logprobs."""
    ensure_colab_gpu_allowed()
    import torch
    import torch.nn.functional as F

    device = next(p.device for p in peft_model.parameters() if p.requires_grad)
    c_ids, c_mask = chosen_ids.to(device), chosen_mask.to(device)
    r_ids, r_mask = rejected_ids.to(device), rejected_mask.to(device)

    with torch.no_grad(), peft_model.disable_adapter():
        ref_chosen = compute_completion_token_logprobs(
            peft_model, c_ids, c_mask, chunk_size=config.chunk_ce_size
        ).sum()
        ref_rejected = compute_completion_token_logprobs(
            peft_model, r_ids, r_mask, chunk_size=config.chunk_ce_size
        ).sum()

    peft_model.train()
    optimizer.zero_grad(set_to_none=True)
    pol_chosen = compute_completion_token_logprobs(
        peft_model, c_ids, c_mask, chunk_size=config.chunk_ce_size
    ).sum()
    pol_rejected = compute_completion_token_logprobs(
        peft_model, r_ids, r_mask, chunk_size=config.chunk_ce_size
    ).sum()

    logits = config.dpo_beta * ((pol_chosen - ref_chosen) - (pol_rejected - ref_rejected))
    loss = -F.logsigmoid(logits)
    loss.backward()

    trainable = [p for p in peft_model.parameters() if p.requires_grad]
    grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, config.max_grad_norm))
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return {
        "loss": float(loss.detach().item()),
        "margin": float(logits.detach().item()),
        "grad_norm": grad_norm,
    }


def save_stage_checkpoint(peft_model: Any, output_dir: str | Path) -> Path:
    ensure_colab_gpu_allowed()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(out, safe_serialization=True)
    return out


def _build_stage2_optimizer(
    trainable: list[Any],
    *,
    lr: float,
    optim_name: str,
    device_type: str,
) -> Any:
    import torch

    if optim_name == "adamw_8bit" and device_type == "cuda":
        try:
            import bitsandbytes as bnb

            return bnb.optim.AdamW8bit(trainable, lr=lr)
        except Exception:
            return torch.optim.AdamW(trainable, lr=lr)
    return torch.optim.AdamW(trainable, lr=lr)


def run_stage2(
    *,
    model: str,
    mode: str,
    config_path: str | Path,
    splits_manifest: str | Path,
    output_dir: str | Path,
    resume_from: str | Path | None = None,
) -> dict[str, Any]:
    """CLI entrypoint for Stage 2 decoupled RFT/DPO or Dr. GRPO (Colab GPU only)."""
    ensure_colab_gpu_allowed()
    import json

    import torch
    import yaml
    from peft import PeftModel

    from tenon.core.io_utils import atomic_write_json, iter_jsonl
    from tenon.models.registry import get_adapter
    from tenon.training.sft import (
        SFTJobConfig,
        apply_frozen_guards,
        attach_tenon_lora,
        load_causal_lm_for_training,
        run_sft_loop_on_model,
    )

    cfg_path = Path(config_path)
    raw_cfg = (
        yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if cfg_path.suffix.lower() in {".yaml", ".yml"}
        else json.loads(cfg_path.read_text(encoding="utf-8"))
    ) or {}
    manifest = json.loads(Path(splits_manifest).read_text(encoding="utf-8"))
    if not manifest.get("audit_passed", False):
        raise ValueError(
            f"Refusing Stage 2: splits_manifest audit_passed=False ({splits_manifest})"
        )

    adapter = get_adapter(model)
    loader = adapter.training_loader_kwargs()
    load_source = str(raw_cfg.get("model_local_path") or adapter.spec.repo_id)
    round_idx = int(raw_cfg.get("round_idx", 1))

    if loader["causal_lm_class"] == "Qwen4MoeForCausalLM":
        from transformers.models.qwen4_moe.modeling_qwen4_moe import (
            Qwen4MoeForCausalLM as ModelCls,
        )
    else:
        from transformers.models.qwen3_5.modeling_qwen3_5 import (
            Qwen3_5ForCausalLM as ModelCls,
        )

    base = load_causal_lm_for_training(
        ModelCls,
        load_source,
        loader=loader,
        use_4bit=bool(raw_cfg.get("use_4bit", False)),
        use_fp8_base=bool(raw_cfg.get("use_fp8_base", False)),
    )
    if resume_from is not None:
        plan = adapter.default_lora_targets(round_idx=round_idx)
        peft_model = PeftModel.from_pretrained(base, str(resume_from), is_trainable=True)
        apply_frozen_guards(peft_model, plan.frozen_patterns)
    else:
        peft_model, _ = attach_tenon_lora(base, adapter, round_idx=round_idx)

    if bool(raw_cfg.get("gradient_checkpointing", True)) and hasattr(
        peft_model, "gradient_checkpointing_enable"
    ):
        peft_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    if hasattr(peft_model, "config"):
        peft_model.config.use_cache = False

    trainable = [p for p in peft_model.parameters() if p.requires_grad]
    device_type = trainable[0].device.type if trainable else "cpu"
    optim_name = str(raw_cfg.get("optim", "adamw_8bit"))
    max_seq_len = int(raw_cfg.get("max_seq_length", 4096))
    rollouts_path = Path(raw_cfg["rollouts_jsonl"])
    rows = list(iter_jsonl(rollouts_path))

    metrics: list[dict[str, Any]] = []
    if mode == "rft":
        rft_cfg = RFTConfig(**{k: v for k, v in raw_cfg.items() if k in RFTConfig.model_fields})
        kept = filter_verified_trajectories(rows, config=rft_cfg)
        batches: list[dict[str, Any]] = []
        for r in kept:
            if "input_ids" in r:
                seq = r["input_ids"][:max_seq_len]
                lbl = r.get("labels", seq)[:max_seq_len]
            elif "prompt_ids" in r and "completion_ids" in r:
                p_ids = list(r["prompt_ids"])
                c_ids = list(r["completion_ids"])
                seq = (p_ids + c_ids)[:max_seq_len]
                mask_end = min(len(p_ids), len(seq))
                lbl = [-100] * mask_end + seq[mask_end:]
            else:
                continue
            if len(seq) < 2 or not any(tok != -100 for tok in lbl[1:]):
                continue
            batches.append(
                {
                    "input_ids": torch.tensor([seq], dtype=torch.long),
                    "attention_mask": torch.ones((1, len(seq)), dtype=torch.long),
                    "labels": torch.tensor([lbl], dtype=torch.long),
                }
            )
        summary = run_sft_loop_on_model(
            peft_model,
            adapter,
            batches,
            config=SFTJobConfig(
                model_name=adapter.spec.name,
                learning_rate=rft_cfg.learning_rate,
                num_train_epochs=float(raw_cfg.get("num_train_epochs", 1.0)),
                max_steps=int(raw_cfg.get("max_steps", -1)),
                gradient_accumulation_steps=int(raw_cfg.get("gradient_accumulation_steps", 4)),
                chunk_ce_size=rft_cfg.chunk_ce_size,
                optim=optim_name,
            ),
            output_dir=output_dir,
        )
        summary["mode"] = "rft"
        summary["kept_trajectories"] = len(kept)
        atomic_write_json(Path(output_dir) / "stage2_summary.json", summary)
        return summary

    if mode == "dpo":
        rft_cfg = RFTConfig(**{k: v for k, v in raw_cfg.items() if k in RFTConfig.model_fields})
        optimizer = _build_stage2_optimizer(
            trainable, lr=rft_cfg.learning_rate, optim_name=optim_name, device_type=device_type
        )
        pre_paired = bool(rows) and all("chosen_ids" in r and "rejected_ids" in r for r in rows)
        pairs = (
            rows if pre_paired else build_dpo_pairs(rows, min_reward_margin=rft_cfg.dpo_margin_min)
        )
        for pair in pairs:
            c_seq, c_msk, r_seq, r_msk = prepare_dpo_pair_sequences(
                pair, max_seq_length=max_seq_len
            )
            if len(c_seq) < 2 or len(r_seq) < 2 or sum(c_msk[1:]) == 0 or sum(r_msk[1:]) == 0:
                continue
            m = run_offline_dpo_step(
                peft_model,
                optimizer,
                torch.tensor([c_seq], dtype=torch.long),
                torch.tensor([c_msk], dtype=torch.long),
                torch.tensor([r_seq], dtype=torch.long),
                torch.tensor([r_msk], dtype=torch.long),
                config=rft_cfg,
            )
            metrics.append(m)
    elif mode == "grpo":
        g_cfg = DrGRPOConfig(**{k: v for k, v in raw_cfg.items() if k in DrGRPOConfig.model_fields})
        optimizer = _build_stage2_optimizer(
            trainable, lr=g_cfg.learning_rate, optim_name=optim_name, device_type=device_type
        )
        for grp in rows:
            ids = [
                torch.tensor([seq[:max_seq_len]], dtype=torch.long)
                for seq in grp["group_input_ids"]
            ]
            masks = [
                torch.tensor([m[:max_seq_len]], dtype=torch.long)
                for m in grp["group_completion_masks"]
            ]
            m = run_dr_grpo_step(
                peft_model,
                optimizer,
                ids,
                masks,
                [float(r) for r in grp["group_rewards"]],
                config=g_cfg,
                difficulty_weight=float(grp.get("difficulty_weight", 1.0)),
            )
            metrics.append(m)
    else:
        raise ValueError(f"Unsupported Stage 2 mode '{mode}'; expected rft|dpo|grpo")

    save_stage_checkpoint(peft_model, output_dir)
    summary = {
        "mode": mode,
        "steps": len(metrics),
        "metrics": metrics,
        "adapter_dir": str(output_dir),
    }
    atomic_write_json(Path(output_dir) / "stage2_summary.json", summary)
    return summary
