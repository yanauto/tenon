from __future__ import annotations

import math
import random
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from tenon.core.interfaces import ModelAdapter
from tenon.core.schemas import EffortTier
from tenon.models.tiny_factory import ensure_colab_gpu_allowed


class SFTJobConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_name: str = "qwen38-27b"
    round_idx: int = Field(default=1, ge=1)
    max_seq_length: int = Field(default=4096, ge=64)
    num_train_epochs: float = Field(default=1.5, gt=0.0, le=5.0)
    max_steps: int = Field(default=-1)
    learning_rate: float = Field(default=2e-5, gt=0.0)
    warmup_ratio: float = Field(default=0.05, ge=0.0, le=0.5)
    per_device_train_batch_size: int = Field(default=1, ge=1)
    gradient_accumulation_steps: int = Field(default=8, ge=1)
    weight_decay: float = Field(default=0.01, ge=0.0)
    max_grad_norm: float = Field(default=1.0, gt=0.0)
    seed: int = 42
    use_4bit: bool = False
    use_fp8_base: bool = False
    gradient_checkpointing: bool = True
    chunk_ce_size: int = Field(default=512, ge=32)
    optim: str = "adamw_8bit"
    replay_ratio: float = Field(default=0.20, ge=0.0, lt=0.5)
    resume_from_checkpoint: str | None = None


def validate_sft_config(config: SFTJobConfig, adapter: ModelAdapter) -> dict[str, Any]:
    """Validate hardware/architecture invariants before loading any model weights."""
    loader = adapter.training_loader_kwargs()
    if config.use_4bit and not loader.get("bnb_4bit_supported", False):
        raise ValueError(
            f"bitsandbytes 4-bit QLoRA is unsupported on '{adapter.spec.name}' "
            "(skips fused 3D MoE experts). Use BF16 LoRA on Colab G4 or FP8-base LoRA."
        )
    if config.use_4bit and config.use_fp8_base:
        raise ValueError("Cannot enable both use_4bit and use_fp8_base simultaneously.")
    return {
        **loader,
        # Strictly disable packing when adapter forbids it (Qwen4 QSA/PLE cross-doc leakage).
        "packing": bool(loader.get("packing", False)) and adapter.spec.packing_allowed,
        "attn_implementation": adapter.spec.attn_implementation,
    }


def place_model_with_cpu_ple(model: Any, device: Any) -> Any:
    """Move all modules to `device` while keeping Qwen4's 38 GiB PLE ngram_embedding on CPU.

    Avoids accelerate AlignDevicesHook/meta-offload errors during LoRA backward() on 80GB GPUs.
    """
    detached: list[tuple[Any, Any]] = []
    for mod in model.modules():
        emb = mod._modules.get("ngram_embedding") if hasattr(mod, "_modules") else None
        if emb is not None and hasattr(emb, "weight"):
            mod._modules["ngram_embedding"] = None
            detached.append((mod, emb))
    try:
        model.to(device)
    finally:
        for mod, emb in detached:
            mod._modules["ngram_embedding"] = emb
            emb.to("cpu")
    return model


def load_causal_lm_for_training(
    model_cls: Any,
    load_source: str,
    *,
    loader: dict[str, Any],
    use_4bit: bool = False,
    use_fp8_base: bool = False,
) -> Any:
    """Load CausalLM cleanly onto CUDA with PLE natively on CPU (zero accelerate meta hooks)."""
    ensure_colab_gpu_allowed()
    import torch

    if use_4bit:
        from transformers import BitsAndBytesConfig

        return model_cls.from_pretrained(
            load_source,
            attn_implementation=loader["attn_implementation"],
            device_map={"": 0},
            trust_remote_code=bool(loader["trust_remote_code"]),
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            ),
        )
    if use_fp8_base:
        model = model_cls.from_pretrained(
            load_source,
            attn_implementation=loader["attn_implementation"],
            device_map=None,
            low_cpu_mem_usage=True,
            trust_remote_code=bool(loader["trust_remote_code"]),
        )
    else:
        model = model_cls.from_pretrained(
            load_source,
            torch_dtype=torch.bfloat16,
            attn_implementation=loader["attn_implementation"],
            device_map=None,
            low_cpu_mem_usage=True,
            trust_remote_code=bool(loader["trust_remote_code"]),
        )
    if torch.cuda.is_available():
        place_model_with_cpu_ple(model, torch.device("cuda:0"))
    return model


def apply_frozen_guards(model: Any, frozen_patterns: list[str]) -> dict[str, int]:
    """Freeze any parameter matching adapter frozen_patterns and report parameter counts."""
    frozen_matched = 0
    trainable = 0
    total = 0
    for name, param in model.named_parameters():
        n = param.numel()
        total += n
        if any(pat in name for pat in frozen_patterns):
            param.requires_grad = False
            frozen_matched += n
        elif param.requires_grad:
            trainable += n
    return {
        "total_params": total,
        "trainable_params": trainable,
        "explicitly_frozen_params": frozen_matched,
    }


def compute_chunked_cross_entropy(
    hidden_states: Any,
    lm_head: Any,
    labels: Any,
    *,
    chunk_size: int = 512,
    ignore_index: int = -100,
) -> Any:
    """Compute causal LM loss in token chunks to avoid materializing (B, L, 248K) FP32 logits."""
    import torch
    import torch.nn.functional as F

    # Standard causal shift: predict token t+1 from hidden_states[:, t].
    shift_hidden = hidden_states[:, :-1, :].contiguous().view(-1, hidden_states.size(-1))
    shift_labels = labels[:, 1:].contiguous().view(-1)

    valid_mask = shift_labels.ne(ignore_index)
    valid_count = valid_mask.sum()
    if int(valid_count.item()) == 0:
        return (shift_hidden.sum() * 0.0).to(torch.float32)

    total_loss = torch.zeros((), device=shift_hidden.device, dtype=torch.float32)
    n_tokens = shift_hidden.size(0)
    for start in range(0, n_tokens, chunk_size):
        end = min(start + chunk_size, n_tokens)
        sub_labels = shift_labels[start:end]
        if not bool(sub_labels.ne(ignore_index).any().item()):
            continue
        sub_logits = lm_head(shift_hidden[start:end]).to(torch.float32)
        total_loss = total_loss + F.cross_entropy(
            sub_logits, sub_labels, ignore_index=ignore_index, reduction="sum"
        )
    return total_loss / valid_count.to(torch.float32)


def attach_tenon_lora(
    model: Any,
    adapter: ModelAdapter,
    *,
    round_idx: int = 1,
) -> tuple[Any, dict[str, int]]:
    """Wrap a CausalLM with verified hybrid LoRA targets & frozen guards (Colab GPU only)."""
    ensure_colab_gpu_allowed()
    from peft import LoraConfig, get_peft_model

    plan = adapter.default_lora_targets(round_idx=round_idx)
    lora_cfg = LoraConfig(
        r=plan.r,
        lora_alpha=plan.alpha,
        lora_dropout=plan.dropout,
        target_modules=plan.target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(model, lora_cfg)
    stats = apply_frozen_guards(peft_model, plan.frozen_patterns)
    return peft_model, stats


def compute_sft_schedule_plan(
    num_batches: int,
    *,
    num_train_epochs: float,
    gradient_accumulation_steps: int,
    max_steps: int = -1,
) -> tuple[int, int]:
    """Return (total_micro_batches, total_optimizer_steps) honoring epochs or max_steps."""
    if num_batches <= 0:
        return 0, 0
    accum = max(1, int(gradient_accumulation_steps))
    if max_steps > 0:
        total_opt_steps = int(max_steps)
        return total_opt_steps * accum, total_opt_steps
    total_micro_batches = max(1, int(math.ceil(num_batches * num_train_epochs)))
    total_opt_steps = max(1, int(math.ceil(total_micro_batches / accum)))
    return total_micro_batches, total_opt_steps


def cosine_warmup_lr_multiplier(
    step_idx: int,
    *,
    total_steps: int,
    warmup_ratio: float,
    min_lr_ratio: float = 0.0,
) -> float:
    """Compute linear-warmup + cosine-decay learning-rate multiplier in [min_lr_ratio, 1.0]."""
    if total_steps <= 1:
        return 1.0
    warmup_steps = int(math.floor(total_steps * warmup_ratio))
    if warmup_steps > 0 and step_idx < warmup_steps:
        return float(step_idx + 1) / float(warmup_steps)
    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, float(step_idx - warmup_steps) / float(decay_steps)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


def tokenize_sft_messages_row(
    messages: list[dict[str, Any]],
    tokenizer: Any,
    adapter: ModelAdapter,
    *,
    max_seq_length: int,
    tools: list[dict[str, Any]] | None = None,
    effort_tier: EffortTier = EffortTier.STANDARD,
) -> tuple[list[int], list[int]]:
    """Tokenize a supervised chat row with assistant-only loss masking (-100 on prompt)."""
    if not messages or messages[-1].get("role") != "assistant":
        raise ValueError("SFT messages row must end with an 'assistant' message.")

    effort_kwargs = adapter.resolve_reasoning_effort(effort_tier, for_vllm_api=False)
    prompt_msgs = messages[:-1]

    def _extract_ids(encoded: Any) -> list[int]:
        # HF BatchEncoding subclasses Mapping (UserDict), not dict.
        raw = (
            encoded["input_ids"]
            if (isinstance(encoded, Mapping) and "input_ids" in encoded)
            else encoded
        )
        if hasattr(raw, "tolist"):
            raw = raw.tolist()
        if raw and isinstance(raw[0], list):
            raw = raw[0]
        return [int(t) for t in raw]

    if adapter.spec.trust_remote_code:
        # Qwen4 tiktoken reference encoder: direct tokenize=True preserves allow_special=False.
        prompt_enc = tokenizer.apply_chat_template(
            prompt_msgs,
            tools=tools or [],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            preserve_thinking=True,
            **effort_kwargs,
        )
        full_enc = tokenizer.apply_chat_template(
            messages,
            tools=tools or [],
            add_generation_prompt=False,
            tokenize=True,
            return_dict=True,
            preserve_thinking=True,
            **effort_kwargs,
        )
        prompt_ids = _extract_ids(prompt_enc)
        full_ids = _extract_ids(full_enc)
    else:
        prompt_text = tokenizer.apply_chat_template(
            prompt_msgs,
            tools=tools or None,
            add_generation_prompt=True,
            tokenize=False,
            preserve_thinking=True,
            **effort_kwargs,
        )
        full_text = tokenizer.apply_chat_template(
            messages,
            tools=tools or None,
            add_generation_prompt=False,
            tokenize=False,
            preserve_thinking=True,
            **effort_kwargs,
        )
        prompt_ids = [int(t) for t in tokenizer.encode(prompt_text, add_special_tokens=False)]
        full_ids = [int(t) for t in tokenizer.encode(full_text, add_special_tokens=False)]

    # Use longest shared prefix so prefilled <think> stays masked while assistant tokens train.
    common_prefix = 0
    for a, b in zip(prompt_ids, full_ids, strict=False):
        if a != b:
            break
        common_prefix += 1
    prompt_len = common_prefix if common_prefix > 0 else min(len(prompt_ids), len(full_ids))

    ids = full_ids[:max_seq_length]
    mask_end = min(prompt_len, len(ids))
    labels = [-100] * mask_end + ids[mask_end:]
    return ids, labels


def run_sft_loop_on_model(
    model: Any,
    adapter: ModelAdapter,
    token_batches: list[dict[str, Any]],
    *,
    config: SFTJobConfig,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Execute Stage 1 restrained LoRA SFT with chunked CE loss on Colab GPU."""
    ensure_colab_gpu_allowed()
    import torch

    validate_sft_config(config, adapter)
    device = next(
        (p.device for p in model.parameters() if p.requires_grad),
        torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    )

    if config.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "config"):
        model.config.use_cache = False

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise RuntimeError("No trainable LoRA parameters found on model.")

    optimizer: Any
    if config.optim == "adamw_8bit" and device.type == "cuda":
        try:
            import bitsandbytes as bnb

            optimizer = bnb.optim.AdamW8bit(
                trainable_params, lr=config.learning_rate, weight_decay=config.weight_decay
            )
        except Exception:
            optimizer = torch.optim.AdamW(
                trainable_params, lr=config.learning_rate, weight_decay=config.weight_decay
            )
    else:
        optimizer = torch.optim.AdamW(
            trainable_params, lr=config.learning_rate, weight_decay=config.weight_decay
        )

    model.train()
    losses: list[float] = []
    grad_norms: list[float] = []
    learning_rates: list[float] = []
    step = 0
    optimizer.zero_grad(set_to_none=True)

    accum = max(1, int(config.gradient_accumulation_steps))
    total_micro_batches, total_opt_steps = compute_sft_schedule_plan(
        len(token_batches),
        num_train_epochs=config.num_train_epochs,
        gradient_accumulation_steps=accum,
        max_steps=config.max_steps,
    )

    lm_head = model.get_output_embeddings()
    base_backbone = model.base_model.model.model if hasattr(model, "base_model") else model.model

    def _iter_scheduled_batches() -> Any:
        if not token_batches or total_micro_batches <= 0:
            return
        emitted = 0
        epoch_idx = 0
        while emitted < total_micro_batches:
            order = list(range(len(token_batches)))
            if epoch_idx > 0:
                random.Random(config.seed + epoch_idx).shuffle(order)
            for idx in order:
                if emitted >= total_micro_batches:
                    return
                yield token_batches[idx]
                emitted += 1
            epoch_idx += 1

    micro_processed = 0
    window_start = 0
    for micro_idx, batch in enumerate(_iter_scheduled_batches()):
        if step >= total_opt_steps:
            break
        window_size = min(accum, total_micro_batches - window_start)
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)
        labels = batch["labels"].to(device)

        outputs = base_backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
        loss = compute_chunked_cross_entropy(
            outputs.last_hidden_state,
            lm_head,
            labels,
            chunk_size=config.chunk_ce_size,
        )
        scaled = loss / float(window_size)
        scaled.backward()
        losses.append(float(loss.detach().item()))
        micro_processed += 1

        is_accum_boundary = (micro_idx - window_start + 1) >= window_size or (
            micro_idx + 1 >= total_micro_batches
        )
        if is_accum_boundary:
            lr_mult = cosine_warmup_lr_multiplier(
                step,
                total_steps=total_opt_steps,
                warmup_ratio=config.warmup_ratio,
            )
            current_lr = config.learning_rate * lr_mult
            for pg in optimizer.param_groups:
                pg["lr"] = current_lr
            learning_rates.append(current_lr)

            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(trainable_params, config.max_grad_norm)
            )
            grad_norms.append(grad_norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            window_start = micro_idx + 1

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)
    return {
        "steps": step,
        "planned_steps": total_opt_steps,
        "micro_batches_processed": micro_processed,
        "losses": losses,
        "grad_norms": grad_norms,
        "learning_rates": learning_rates,
        "final_loss": losses[-1] if losses else None,
        "adapter_dir": str(out),
    }


def run_sft(
    *,
    model: str,
    config_path: str | Path,
    splits_manifest: str | Path,
    output_dir: str | Path,
    resume_from: str | Path | None = None,
) -> dict[str, Any]:
    """CLI entrypoint for Stage 1 restrained cold-start LoRA SFT (Colab GPU only)."""
    ensure_colab_gpu_allowed()
    import json

    import torch
    import yaml
    from transformers import AutoTokenizer

    from tenon.core.io_utils import atomic_write_json, iter_jsonl
    from tenon.models.registry import get_adapter

    cfg_path = Path(config_path)
    raw_cfg = (
        yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if cfg_path.suffix.lower() in {".yaml", ".yml"}
        else json.loads(cfg_path.read_text(encoding="utf-8"))
    ) or {}
    train_jsonl = Path(raw_cfg.pop("train_jsonl"))
    model_local_path = raw_cfg.pop("model_local_path", None)
    raw_cfg.setdefault("model_name", model)
    if resume_from is not None:
        raw_cfg["resume_from_checkpoint"] = str(resume_from)
    cfg = SFTJobConfig(**raw_cfg)

    manifest = json.loads(Path(splits_manifest).read_text(encoding="utf-8"))
    if not manifest.get("audit_passed", False):
        raise ValueError(
            f"Refusing to train: splits_manifest audit_passed=False ({splits_manifest})"
        )

    adapter = get_adapter(model)
    loader = validate_sft_config(cfg, adapter)
    load_source = str(model_local_path or adapter.spec.repo_id)
    tokenizer = AutoTokenizer.from_pretrained(
        load_source, trust_remote_code=bool(loader["trust_remote_code"])
    )

    # Pre-tokenize dataset before loading large model weights (critical for Qwen4 RAM safety).
    batches: list[dict[str, Any]] = []
    for row in iter_jsonl(train_jsonl):
        if "input_ids" in row:
            ids = row["input_ids"][: cfg.max_seq_length]
            labels = row.get("labels", ids)[: cfg.max_seq_length]
        else:
            msgs = row["messages"]
            raw_tier = row.get("effort_tier")
            tier = EffortTier(raw_tier) if raw_tier else EffortTier.STANDARD
            ids, labels = tokenize_sft_messages_row(
                msgs,
                tokenizer,
                adapter,
                max_seq_length=cfg.max_seq_length,
                tools=row.get("tools"),
                effort_tier=tier,
            )
        if len(ids) < 2 or not any(tok != -100 for tok in labels[1:]):
            continue
        t_ids = torch.tensor([ids], dtype=torch.long)
        t_lbl = torch.tensor([labels], dtype=torch.long)
        batches.append(
            {"input_ids": t_ids, "attention_mask": torch.ones_like(t_ids), "labels": t_lbl}
        )
    if not batches:
        raise ValueError(f"No valid training rows found in {train_jsonl}")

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
        use_4bit=cfg.use_4bit,
        use_fp8_base=cfg.use_fp8_base,
    )
    if cfg.resume_from_checkpoint:
        from peft import PeftModel

        plan = adapter.default_lora_targets(round_idx=cfg.round_idx)
        peft_model = PeftModel.from_pretrained(base, cfg.resume_from_checkpoint, is_trainable=True)
        stats = apply_frozen_guards(peft_model, plan.frozen_patterns)
    else:
        peft_model, stats = attach_tenon_lora(base, adapter, round_idx=cfg.round_idx)
    res = run_sft_loop_on_model(peft_model, adapter, batches, config=cfg, output_dir=output_dir)
    res["param_stats"] = stats
    atomic_write_json(Path(output_dir) / "sft_summary.json", res)
    return res
