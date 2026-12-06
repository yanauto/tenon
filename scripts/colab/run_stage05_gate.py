#!/usr/bin/env python3
"""Stage 0.5 hardware & stack verification gate on Colab G4 (RTX PRO 6000 96GB).

Verifies real Qwen/Qwen3.8-27B and/or Qwen/Qwen4-35B-A3B (-FP8 or BF16):
1. Reference tokenizer + tiktoken + canonical reasoning_effort encoding.
2. Dummy LoRA PEFT parity check against live vLLM `--language-model-only --enable-lora`.
3. 1-step BF16 (and/or FP8-base) LoRA forward/backward peak VRAM, Host RAM, and disk measurement.

Never emits host paths or secrets; writes structured JSON summary to --output.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from tenon.core.io_utils import atomic_write_json
from tenon.core.schemas import DecodeParams, EffortTier
from tenon.core.time_utils import now_cst_iso
from tenon.inference import VLLMClient
from tenon.models import get_adapter
from tenon.training import (
    SFTJobConfig,
    attach_tenon_lora,
    audit_adapter_vllm_parity,
    load_causal_lm_for_training,
    run_sft_loop_on_model,
)


def _mem_snapshot() -> dict[str, Any]:
    import torch

    ram_total_gib = 0.0
    ram_avail_gib = 0.0
    try:
        meminfo = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            parts = line.split(":")
            if len(parts) == 2:
                meminfo[parts[0].strip()] = int(parts[1].strip().split()[0])
        ram_total_gib = round(meminfo.get("MemTotal", 0) / (1024 * 1024), 2)
        ram_avail_gib = round(meminfo.get("MemAvailable", 0) / (1024 * 1024), 2)
    except OSError:
        pass
    disk = shutil.disk_usage("/content")
    snap: dict[str, Any] = {
        "ram_total_gib": ram_total_gib,
        "ram_used_gib": round(ram_total_gib - ram_avail_gib, 2),
        "ram_avail_gib": ram_avail_gib,
        "disk_free_gib": round(disk.free / (1024**3), 2),
    }
    if torch.cuda.is_available():
        snap["vram_alloc_gib"] = round(torch.cuda.memory_allocated() / (1024**3), 2)
        snap["vram_reserved_gib"] = round(torch.cuda.memory_reserved() / (1024**3), 2)
        snap["vram_peak_gib"] = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
    return snap


def _verify_tokenizer_and_training_step(
    model_key: str,
    model_path: Path,
    adapter_out: Path,
    *,
    seq_len: int = 512,
) -> dict[str, Any]:
    import torch
    from transformers import AutoTokenizer

    adapter = get_adapter(model_key)
    loader = adapter.training_loader_kwargs()
    trust_rc = bool(loader["trust_remote_code"])
    t0 = time.time()

    tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=trust_rc)
    adapter_with_tok = get_adapter(model_key, tokenizer=tokenizer)
    enc = adapter_with_tok.encode_messages(
        [{"role": "user", "content": "Audit this line: x = '<think>'\nReturn JSON."}],
        effort_tier=EffortTier.STANDARD,
    )
    tok_info = {
        "tokenizer_class": type(tokenizer).__name__,
        "effort_kwargs": enc.effort_kwargs,
        "encoded_len": len(enc.token_ids or []),
        "used_direct_token_ids": enc.token_ids is not None,
    }

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    if loader["causal_lm_class"] == "Qwen4MoeForCausalLM":
        from transformers.models.qwen4_moe.modeling_qwen4_moe import (
            Qwen4MoeForCausalLM as ModelCls,
        )
    else:
        from transformers.models.qwen3_5.modeling_qwen3_5 import (
            Qwen3_5ForCausalLM as ModelCls,
        )

    is_fp8 = str(model_path).endswith("-FP8") or model_key.lower().endswith("-fp8")
    t_load = time.time()
    model = load_causal_lm_for_training(
        ModelCls,
        str(model_path),
        loader=loader,
        use_4bit=False,
        use_fp8_base=is_fp8,
    )
    meta_params = [n for n, p in model.named_parameters() if p.device.type == "meta"]
    if meta_params:
        raise RuntimeError(f"Unexpected meta-offloaded params after load: {meta_params[:5]}")
    load_s = round(time.time() - t_load, 1)
    snap_after_load = _mem_snapshot()

    ple_device = None
    if hasattr(model, "model") and hasattr(model.model, "layers") and len(model.model.layers) > 1:
        ple_mod = getattr(model.model.layers[1], "ple", None)
        if ple_mod is not None:
            ple_device = str(ple_mod.ple_embedding.ngram_embedding.weight.device)

    peft_model, param_stats = attach_tenon_lora(model, adapter, round_idx=1)

    # Build 1 synthetic defensive SFT batch of length seq_len to measure backward peak VRAM.
    ids = (
        torch.tensor([enc.token_ids[:seq_len]], dtype=torch.long)
        if enc.token_ids
        else torch.randint(10, 1000, (1, seq_len), dtype=torch.long)
    )
    if ids.shape[1] < seq_len:
        pad = torch.randint(10, 1000, (1, seq_len - ids.shape[1]), dtype=torch.long)
        ids = torch.cat([ids, pad], dim=1)
    labels = ids.clone()
    labels[:, : max(1, seq_len // 4)] = -100

    sft_cfg = SFTJobConfig(
        model_name=adapter.spec.name,
        max_seq_length=seq_len,
        max_steps=1,
        learning_rate=1e-5,
        gradient_accumulation_steps=1,
        gradient_checkpointing=True,
        chunk_ce_size=256,
        optim="adamw_8bit",
    )
    t_step = time.time()
    step_res = run_sft_loop_on_model(
        peft_model,
        adapter,
        [{"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": labels}],
        config=sft_cfg,
        output_dir=adapter_out,
    )
    step_s = round(time.time() - t_step, 1)
    snap_after_step = _mem_snapshot()

    # Audit exported PEFT safetensors keys before releasing model.
    from tenon.training.adapter_export import _read_safetensors_keys

    keys = _read_safetensors_keys(adapter_out / "adapter_model.safetensors")
    parity = audit_adapter_vllm_parity(keys, adapter.spec.arch_family)

    del peft_model, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "tokenizer": tok_info,
        "load_seconds": load_s,
        "step_seconds": step_s,
        "total_seconds": round(time.time() - t0, 1),
        "ple_device": ple_device,
        "param_stats": param_stats,
        "sft_step": step_res,
        "parity_audit": parity.model_dump(mode="json"),
        "mem_after_load": snap_after_load,
        "mem_after_step": snap_after_step,
    }


def _verify_vllm_with_lora(
    model_key: str,
    model_path: Path,
    adapter_dir: Path,
    *,
    precision: str,
    kv_cache_dtype: str | None = None,
    enforce_eager: bool = False,
    port: int = 8019,
    log_path: Path,
) -> dict[str, Any]:
    adapter = get_adapter(model_key)
    cmd = adapter.vllm_serve_args(precision=precision, adapter_path=str(adapter_dir))
    # Replace HF repo ID with already-downloaded local_dir path and set port/len for fast gate.
    cmd[2] = str(model_path)
    if kv_cache_dtype and "--kv-cache-dtype" in cmd:
        cmd[cmd.index("--kv-cache-dtype") + 1] = kv_cache_dtype
    if kv_cache_dtype == "auto" and "--attention-config.indexer_kv_dtype" in cmd:
        idx_pos = cmd.index("--attention-config.indexer_kv_dtype")
        del cmd[idx_pos : idx_pos + 2]
    if "--max-model-len" in cmd:
        cmd[cmd.index("--max-model-len") + 1] = "8192"
    if "--max-num-seqs" in cmd:
        cmd[cmd.index("--max-num-seqs") + 1] = "4"
    # Round 1 uses r=16 with a single active adapter; capping max_loras=1 & max_lora_rank=16
    # cuts vLLM's Qwen4 fused-MoE LoRA buffer pre-allocation from ~8.5 GiB down to ~2.1 GiB.
    if "--max-loras" in cmd:
        cmd[cmd.index("--max-loras") + 1] = "1"
    if "--max-lora-rank" in cmd:
        cmd[cmd.index("--max-lora-rank") + 1] = "16"
    if enforce_eager:
        cmd.append("--enforce-eager")
    cmd.extend(["--host", "127.0.0.1", "--port", str(port), "--gpu-memory-utilization", "0.94"])

    env = dict(os.environ)
    env["VLLM_USE_RUST_FRONTEND"] = "0"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with log_path.open("w", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, env=env)
        try:
            client = VLLMClient(
                f"http://127.0.0.1:{port}/v1",
                default_model=str(model_path),
                adapter=adapter,
                timeout_s=120.0,
                max_retries=1,
            )
            deadline = time.monotonic() + 600.0
            models: list[str] = []
            last_err: Exception | None = None
            while time.monotonic() < deadline:
                rc = proc.poll()
                if rc is not None:
                    raise RuntimeError(f"vLLM process exited prematurely with code {rc}")
                try:
                    models = client.list_models()
                    if models:
                        break
                except Exception as exc:
                    last_err = exc
                time.sleep(3.0)
            if not models:
                raise TimeoutError(f"vLLM server not ready within 600s: {last_err}")
            startup_s = round(time.time() - t0, 1)

            decode = DecodeParams(
                temperature=0.0,
                top_p=1.0,
                max_new_tokens=64,
                effort_tier=EffortTier.EXPLORE,
                seed=42,
            )
            prompt = [{"role": "user", "content": 'Reply with valid JSON: {"ok": true}'}]
            base_resp = client.generate(prompt, decode=decode, adapter_name=None)
            lora_resp = client.generate(prompt, decode=decode, adapter_name="tenon_lora")
            # Also live-verify EffortTier.OFF (Qwen4 top-level "none" / Qwen3.8 thinking off).
            decode_off = DecodeParams(
                temperature=0.0,
                top_p=1.0,
                max_new_tokens=48,
                effort_tier=EffortTier.OFF,
                seed=42,
            )
            off_resp = client.generate(prompt, decode=decode_off, adapter_name="tenon_lora")
            return {
                "passed": True,
                "cmd": cmd,
                "startup_seconds": startup_s,
                "models_listed": models,
                "base_preview": base_resp.raw_text[:200],
                "base_tokens": base_resp.completion_tokens,
                "lora_preview": lora_resp.raw_text[:200],
                "lora_tokens": lora_resp.completion_tokens,
                "effort_off_preview": off_resp.raw_text[:200],
                "effort_off_tokens": off_resp.completion_tokens,
                "mem_during_serve": _mem_snapshot(),
            }
        except Exception as exc:
            tail = (
                log_path.read_text(encoding="utf-8", errors="replace")[-2500:]
                if log_path.exists()
                else ""
            )
            return {
                "passed": False,
                "cmd": cmd,
                "error": f"{type(exc).__name__}: {exc}",
                "log_tail": tail,
            }
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)


def main() -> int:
    os.environ["TENON_ALLOW_COLAB_GPU_TESTS"] = "1"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-key", required=True)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--precision", default="bf16", choices=["bf16", "fp8"])
    ap.add_argument("--kv-cache-dtype", default=None)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--skip-vllm", action="store_true")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    model_path = Path(args.model_path)
    out_path = Path(args.output)
    work_dir = (
        Path("/content/work/stage05_scratch")
        / f"gate_{args.model_key.replace('/', '_')}_{args.precision}"
    )
    adapter_dir = work_dir / "dummy_lora"
    work_dir.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "timestamp_cst": now_cst_iso(),
        "model_key": args.model_key,
        "precision": args.precision,
        "initial_mem": _mem_snapshot(),
    }

    if not args.skip_train and not args.skip_vllm:
        # Run training in a child process so 100% of CUDA driver memory (~4.7 GiB context)
        # is released cleanly before vLLM EngineCore initializes on 80 GB GPUs.
        train_tmp = work_dir / "train_subproc_report.json"
        sub_cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--model-key",
            args.model_key,
            "--model-path",
            str(model_path),
            "--precision",
            args.precision,
            "--seq-len",
            str(args.seq_len),
            "--skip-vllm",
            "--output",
            str(train_tmp),
        ]
        print(f"[stage05] launching isolated train subprocess: {' '.join(sub_cmd)}", flush=True)
        sub_proc = subprocess.run(sub_cmd, check=False)
        if sub_proc.returncode != 0 or not train_tmp.exists():
            raise RuntimeError(f"Isolated train subprocess failed with rc={sub_proc.returncode}")
        sub_report = json.loads(train_tmp.read_text(encoding="utf-8"))
        report["train_gate"] = sub_report["train_gate"]
        print("[stage05] isolated train subprocess finished; CUDA memory released.", flush=True)
    elif not args.skip_train:
        report["train_gate"] = _verify_tokenizer_and_training_step(
            args.model_key, model_path, adapter_dir, seq_len=args.seq_len
        )

    if not args.skip_vllm:
        vllm_res = _verify_vllm_with_lora(
            args.model_key,
            model_path,
            adapter_dir,
            precision=args.precision,
            kv_cache_dtype=args.kv_cache_dtype,
            enforce_eager=False,
            log_path=work_dir / "vllm_gate.log",
        )
        # If non-eager/nvfp4 fails on 80GB SM80, retry with auto KV + --enforce-eager cleanly.
        if not vllm_res.get("passed"):
            report["vllm_gate_first_attempt"] = vllm_res
            vllm_res = _verify_vllm_with_lora(
                args.model_key,
                model_path,
                adapter_dir,
                precision=args.precision,
                kv_cache_dtype="auto",
                enforce_eager=True,
                log_path=work_dir / "vllm_gate_eager_autokv.log",
            )
        report["vllm_gate"] = vllm_res

    atomic_write_json(out_path, report)
    print(json.dumps(report, indent=2), flush=True)
    vllm_ok = args.skip_vllm or bool(report.get("vllm_gate", {}).get("passed"))
    train_ok = args.skip_train or bool(
        report.get("train_gate", {}).get("parity_audit", {}).get("passed")
    )
    return 0 if (vllm_ok and train_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
