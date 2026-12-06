# Tenon (`tenon`) — Model & Infrastructure Reconnaissance Report

> **Timestamp (Asia/Shanghai)**: 2026-12-05 18:16 CST (UTC+8)  
> **Author**: `model-scout`  
> **Scope**: Purely defensive AppSec model post-training, deterministic evaluation, and runtime harness infrastructure for `Qwen/Qwen3.8-27B` (Dense) and `Qwen/Qwen4-35B-A3B` (MoE). All base model safety guardrails are preserved intact.  
> **Verification Policy**: Every repo ID, parameter count, shard size, config field, library version, CLI balance, and upstream source behavior below was verified live via Hugging Face APIs, safetensors HTTP Range headers, PyPI/GitHub upstream sources, and read-only local/Colab CLI checks (zero multi-GB weights downloaded locally; zero Colab VMs launched).

---

## Executive Summary & Key Decisions

1. **Both target models ship as single unified post-trained repos (Apache-2.0, ungated)** with built-in thinking control (`<think>`) — there are **no** separate `-Instruct` or `-Thinking` repos. Each also has an official `-FP8` sibling:
   - `Qwen/Qwen3.8-27B` (27.78B total params, **55.56 GB / 51.75 GiB** BF16, 18 shards) and `Qwen/Qwen3.8-27B-FP8` (**30.87 GB / 28.75 GiB**, 66 shards).
   - `Qwen/Qwen4-35B-A3B` (**56.82B total params** = 35B MoE + 20.48B PLE n-gram table + 0.86B MTP + 0.45B Vision; **113.65 GB / 105.84 GiB** BF16, 33 shards) and `Qwen/Qwen4-35B-A3B-FP8` (**60.17 GB / 56.03 GiB**, 33 shards).
2. **Critical Architectural Finding — `Qwen4-35B-A3B` is NOT a plain 35B MoE**:
   - **Per-Layer Embeddings (PLE / Engram)** at layer 2 (`ple_layer_ids: [2]`) add **20.48B params (40.96 GB BF16 / 20.48 GB FP8)** stored in 128 n-gram shards. Both `transformers>=5.26.0` (`_no_placement_params`) and `vLLM` automatically keep this table in **CPU host RAM**, reducing GPU-resident text-only weights to **70.08 GB (65.27 GiB)** in BF16 or **37.88 GB (35.28 GiB)** in FP8.
   - **Fused 3D MoE Experts (`Qwen4MoeTextExperts`)**: The 256 routed experts (64.42 GB BF16) are stored as raw 3D `nn.Parameter` tensors (`gate_up_proj`, `down_proj`), **not `nn.Linear`**. Consequently, **vanilla `bitsandbytes` 4-bit QLoRA does NOT quantize the 64.42 GB routed experts** (verified in `transformers v5.26.0` `quantizer_bnb_4bit.py`).
   - **No FlashAttention-2 in `transformers` for Qwen4**: `Qwen4MoePreTrainedModel._supports_flash_attn = False` (must use `attn_implementation="sdpa"`).
   - **Custom `tiktoken` Tokenizer**: `Qwen4-35B-A3B` requires `pip install tiktoken` and `trust_remote_code=True` with `apply_chat_template(..., tokenize=True)` for exact control-token IDs.
3. **Critical Hybrid Attention LoRA & vLLM Finding (Applies to BOTH Models)**:
   - Both models use a **3:1 hybrid layout** (75% Gated DeltaNet `linear_attention`, 25% `full_attention`: 48+16 layers on Qwen3.8; 30+10 layers on Qwen4). Targeting only `q_proj/k_proj/v_proj/o_proj` misses 75% of attention layers. LoRA targets must include Gated DeltaNet projections (`in_proj_qkv`, `in_proj_z`, `out_proj`, optionally `in_proj_a`, `in_proj_b`).
   - **Both models support native vLLM `--enable-lora` serving** (`SupportsLoRA` verified in `vllm` `main` for `Qwen3_5` and `Qwen4Exp`, with full `packed_modules_mapping` for both `qkv_proj` and `in_proj_qkvz`/`in_proj_ba`). This lets Tenon evaluate and ship **lightweight LoRA adapters (~42–467 MB)** without duplicating 56–114 GB merged checkpoints on Colab's 236 GB disk.
   - **vLLM Qwen4 on Colab (No Docker)**: PyPI `vllm==0.34.0` (2026-11-16) predates Qwen4 (2026-12-03), and Colab has no native Docker daemon for `vllm/vllm-openai:qwen4`. Install vLLM nightly wheel (`vllm-0.35.0rc1.dev301+...` from `https://wheels.vllm.ai/nightly/`) or SGLang Qwen4 PR `#55182`.
4. **Cloud & Local Readiness**:
   - **Colab**: **1,718.64 compute units** available, **0 active sessions**, `0.00/hr` burn.
   - **Hugging Face**: `hf` v2.4.0 authenticated as `yanauto`.
   - **Local Mac**: Apple Silicon `arm64`, 32 GB RAM, **97 GiB free disk** (lower than prior ~150 GB estimate — strictly no multi-GB weights locally). `cyber/` is **not yet a git repository**. `uv 0.11.19` cleanly resolves all required packages (`torch 2.15.0`, `transformers 5.26.0`, `peft 0.22.0`, `trl 1.19.0`, `semgrep 1.188.0`, `pytest 9.2.0`, `tiktoken 0.14.0`, `datasets 5.2.0`) on macOS arm64 Python 3.12/3.13.
5. **Recommended Colab GPU Pick**: **Colab `G4` (RTX PRO 6000 Blackwell, 96 GB VRAM / 172 GB RAM / 236 GB disk, ~10.05 units/hr, NO `--high-mem`)** is the primary workhorse for **both** models (especially mandatory for `Qwen4-35B-A3B` BF16 LoRA training and 1-shot no-lottery provisioning). Use **`A100 80GB --high-mem` (~8.88 units/hr)** only as a fallback for `Qwen3.8-27B` QLoRA/FP8 eval or `Qwen4-35B-A3B-FP8` eval; avoid `H100` (~18 units/hr) unless wall-clock time strictly dominates cost.

---

## 1. Target Base Models Reconnaissance (Live HF API & Safetensors Verification)

### 1.1 Exact Hugging Face Repositories (Verified 2026-12-05)

Live search via `https://huggingface.co/api/models?author=Qwen&search=...` confirmed the full release lineup for both families. Neither model has separate `-Instruct` or `-Thinking` variants — both are unified post-trained multimodal models with runtime thinking control.

| Repo ID | Revision SHA (HEAD) | Created (UTC) | License / Gated | Shards | Safetensors Size | Total Repo Size | Notes |
|---|---|---|---|---:|---:|---:|---|
| `Qwen/Qwen3.8-27B` | `37561816e66b5b9153b1b64c10968c18c1e6f4a0` | 2026-08-05 | Apache-2.0 / Ungated | 18 | 55.56 GB (51.75 GiB) | 55.59 GB (51.77 GiB) | Primary BF16 dense base |
| `Qwen/Qwen3.8-27B-FP8` | `c3a462cc3d38cf351f3b26cbd763469eeb74ef81` | 2026-08-13 | Apache-2.0 / Ungated | 66 | 30.87 GB (28.75 GiB) | 30.89 GB (28.77 GiB) | Block-FP8 (128×128, `e4m3`) |
| `Qwen/Qwen4-35B-A3B` | `849378c8db0d4537b7c6731738147378729d8920` | 2026-12-03 | Apache-2.0 / Ungated | 33 | 113.65 GB (105.84 GiB) | 113.68 GB (105.87 GiB) | Primary BF16 MoE + PLE base |
| `Qwen/Qwen4-35B-A3B-FP8` | `4d35041fcd017a5608bd83bb65388757919d029c` | 2026-12-03 | Apache-2.0 / Ungated | 33 | 60.17 GB (56.03 GiB) | 60.20 GB (56.07 GiB) | FP8 MoE experts + FP8 PLE; **attn/shared/HC stay BF16** |

*(Other Qwen3.8 siblings found: `Qwen/Qwen3.8-Flash-Next` [early Qwen4 architecture preview], `Qwen/Qwen3.8-2.4T-A95B`, plus FP8 variants. Community 4-bit builds exist for Qwen3.8, e.g. `unsloth/Qwen3.8-27B-unsloth-bnb-4bit`, `Inferact/Qwen3.8-27B-NVFP4`, `RedHatAI/Qwen3.8-27B-MXFP4`.)*

### 1.2 Architecture Comparison (`config.json` Live Fields)

| Config Field | `Qwen/Qwen3.8-27B` | `Qwen/Qwen4-35B-A3B` |
|---|---|---|
| Top-level Architecture | `Qwen3_5ForConditionalGeneration` (`Qwen3_5ForCausalLM` for text-only) | `Qwen4MoeForConditionalGeneration` (`Qwen4MoeForCausalLM` for text-only) |
| `model_type` / `text_config.model_type` | `qwen3_5` / `qwen3_5_text` | `qwen4_moe` / `qwen4_moe_text` |
| `transformers_version` in `config.json` | `5.8.0.dev0` (min **`transformers>=5.8.0`**) | `5.26.0.dev0` (min **`transformers>=5.26.0`**, released 2026-12-04) |
| `dtype` / `mamba_ssm_dtype` | `bfloat16` / `float32` | `bfloat16` / `float32` |
| `hidden_size` | `5120` | `2048` |
| `num_hidden_layers` | `64` | `40` |
| Hybrid Layer Layout (`full_attention_interval: 4`) | `16 × (3 × linear_attention + 1 × full_attention)` = **48 Gated DeltaNet + 16 Gated Attention** | `10 × (3 × linear_attention + 1 × full_attention)` = **30 Gated DeltaNet + 10 Qwen Sparse Attention (QSA)** |
| Linear Attention (Gated DeltaNet) | 16 QK heads, 48 V heads, `head_dim=128`, `conv_kernel_dim=4`, `output_gate_type=swish` | 16 QK heads, 32 V heads, `head_dim=128`, `conv_kernel_dim=4`, `output_gate_type=sigmoid` |
| Full / Sparse Attention | 24 Q heads (2× gated `q_proj`), 4 KV heads, `head_dim=256`, `partial_rotary_factor=0.25` (RoPE dim 64) | 16 Q heads (2× gated `q_proj`), 2 KV heads, `head_dim=256`, `partial_rotary_factor=0.25` + **QSA Indexer** (4 Q heads, 1 KV head, `dim=128`, `compress_ratio=4`, `budget=2048` tokens / 512 blocks) |
| FFN / MoE Topology | Dense SwiGLU (`intermediate_size=17408`) | **256 routed experts** (`num_experts_per_tok=8`, `moe_intermediate_size=512`) + **1 gated shared expert** (`shared_expert_intermediate_size=512`), `router_aux_loss_coef=0.001` |
| Residual Structure | Standard residual (`input_layernorm` / `post_attention_layernorm`) | **Gated Hyper-Connections (`hc_count=4`, `hc_lowrank=256`)** — 4-stream residual highway with `attn_hyper_connection` & `mlp_hyper_connection` per layer |
| Per-Layer Embeddings (PLE / Engram) | None | **`ple_layer_ids: [2]`** (0-indexed layer 1): `ngram_size=3`, `ngram_vocab_size_base=10,000,000`, `heads_per_ngram=8`, `ple_embed_dim=2048`, `split_ngram_parts=128`, `ple_conv_kernel_size=4` |
| `vocab_size` / `tie_word_embeddings` | `248,320` (padded) / `false` | `248,320` (padded) / `false` |
| `max_position_embeddings` | `262,144` native (1M via YaRN) | **`1,048,576` native (1M)** |
| Vision Encoder (`vision_config`) | 27-layer ViT (`hidden=1152`, `out=5120`) | 27-layer ViT (`hidden=1152`, `out=2048`) |
| MTP Draft Head | `mtp_num_hidden_layers: 1` (dense full attn) | `mtp_num_hidden_layers: 1` (MoE + QSA + HC) |

### 1.3 Byte-Accurate Component Parameter & Memory Breakdown (Verified from Safetensors Headers)

Read directly from every shard's safetensors JSON header via HTTP Range requests (no weights downloaded).

#### `Qwen/Qwen3.8-27B` (BF16 vs FP8)

| Component | Params (B) | BF16 Size (GB / GiB) | FP8 Size (GB / GiB) | FP8 Dtypes | Loaded in Text-Only `CausalLM`? |
|---|---:|---:|---:|---|---|
| `dense_mlp` (64 layers) | 17.113 | 34.23 GB (31.88 GiB) | 17.11 GB (15.94 GiB) | `F8_E4M3` + `BF16` scales | Yes (GPU) |
| `linear_attn` (48 layers) | 5.562 | 11.12 GB (10.36 GiB) | 5.59 GB (5.20 GiB) | `F8_E4M3` + `BF16` | Yes (GPU) |
| `full_attn` (16 layers) | 1.678 | 3.36 GB (3.13 GiB) | 1.68 GB (1.56 GiB) | `F8_E4M3` + `BF16` | Yes (GPU) |
| `embed_tokens` `[248320, 5120]` | 1.271 | 2.54 GB (2.37 GiB) | 2.54 GB (2.37 GiB) | `BF16` | Yes (GPU or RAM offload) |
| `lm_head` `[248320, 5120]` | 1.271 | 2.54 GB (2.37 GiB) | 2.54 GB (2.37 GiB) | `BF16` | Yes (GPU) |
| `vision_encoder` (27 blocks) | 0.461 | 0.92 GB (0.86 GiB) | 0.92 GB (0.86 GiB) | `BF16` | **Skipped** (`_keys_to_ignore` / `--language-model-only`) |
| `mtp_head` (1 layer) | 0.425 | 0.85 GB (0.79 GiB) | 0.48 GB (0.44 GiB) | `F8_E4M3` + `BF16` | **Skipped** in `transformers`; optional in vLLM |
| `norms` | 0.001 | <0.01 GB | <0.01 GB | `BF16` | Yes (GPU) |
| **Total on Disk** | **27.781** | **55.56 GB (51.75 GiB)** | **30.87 GB (28.75 GiB)** | — | — |
| **Text-Only GPU Weights (no ViT/MTP)** | **26.895** | **53.79 GB (50.10 GiB)** | **29.47 GB (27.45 GiB)** | — | — |

#### `Qwen/Qwen4-35B-A3B` (BF16 vs FP8)

| Component | Params (B) | BF16 Size (GB / GiB) | FP8 Size (GB / GiB) | FP8 Dtypes | Placement in `transformers` / `vLLM` |
|---|---:|---:|---:|---|---|
| `moe_experts` (40L × 256E fused 3D) | 32.212 | **64.42 GB (60.00 GiB)** | **32.22 GB (30.01 GiB)** | `F8_E4M3` + `F32` scales | GPU (frozen in attn+shared LoRA) |
| `ple_ngram_table` (layer 1, 128 shards) | 20.480 | **40.96 GB (38.15 GiB)** | **20.48 GB (19.07 GiB)** | `F8_E4M3` + `BF16` scales | **CPU RAM by default** (`_no_placement_params` / vLLM host offload) |
| `linear_attn` (30 layers) | 1.012 | 2.02 GB (1.88 GiB) | **2.02 GB (1.88 GiB)** | **`BF16` (unquantized!)** | GPU (LoRA target) |
| `mtp_head` (1 MoE layer) | 0.859 | 1.72 GB (1.60 GiB) | 0.91 GB (0.85 GiB) | `F8_E4M3` + `BF16` | **Skipped** in `transformers`; optional in vLLM |
| `embed_tokens` `[248320, 2048]` | 0.509 | 1.02 GB (0.95 GiB) | **1.02 GB (0.95 GiB)** | **`BF16`** | GPU |
| `lm_head` `[248320, 2048]` | 0.509 | 1.02 GB (0.95 GiB) | **1.02 GB (0.95 GiB)** | **`BF16`** | GPU |
| `vision_encoder` (27 blocks) | 0.447 | 0.89 GB (0.83 GiB) | **0.89 GB (0.83 GiB)** | **`BF16`** | **Skipped** in `CausalLM` / `--language-model-only` |
| `hyper_connections` (80 blocks + mixer) | 0.343 | 0.69 GB (0.64 GiB) | **0.69 GB (0.64 GiB)** | **`BF16`** | GPU (optional LoRA target) |
| `full_attn` (10 QSA layers) | 0.273 | 0.55 GB (0.51 GiB) | **0.55 GB (0.51 GiB)** | **`BF16` (unquantized!)** | GPU (LoRA target) |
| `moe_shared_expert` (40 layers) | 0.126 | 0.25 GB (0.23 GiB) | **0.25 GB (0.23 GiB)** | **`BF16` (unquantized!)** | GPU (LoRA target) |
| `ple_proj_conv` + `moe_router_gate` + `full_attn_indexer` | 0.055 | 0.11 GB (0.10 GiB) | **0.11 GB (0.10 GiB)** | **`BF16`** (`I64` offsets) | GPU |
| **Total on Disk** | **56.823** | **113.65 GB (105.84 GiB)** | **60.16 GB (56.03 GiB)** | — | — |
| **GPU-Resident (Text-Only, PLE on CPU, no ViT/MTP)** | **35.037** | **70.08 GB (65.27 GiB)** | **37.88 GB (35.28 GiB)** | — | — |
| **GPU-Resident (Full vLLM w/ ViT + MTP, PLE on CPU)** | **36.343** | **72.69 GB (67.70 GiB)** | **39.68 GB (36.96 GiB)** | — | Matches official vLLM recipe (`72.7 GB` / `39.7 GB`) |
| **Host CPU RAM Resident (PLE table)** | **20.480** | **40.96 GB (38.15 GiB)** | **20.48 GB (19.07 GiB)** | — | Matches official vLLM recipe (`41 GB` / `20.5 GB`) |

> **Key Architectural Insight for `Qwen4-35B-A3B-FP8`**: Notice from `config.json` (`modules_to_not_convert`: 809 entries) and exact shard dtypes that **only `moe_experts`, `ple_ngram_table`, and `mtp_head` are quantized to FP8** — every single attention projection (`linear_attn` + `full_attn`), `shared_expert`, `hyper_connections`, `embed_tokens`, and `lm_head` remains **native BF16**! This is a huge advantage for attention+shared-expert LoRA adapters trained on BF16 and evaluated or served on FP8 (and for FP8-backbone training).

---

## 2. Tokenizer, Chat Template, Thinking Control & Tool-Calling Protocol

| Feature | `Qwen/Qwen3.8-27B` | `Qwen/Qwen4-35B-A3B` |
|---|---|---|
| Tokenizer Implementation | Standard HF fast BPE (`tokenizer.json` + `chat_template.jinja`), no `trust_remote_code` needed | **Custom `tiktoken`-based encoder** (`encoding_qwen4.py`, `tokenization_qwen4.py`, `tiktoken.model`). **Requires `pip install tiktoken` and `trust_remote_code=True`** |
| Backward-Compat Jinja Template | Primary (`chat_template.jinja`) | `subfolder="tokenizer-compat"` exists for legacy tooling, **NOT recommended** for training (re-tokenizing flat strings turns literal `<think>` in user code/prompts into different token IDs vs reference encoder) |
| Special Token IDs (shared vocab) | `248044` `<\|endoftext\|>`, `248045` `<\|im_start\|>`, `248046` `<\|im_end\|>`, `248058` `<tool_call>`, `248059` `</tool_call>`, `eos_token_id: [248046, 248044]` | Same core IDs + `248068` `<think>` protocol token (anti-injection: user text is tokenized with `allow_special=False` so `<think>` in source code is tokenized as plain text, never a control token!) |
| Thinking Controls (`chat_template_kwargs`) | `enable_thinking` (default `True`), `reasoning_effort` (`"xhigh"` [default], `"medium"`, `"low"`), `preserve_thinking` (default `True`). Template injects `Reasoning effort is set to ...` into system prompt and opens assistant turn with `<think>\n` (or `<think>\n\n</think>\n\n` when `enable_thinking=False`). | `reasoning_effort` (`"xhigh"`, `"high"` [default], `"low"`, `"off"` in tokenizer; **`"none"` in vLLM OpenAI API**), `enable_thinking` (must not conflict with `reasoning_effort`), `preserve_thinking` (default `True`). Opens assistant turn with `<think>` (or `<think></think>` when `off`). |
| Assistant Loss Mask (`{% generation %}`) | Wraps `<think>\n{reasoning}\n</think>\n\n{content}{tool_calls}<\|im_end\|>` | Keeps prefilled `<think>` outside loss mask; masks out media placeholders; `apply_chat_template(..., tokenize=True, return_dict=True)` produces exact training IDs |
| Tool-Calling Wire Format | XML blocks: `<tool_call>\n<function=name>\n<parameter=arg>\nval\n</parameter>\n</function>\n</tool_call>`. Tool responses wrapped in `<\|im_start\|>user\n<tool_response>...</tool_response><\|im_end\|>`! | Same XML `<tool_call><function=...><parameter=...>...</parameter></function></tool_call>`, **BUT** tool responses use a dedicated **`tool` role** (`<\|im_start\|>tool\n...\n<\|im_end\|>\n`) and preserve call-ID ordering. |
| Official Parsers (vLLM / SGLang) | vLLM: `--reasoning-parser qwen3 --tool-call-parser qwen3_coder` | vLLM: `--reasoning-parser qwen4 --tool-call-parser qwen4`; Reference parser: `parse_assistant_response_ids` in `encoding_qwen4.py`; SGLang: `qwen4_detector.py` |
| Official Sampling Defaults (`generation_config.json` & README) | Thinking: `temp=1.0, top_p=0.95, top_k=20, presence_penalty=0.0`; Non-thinking: `temp=0.7, top_p=0.80, top_k=20, presence_penalty=1.5` | Same (`temp=1.0, top_p=0.95, top_k=20` for thinking; `temp=0.7, top_p=0.80, top_k=20, presence_penalty=1.5` for non-thinking) |

> **Tenon Harness Design Implication**: Because `Qwen3.8-27B` and `Qwen4-35B-A3B` differ on (1) `reasoning_effort` valid values (`xhigh/medium/low` vs `xhigh/high/low/off|none`), (2) `tool` role wire framing (`user`+`<tool_response>` vs native `tool` role), and (3) `tiktoken` direct-ID encoding on Qwen4 (crucial for AppSec code inputs containing literal `<think>` or XML tags!), Tenon's `models/` adapter layer must encapsulate chat encoding & response parsing per model family rather than hardcoding Jinja string rendering.

---

## 3. Ecosystem Compatibility & Verified Gotchas (`transformers`, `peft`, `trl`, `vllm`, `sglang`, `unsloth`)

### 3.1 Live PyPI / Upstream Version Matrix (Verified 2026-12-05)

| Package | Latest PyPI (Date) | Python Constraint | `Qwen3.8-27B` Status | `Qwen4-35B-A3B` Status |
|---|---|---|---|---|
| `transformers` | `5.26.0` (2026-12-04) | `>=3.11` | Native (`qwen3_5`, req `>=5.8.0`) | **Native in `5.26.0`** (`qwen4_moe`, req `>=5.26.0`) |
| `peft` | `0.22.0` (2026-11-19) | `>=3.11` | Native (`LoraConfig` explicit targets) | Native for `nn.Linear` + `target_parameters` for 3D `nn.Parameter` |
| `trl` | `1.19.0` (2026-11-25) | `>=3.11` | Native (`SFTTrainer`, `GRPOTrainer`, `DPOTrainer`) | Native w/ pre-tokenized `input_ids` and **`packing=False`** |
| `vllm` | `0.34.0` (2026-11-16) / **nightly `0.35.0rc1.dev301`** | `>=3.11,<3.15` | Native in PyPI `>=0.17.0` (`Qwen3_5`, `SupportsLoRA`) | **NOT in `0.34.0` PyPI!** In `vllm` `main` (`Qwen4Exp`, `SupportsLoRA`) & nightly wheel `wheels.vllm.ai/nightly/` (and Docker `vllm/vllm-openai:qwen4`, unusable on Colab) |
| `sglang` | `1.0.0` (2026-12-01) | `>=3.11` | Native | Day-0 source build from PR `refs/pull/55182/head` (non-Docker Colab option if vLLM nightly hits a snag) |
| `bitsandbytes` | `0.50.2` (2026-08-27) | `>=3.10` | Full 4-bit QLoRA works cleanly (all MLP/attn are `nn.Linear`) | **DOES NOT quantize 64.42 GB fused 3D MoE experts** (`nn.Parameter`, not `nn.Linear`)! |
| `flash-linear-attention` | `0.6.1` (2026-12-03) | `>=3.10` | Strongly recommended (`--no-deps` + `einops`) for 48 GDN layers | Strongly recommended (`--no-deps` + `einops`) for 30 GDN layers |
| `causal-conv1d` | `1.7.0` (2026-08-20) | `>=3.9` | **Skip on Colab** (no prebuilt wheel → >10m CUDA build; PyTorch `F.conv1d` fallback for k=4 is fast) | **Skip on Colab** (same reason) |
| `tiktoken` | `0.14.0` (2026-08-17) | `>=3.9` | Not required | **Mandatory** for reference tokenizer (`trust_remote_code=True`) |
| `semgrep` | `1.188.0` (2026-12-02) | `>=3.10` | N/A (verifier tool) | N/A (verifier tool; resolves cleanly via `uv` on macOS arm64 & Linux) |

### 3.2 Critical Verified Gotchas (Would Break Naive Code)

1. **`Qwen4MoePreTrainedModel._supports_flash_attn = False` (`modeling_qwen4_moe.py:999`)**:
   - Passing `attn_implementation="flash_attention_2"` raises an error on Qwen4 (comment in `transformers v5.26.0`: `# flash-mla kernels need a bit more work`). Always use `attn_implementation="sdpa"` for `Qwen4-35B-A3B` (while `Qwen3_5PreTrainedModel._supports_flash_attn = True` supports both `sdpa` and `flash_attention_2`).
2. **Use `*ForCausalLM`, NOT `*ForConditionalGeneration`, for Text-Only AppSec Training**:
   - Both `Qwen3_5ForCausalLM` (`modeling_qwen3_5.py:1742`) and `Qwen4MoeForCausalLM` (`modeling_qwen4_moe.py:2488`) declare `_keys_to_ignore_on_load_unexpected = [r"^mtp.*", r"^model.visual.*"]`. Loading them skips Vision + MTP cleanly, saves 1.77 GB (Qwen3.8) / 2.61 GB (Qwen4) VRAM, and guarantees LoRA never wraps visual tower weights.
   - *(Note: Verify weight prefix mapping `model.language_model.* -> model.*` and PEFT adapter key-prefix parity vs vLLM `--language-model-only --enable-lora` in the Colab `T4`/`L4` tiny isomorphic test and Stage 0.5 G4 gate! If `AutoModelForCausalLM.from_pretrained` requires `ForConditionalGeneration` due to `architectures` in `config.json`, explicitly import `Qwen3_5ForCausalLM` / `Qwen4MoeForCausalLM` or freeze `model.visual` and filter LoRA targets to `language_model`.)*
3. **Hybrid Attention LoRA `target_modules` & Exact vLLM `--enable-lora` Compatibility**:
   - `PEFT v0.22.0` `TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING` has entries for `qwen2`/`qwen3` only — **not `qwen3_5` or `qwen4_moe`**. You **must** pass explicit `target_modules`.
   - Verified `vllm` `main` `packed_modules_mapping` (`vllm/model_executor/models/qwen3_5.py:311` and `vllm/models/qwen4_exp/nvidia/model.py:820`):
     - **Qwen3.8-27B (`SupportsLoRA` = Yes)**:
       - Full attention (16L): `q_proj`, `k_proj`, `v_proj`, `o_proj`
       - Linear attention GDN (48L): `in_proj_qkv`, `in_proj_z`, `out_proj` (and optionally `in_proj_a`, `in_proj_b`)
       - Dense MLP (64L): `gate_proj`, `up_proj`, `down_proj`
       - Exact LoRA trainable size (all text projections above): `r=16` → **116.73M params (233.5 MB BF16)**; `r=32` → **233.46M params (466.9 MB BF16)**.
     - **Qwen4-35B-A3B (`SupportsLoRA` = Yes)**:
       - Recommended Phase-1 **Attention + Shared Expert LoRA** (matches Unsloth/upstream best practice and stays 100% on BF16 layers even in the FP8 checkpoint!):
         - Full QSA attention (10L): `q_proj`, `k_proj`, `v_proj`, `o_proj`
         - Linear attention GDN (30L): `in_proj_qkv`, `in_proj_z`, `out_proj` (and optionally `in_proj_a`, `in_proj_b`)
         - Shared expert MLP (40L): `gate_proj`, `up_proj`, `down_proj`
         - Exact LoRA trainable size: `r=16` → **21.17M params (42.3 MB BF16)**; `r=32` → **42.33M params (84.7 MB BF16)**!
       - Optional expansion (still mapped in vLLM `packed_modules_mapping`): `hyper_connections` (`input_mix_weight_down`, `input_mix_weight_up` — adds 21.63M @ `r=16`) or `ple` projections (`key_proj`, `value_proj`).
       - **Avoid targeting `mlp.experts` via `target_parameters` in Round 1**: PEFT `0.22.0` supports `target_parameters=["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]`, but (a) `LoraConfig` docs warn of `torch.compile` graph breaks, (b) vLLM `SupportsLoRA` does NOT map 3D fused routed-expert LoRA adapters out-of-the-box, and (c) routed-expert adaptation increases overfitting risk on small defensive datasets.
4. **Qwen4 `bitsandbytes` 4-bit QLoRA Trap & FP8 Training Alternative**:
   - Because `Qwen4MoeTextExperts` holds `gate_up_proj` and `down_proj` as 3D `nn.Parameter`s, `Bnb4BitHfQuantizer` skips all 32.21B expert params (leaving 64.42 GB in BF16).
   - **Recommended Qwen4 training path on Colab G4 (96 GB VRAM, 172 GB RAM)**:
     - **Primary (Zero Quantization Risk)**: **Native BF16 LoRA (`Qwen/Qwen4-35B-A3B`)** with `transformers v5.26.0` automatic PLE CPU offload (`_no_placement_params`), `Qwen4MoeForCausalLM` (text-only: **65.27 GiB GPU weights**, **38.15 GiB CPU RAM**), gradient checkpointing (`use_reentrant=False`), `adamw_8bit`, `packing=False`, `batch_size=1`, `max_seq_len=2048–4096`. Leaves **~30.3 GiB VRAM headroom** on G4!
     - **Fallback / High-Context / GRPO Path**: Load `Qwen/Qwen4-35B-A3B-FP8` (`FineGrainedFP8HfQuantizer.is_trainable=True` in `transformers v5.26.0`, or Unsloth Block Swap — verified by Unsloth on RTX PRO 6000 96 GB at 75.4–82.8 GiB peak). In FP8, frozen `moe_experts` shrink to **30.01 GiB VRAM** and frozen PLE to **19.07 GiB RAM**, while all LoRA-targeted attention/shared-expert layers remain **native BF16**, yielding **~60 GiB VRAM headroom** on G4 (and even fitting A100/H100 80 GB)! *(Must run a 3-step forward/backward smoke test on Colab to verify `FineGrainedFP8` backward pass through frozen FP8 experts on SM120 before committing to a long run.)*
5. **Qwen4 `packing=False` Mandate**:
   - Unsloth documented cross-sequence contamination in Qwen4/Flash-Next when `packing=True` due to QSA sparse attention and PLE n-gram hashing (`unsloth#17827`). Always set `packing=False` for Qwen4 SFT.
6. **Colab Pre-Installed `torchao 0.10.0` vs `peft >= 0.21` Crash**:
   - Verified in sibling `qwen38-heretic/remote/setup.sh`: Colab images ship `torchao==0.10.0`, which causes `peft>=0.21` (`0.22.0`) to throw an import/version error during LoRA injection. Always run `pip uninstall -y torchao` (or upgrade `torchao>=0.16`) during remote VM setup.
7. **Qwen4 `vLLM` NVFP4 KV Cache + `--disable-flashinfer-autotune` + No-Docker Wheel**:
   - Qwen4 was QAT-trained for native NVFP4 KV cache (`--kv-cache-dtype nvfp4`, ~3.6× smaller than BF16, plus `--attention-config.indexer_kv_dtype fp8`). Note: RTX PRO 6000 Blackwell is SM120 (verify NVFP4 KV kernel availability on SM120 at startup; fallback to `--kv-cache-dtype fp8` if SM120 lacks a specific NVFP4 kernel — vLLM recipe explicitly notes SM121 GB10 falls back to FP8).
   - Install vLLM for Qwen4 on Colab via:
     `uv pip install --system --pre "vllm" --extra-index-url https://wheels.vllm.ai/nightly/cu128` (verify exact CUDA wheel index matching Colab's PyTorch CUDA version at VM boot; `wheels.vllm.ai/nightly/vllm/` currently serves `vllm-0.35.0rc1.dev301+g8eb329d25-cp38-abi3-manylinux_2_28_x86_64.whl`).
8. **PEFT `merge_and_unload()` Verification**:
   - Do not blindly trust `merge_and_unload()` on hybrid models without verifying tensor diff norms (`max_abs_diff > 0`). Prefer keeping adapters unmerged (`adapter_model.safetensors`, ~42–467 MB) and serving via vLLM `--enable-lora --lora-modules`, which also eliminates needing a second 56–114 GB full checkpoint copy on disk!

---

## 4. Local Mac & Cloud Infrastructure Status (Verified 2026-12-05 18:07 CST)

### 4.1 Local Machine Status (Apple Silicon Mac)

| Check | Live Verified Output | Action / Implication |
|---|---|---|
| Hardware / OS | `arm64` (Apple Silicon M5), **32.0 GB RAM**, macOS `27.2.1` (`26B131`) | Code authoring, non-model pure-Python unit tests (parsers, split-leakage auditor, harness, `semgrep`/`pytest` verifiers, reports), dataset prep, Git, and Colab orchestration ONLY. **ZERO local model execution (not even tiny isomorphic torch models) and NEVER download multi-GB weights locally.** |
| Disk Space (`df -h`) | `/System/Volumes/Data`: `460 GiB` total, `332 GiB` used, **`97 GiB` available** (`78%` full) | Tighter than workspace doc's older `~150 GB` figure; strictly keep local artifacts lightweight (`runs/` logs, datasets, tiny adapters <500 MB). |
| Git Repo (`cyber/`) | `fatal: not a git repository` (prior to initialization) | Needs `git init` inside the repository root (`cyber/`) before implementation begins (`.gitignore` already exists at `.gitignore`). |
| CLI Tools Installed | `uv 0.11.19`, `python3 3.13.14` (pyenv; uv/brew also have `3.11.15`, `3.12.13`, `3.14.7`, `3.15.2`), `git` (`/opt/homebrew/bin/git`), `pytest 9.1.1`, `hf 2.4.0`, `colab 0.8.0` (0.8.1 available) | `semgrep` and `ruff` are NOT globally installed; manage them cleanly inside `cyber/.venv` via `uv` (`pyproject.toml`). |
| Global Python Packages | `torch`, `transformers`, `peft`, `trl`, `datasets`, `accelerate`, `bitsandbytes`, `safetensors`, `huggingface-hub`, `semgrep`, `vllm`, `mlx` = **all `NOT_INSTALLED`** in default pyenv | Clean slate for a dedicated `uv`-managed `.venv` inside `cyber/`. |
| `uv pip compile` Dry-Run (macOS arm64, Python 3.12 & 3.13) | **PASS** — cleanly resolved: `torch==2.15.0`, `transformers==5.26.0`, `peft==0.22.0`, `trl==1.19.0`, `datasets==5.2.0`, `accelerate==1.16.0`, `safetensors==0.8.0`, `huggingface-hub==2.6.0`, `tiktoken==0.14.0`, `semgrep==1.188.0`, `pytest==9.2.0` | Pin `requires-python = ">=3.11,<3.14"` (or `>=3.12,<3.14`) so macOS local `uv` and Linux/Colab `vllm` (`<3.15`) share identical resolution. |

### 4.2 Google Colab & Hugging Face CLI Status (Read-Only Check)

- **Colab CLI (`colab` v0.8.0)** with `certifi` CA bundle workaround (`REQUESTS_CA_BUNDLE="$CA" SSL_CERT_FILE="$CA"`):
  - `Current balance: 1718.64 compute units`
  - `Usage rate: 0.00/hr`
  - `Active assignments: 0` (`No active sessions found on server.`)
- **Hugging Face CLI (`hf` v2.4.0)** with `env -u REQUESTS_CA_BUNDLE -u SSL_CERT_FILE`:
  - `hf auth whoami` → `user=yanauto` (valid, ready for private repo creation/upload; no token values inspected or logged).

### 4.3 Reusable Colab Automation Patterns (Audited Infra Patterns)

Adapted from prior Colab GPU automation templates (`lib.sh`, `roll.sh`, `pull.sh`, `fetch_model.py`, `upload.sh`):

| Pattern | Source Pattern | How Tenon Should Reuse It |
|---|---|---|
| Agent Shell TLS Fix | `lib.sh` (`_colab_ca` / `colab_cmd`) | Always resolve `certifi.where()` from `$HOME/.local/share/uv/tools/google-colab-cli/bin/python` for `colab`; `env -u REQUESTS_CA_BUNDLE -u SSL_CERT_FILE` for `hf`. |
| Reliable Remote Execution (`_rsh`) | `lib.sh` (`RSH_RUNNER`, `_rsh`) | Wrap bash inside Python via `colab exec -s <session> --timeout <idle>` and emit `__RSH_RC__=<rc>` sentinel (avoids rate-limited `colab ssh` 429s and propagates true exit codes; returns `255` on disconnect/timeout). |
| Multi-Tier Provisioning + Validation | `roll.sh` | Default fallback order `G4 H100 A100` (or `G4 A100` for cost control). **Never pass `--high-mem` for `G4`/`H100`/`L4`** (returns HTTP 400); pass `--high-mem` only for `A100`/`T4`. Probe `GPU_NAME`, `GPU_MIB`, `RAM_KIB`, `DISK_FREE_KIB` after 8s warmup, reject `< MIN_VRAM_MIB`, and `trap cleanup EXIT` to auto-`colab stop` on interrupt. |
| Revision-Pinned Resumable Download | `remote/fetch_model.py` | Pin `info.sha` via `HfApi().model_info()`, run `snapshot_download(..., revision=sha, local_dir=..., max_workers=4)` (cap at 4 workers on `Qwen4-35B-A3B` BF16 to bound transient `.incomplete` disk overhead to ~14 GB) with `HF_XET_HIGH_PERFORMANCE=1` & `HF_HUB_ENABLE_HF_TRANSFER=1`, track actual allocated disk blocks (`st_blocks * 512`), and verify exact byte size of every file before writing `download.done`. |
| Token-Safe HF Upload | `remote/upload.sh` | Upload token via temp file `/content/hf_token` (never CLI args/git/logs), target public release repos (`yanauto/Qwen3.8-27B-Tenon`, `yanauto/Qwen4-35B-A3B-Tenon`) after full pre-public sanitization audit, and `rm -f /content/hf_token` immediately after upload. |
| Periodic Progress Pull | `pull.sh` | Pack logs, JSONL predictions, metrics, checkpoints into `/content/work/pull_bundle.tar.gz`, pull via `colab download`, unpack to `runs/<session>-<CST-timestamp>/` (gitignored). |

### 4.4 Measured Colab GPU Fleet Specs & Rates (Account Benchmarks)

| `--gpu` Flag | Actual Hardware | VRAM | Host RAM | `/content` Disk | Measured Rate (units/hr) | Availability / Quirks |
|---|---|---:|---:|---:|---:|---|
| **`G4`** (no `--high-mem`) | RTX PRO 6000 Blackwell Server Ed. (SM120) | **96 GB (95.59 GiB / 97,887 MiB)** | **172 GB** | **~236 GB** | **~10.05** (measured 2026-11-17) | Best availability (provisions on 1st try); `--high-mem` returns HTTP 400. |
| **`A100 --high-mem`** | NVIDIA A100 80GB (SM80) | **80 GB (79.2 GiB)** | ~167 GB | ~236 GB | **~8.88** (measured 2026-11-17) | Often returns 503 or needs retries; no native FP8 tensor cores (SM80 < SM89). |
| **`H100`** (no `--high-mem`) | NVIDIA H100 80GB (SM90) | **80 GB (79.2 GiB)** | ~167 GB | ~236 GB | **~18.0** (community estimate; verify via `colab usage`) | Native FP8 tensor cores; ~1.8× cost of G4 with 16 GB *less* VRAM. |
| `L4` / `T4` | L4 24GB / T4 16GB | 24 / 16 GB | ~50 GB | ~200 GB | ~1.6 / ~1.1 | Designated target for tiny isomorphic model smoke tests & toolchain integration tests (zero model execution on local Mac); too small for 27B/35B BF16/FP8. |

*(Always verify live `Usage rate:` via `colab usage` immediately after provisioning any single VM.)*

---

## 5. Exact Hardware, VRAM, System RAM & Disk Budgets

### 5.1 KV Cache & Gated DeltaNet Recurrent State Math (Verified from `config.json`)

Because 75% of layers are linear attention (constant $O(1)$ recurrent state per active sequence), KV cache scales far slower than standard dense Transformers:

- **`Qwen/Qwen3.8-27B`** (16 full-attn layers, 4 KV heads, `head_dim=256`; 48 linear-attn layers, 48 V heads, `128×128` FP32 state):
  - Full-attn KV cache: **64.0 KiB/tok (BF16)** / **32.0 KiB/tok (FP8)** → **2.00 GiB @ 32K ctx** (1.00 GiB FP8); **8.00 GiB @ 128K ctx** (4.00 GiB FP8).
  - Linear-attn fixed SSM+conv state: **~147.8 MiB per active concurrent sequence** (`--max-num-seqs 16` → **2.31 GiB**).
- **`Qwen/Qwen4-35B-A3B`** (10 QSA layers, 2 KV heads, `head_dim=256`; 30 linear-attn layers, 32 V heads, `128×128` FP32 state):
  - Full-attn KV cache: **20.0 KiB/tok (BF16)** / **10.0 KiB/tok (FP8)** / **~5.56 KiB/tok (NVFP4)** → **0.62 GiB @ 32K ctx BF16** (**0.17 GiB NVFP4**); even **1M ctx** is only **~5.56 GiB in NVFP4**!
  - Linear-attn fixed SSM+conv state: **~61.9 MiB per active concurrent sequence** (`--max-num-seqs 16` → **0.97 GiB**).

### 5.2 (a) vLLM Inference Budgets (Baseline & Post-Training Evaluation with `--language-model-only`)

| Workload | Model Weights (GPU) | PLE Table (Host RAM) | KV + SSM + LoRA + CUDA Graph Overhead | Total Peak VRAM | Fits G4 (95.6 GiB)? | Fits H100 (79.2 GiB)? | Fits A100-80G (79.2 GiB)? |
|---|---:|---:|---:|---:|:---:|:---:|:---:|
| `Qwen3.8-27B` **BF16** (`--max-model-len 32768`, 8 seqs, `--enable-lora`) | 50.10 GiB | 0 | ~8–12 GiB (KV FP8/BF16 + 1.2 GiB SSM + 0.5 GiB LoRA + graphs) | **~60–64 GiB** | **YES (32 GiB free)** | **YES (15 GiB free)** | **YES (15 GiB free)** |
| `Qwen3.8-27B-FP8` **FP8** (`--max-model-len 65536`, 16 seqs) | 27.45 GiB | 0 | ~10–14 GiB | **~38–42 GiB** | **YES (54 GiB free)** | **YES (38 GiB free)** | Degraded (SM80 Marlin W8A16 fallback) |
| `Qwen4-35B-A3B` **BF16** (`--max-model-len 32768`, 8 seqs, `--enable-lora`) | **65.27 GiB** (67.70 w/ ViT+MTP) | **38.15 GiB** (~52 GiB total RAM) | ~8–12 GiB (NVFP4/FP8 KV + 0.5 GiB SSM + 0.1 GiB LoRA + graphs) | **~74–78 GiB** | **YES (18–21 GiB free)** | **TIGHT / RISKY** (only 1–5 GiB margin; OOM w/ long ctx or MTP) | **NO / RISKY** (same) |
| `Qwen4-35B-A3B-FP8` **FP8** (`--max-model-len 65536`, 16 seqs, `--enable-lora`) | **35.28 GiB** (36.96 w/ ViT+MTP) | **19.07 GiB** (~32 GiB total RAM) | ~8–14 GiB | **~44–50 GiB** | **YES (46 GiB free)** | **YES (30 GiB free)** | Avoid (SM80 lacks native FP8/NVFP4) |

> **Recommended Eval Strategy**:
> - For **`Qwen3.8-27B`**: Evaluate **BF16** directly on **G4** (`--language-model-only --enable-lora --reasoning-parser qwen3 --tool-call-parser qwen3_coder --kv-cache-dtype fp8 --max-model-len 32768 --max-num-seqs 8`), so Arm 1 (Base) and Arm 3/4 (Base+LoRA) run on the exact same BF16 engine with zero quantization drift.
> - For **`Qwen4-35B-A3B`**: Evaluate **BF16** on **G4** (if disk allows and exact BF16 parity with training weights is desired, ~76 GiB peak VRAM) **OR** serve **`Qwen4-35B-A3B-FP8`** on **G4** (~46 GiB peak VRAM, 2× faster download & decode, 56 GiB disk) — since all LoRA-adapted attention/shared-expert layers are **BF16** even in the FP8 checkpoint, verify `--enable-lora` on `Qwen4-35B-A3B-FP8` during the first Colab smoke test!

### 5.3 (b) Training Budgets: LoRA SFT & Deterministic-Verifier Iterative RFT / GRPO / DPO

Assumes `gradient_checkpointing=True` (`use_reentrant=False`), `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `bf16=True`, `per_device_train_batch_size=1`, `optim="adamw_8bit"`, `seq_len=2048–4096` (SFT/DPO) or `G=4` rollouts (online GRPO).

| Training Setup | Base Weights (GPU) | Host RAM Peak | LoRA + AdamW-8bit + Grads | Activations + Logits (`seq=2K–4K`, GC on) | Total Peak VRAM | Fits G4 (95.6 GiB)? | Fits H100 / A100-80G (79.2 GiB)? |
|---|---:|---:|---:|---:|---:|:---:|:---:|
| **`Qwen3.8-27B` BF16 LoRA SFT** (`r=16–32`, all text linear, `CausalLM`) | 50.10 GiB | ~18–25 GiB | 0.7–1.4 GiB | ~12–20 GiB (note: `vocab=248K` CE logits @ 4K tok = ~4 GB unless chunked/Liger CE!) | **~64–72 GiB** | **YES (24+ GiB free)** | **YES** (w/ chunked CE / `seq<=3K`) |
| **`Qwen3.8-27B` 4-bit QLoRA SFT** (`bnb` NF4, `r=32`) | ~16.5 GiB | ~18–25 GiB | 1.4 GiB | ~12–18 GiB | **~30–36 GiB** | **YES (60 GiB free)** | **YES (43+ GiB free)** |
| **`Qwen3.8-27B` Iterative RFT / Offline DPO** (vLLM rollout → kill server → BF16 LoRA/DPO w/ cached ref logprobs) | 50.10 GiB (no live ref model!) | ~22–30 GiB | 1.4 GiB | ~14–22 GiB | **~66–74 GiB** | **YES (22+ GiB free)** | **YES** (w/ QLoRA: ~34–40 GiB) |
| **`Qwen3.8-27B` Online GRPO** (single-GPU colocated rollout + policy; LoRA `disable_adapter()` for ref logprobs) | 50.10 GiB (BF16) / 16.5 GiB (QLoRA) | ~25–35 GiB | 1.4 GiB | ~18–26 GiB (BF16) / ~18–24 GiB (QLoRA) | **~70–78 GiB (BF16)** / **~36–42 GiB (QLoRA)** | **YES** (BF16 tight @ 4K; **QLoRA or Iterative RFT much safer**) | **QLoRA / Iterative RFT YES**; BF16 online GRPO risky |
| **`Qwen4-35B-A3B` BF16 LoRA SFT** (`r=16–32`, attn+shared, `CausalLM`, PLE on CPU, `packing=False`) | **65.27 GiB** | **~58–70 GiB** (38.2 GiB PLE + loader + dataset) | **0.13–0.25 GiB** (21M–42M params!) | ~10–18 GiB (`hidden=2048` + 3B active makes activations much smaller than 27B dense!) | **~76–84 GiB** | **YES (12–20 GiB free)** | **NO / OOM** (exceeds 79.2 GiB on 4K seqs) |
| **`Qwen4-35B-A3B` Vanilla BnB 4-bit QLoRA** | **~61.5 GiB** *(BROKEN: 60 GiB experts NOT quantized!)* | ~58–70 GiB | 0.25 GiB | ~10–18 GiB | **~72–80 GiB** | **Pointless** (only saves ~3.8 GiB vs BF16!) | **NO / OOM** |
| **`Qwen4-35B-A3B-FP8` Backbone LoRA SFT / RFT / GRPO** (FP8 frozen experts + FP8 PLE on CPU + BF16 attn/shared LoRA) | **35.28 GiB** | **~35–45 GiB** (19.1 GiB PLE + overhead) | **0.13–0.25 GiB** | ~10–18 GiB | **~46–54 GiB** | **YES (42+ GiB free!)** | **YES on H100 (25+ GiB free)**; avoid A100 SM80 |
| **`Qwen4-35B-A3B` Iterative RFT / Offline DPO (BF16)** (decoupled vLLM rollout → cached ref logprobs → LoRA update) | **65.27 GiB** | **~60–75 GiB** (well under 172 GB G4 RAM!) | **0.25 GiB** | ~12–18 GiB (with chunked CE loss) | **~78–84 GiB** | **YES (12–18 GiB free)** | **NO** (use FP8 backbone on H100 or stay on G4) |

> **Two Huge Engineering Optimizations for Training VRAM**:
> 1. **Chunked Cross-Entropy Loss (`vocab_size = 248,320`)**: Materializing FP32 logits for `(B=1, L=4096, V=248320)` costs **4.07 GB** (and ~8 GB with backward grad!). Use `trl` / Liger / chunked CE loss to cap logit peak at <0.5 GB — critical on both models!
> 2. **Decoupled Iterative RFT (Reject-Sampling / Verified-Rollout SFT + Offline DPO/GRPO with Pre-Computed Reference Logprobs)** vs Single-GPU Colocated Online GRPO:
>    - On a single Colab G4, **decoupled Iterative RFT / Offline DPO** is dramatically faster and safer than colocated TRL online GRPO: (1) spin up vLLM with `--enable-lora` to generate high-throughput `k=4–8` trajectories across all benchmarks/train tasks, (2) run deterministic verifiers (`pytest`, `semgrep --test`, SAST/VEX exact match), (3) stop vLLM to reclaim 100% VRAM, (4) compute reference logprobs in a single `disable_adapter()` pass, and (5) run clean LoRA updates without fighting vLLM+PyTorch dual-allocator fragmentation!
>    - For Qwen4, **pre-tokenize datasets to disk before loading the model** (as noted in Unsloth's Qwen4 guide) and use `dataset_num_proc=1` during training so forked worker processes do not multiply host RAM pressure alongside the 38.2 GiB CPU-resident PLE table.

### 5.4 (c) Colab `/content` Disk Budget (~236 GB Total, ~210–220 GB Usable Free After Base Image)

**Colab `/content` is ~236 GB total (~215 GB free on a fresh VM).** Disk planning is an **existential constraint** for `Qwen4-35B-A3B`:

| Scenario | Base Model on Disk | Python / vLLM / Cache / Datasets | Checkpoints (LoRA-Only!) | Working Headroom | Peak Disk Used | Safe on ~215 GB Free? |
|---|---:|---:|---:|---:|---:|:---:|
| **`Qwen3.8-27B` BF16** (LoRA-only workflow) | 55.6 GB | ~18 GB (`vllm` + `transformers` + `semgrep` + datasets + eval repos) | ~2.5 GB (5 saved LoRA ckpts × 0.47 GB) | ~10 GB (logs, rollouts, HF download temp) | **~86 GB** | **SAFE (~129 GB free)** |
| **`Qwen3.8-27B` BF16 + FP8 co-resident** | 55.6 + 30.9 = 86.5 GB | ~18 GB | ~2.5 GB | ~10 GB | **~117 GB** | **SAFE (~98 GB free)** |
| **`Qwen4-35B-A3B` BF16** (LoRA-only workflow) | **113.7 GB** | ~18 GB | **~0.5 GB** (5 saved LoRA ckpts × 0.085 GB!) | ~15 GB (HF download `.cache/download` temp cleared post-download!) | **~147 GB** | **SAFE (~68 GB free)** — **NEVER create a second 114 GB merged copy!** |
| **`Qwen4-35B-A3B-FP8`** (LoRA-only workflow) | **60.2 GB** | ~18 GB | ~0.5 GB | ~10 GB | **~89 GB** | **VERY SAFE (~126 GB free)** |
| **`Qwen4-35B-A3B` BF16 + Merged Full Export** | 113.7 + 113.7 = **227.4 GB** | ~18 GB | — | — | **~245+ GB** | **WILL FILL DISK & CRASH!** |
| **`Qwen4-35B-A3B` BF16 + `Qwen4-35B-A3B-FP8` simultaneously** | 113.7 + 60.2 = **173.9 GB** | ~18 GB | ~0.5 GB | ~15 GB | **~207 GB** | **UNSAFE (<8 GB margin — do NOT keep both on disk simultaneously!)** |

**Hard Disk Hygiene Rules for `tenon colab`**:
1. **Ship & serve LoRA adapters only** (`42–467 MB`), never duplicate full base weights on `/content`.
2. **Never keep BF16 + FP8 checkpoints of `Qwen4-35B-A3B` on disk at the same time**, and never keep `Qwen3.8-27B` + `Qwen4-35B-A3B` on the same VM session simultaneously (use separate sessions or `rm -rf` the finished model directory before fetching the second).
3. **Disable duplicate HF cache**: Download directly into `/content/models/<repo>` via `snapshot_download(..., local_dir=...)` and remove `/content/models/<repo>/.cache` after verification; set `HF_HUB_CACHE=/content/hf_cache` for datasets/tokenizers only, and purge temporary `.incomplete` files on failure.
4. **Preflight disk guard**: Refuse to start `Qwen4-35B-A3B` BF16 download if `df -Pk /content` reports `< 150 GiB` free (`< 95 GiB` for `Qwen3.8-27B` BF16 or `Qwen4-35B-A3B-FP8`).

---

## 6. Recommended Colab GPU Picks & Estimated Compute-Unit Cost

With **1,718.64 compute units** currently available:

| Track / Phase | `Qwen/Qwen3.8-27B` Pick | `Qwen/Qwen4-35B-A3B` Pick | Est. Wall Time (per model) | Est. Units (G4 @ 10.05/hr) |
|---|---|---|---|---:|
| Smoke Test (env + vLLM `--enable-lora` + 3-step LoRA grad check) | **`G4`** | **`G4`** | 0.5–0.75 hr | ~5–8 units |
| Arm 1 & Arm 2 Baseline Eval (Raw + Tenon Harness via vLLM) | **`G4`** (BF16) | **`G4`** (FP8 or BF16; prefer FP8 if LoRA-parity verified, else BF16) | 1.5–2.5 hr | ~15–25 units |
| Stage 1 Restrained LoRA SFT + Stage 2 Iterative RFT / DPO | **`G4`** (BF16 LoRA or 4-bit QLoRA; A100-80G fallback) | **`G4`** (**Mandatory** for BF16 LoRA w/ CPU PLE; FP8-backbone fallback if needed) | 2.0–4.0 hr | ~20–40 units |
| Arm 3 & Arm 4 Post-Eval (LoRA + Full Tenon Stack + EvalPlus + Safety Guardrail) | **`G4`** (vLLM `--enable-lora`) | **`G4`** (vLLM `--enable-lora`) | 1.5–2.5 hr | ~15–25 units |
| **Full 4-Arm End-to-End Budget (1 Round)** | **G4 primary** | **G4 primary** | **~5.5–9.5 hr / model** | **~55–98 units / model** (~110–196 units for both models — <12% of current 1,718.64 balance!) |

---

## 7. Actionable Blockers & Verification Checklist Before Burning GPU Units

1. **Initialize Git Repo in `cyber/`**: Run `git init` in the repository root (`cyber/`) before writing source files; double-check `.gitignore` excludes `runs/`, `.venv/`, `*.safetensors`, `*.bin`, `*.gguf`, `hf_token`.
2. **Pin `transformers>=5.26.0`, `peft>=0.22.0`, `trl>=1.19.0`, `tiktoken>=0.14.0`, `semgrep>=1.188.0`** in `pyproject.toml` with `requires-python = ">=3.11,<3.14"`.
3. **Colab `T4`/`L4` Tiny Isomorphic Smoke Tests MUST Cover Both Topologies (Zero Local Model Execution on Mac)**:
   - Dense hybrid (`Qwen3_5ForCausalLM` tiny config: 4 layers = 3 `linear_attention` + 1 `full_attention`, `hidden=128`, `vocab=1024`).
   - MoE + PLE + HC + QSA (`Qwen4MoeForCausalLM` tiny config: 4 layers = 3 `linear_attention` + 1 `full_attention`, `ple_layer_ids=[2]`, `num_experts=8`, `top_k=2`, `hc_count=4`, `hidden=128`, `ngram_vocab_size_base=2048`) — verifying `sdpa` forward/backward, PLE CPU placement (`_no_placement_params`), LoRA injection on `in_proj_qkv/in_proj_z/out_proj/q_proj/k_proj/v_proj/o_proj/gate_proj/up_proj/down_proj`, PEFT key-prefix parity vs vLLM `--language-model-only --enable-lora`, gradient flow (`grad_norm > 0`), and `packing=False`.
4. **First 15-Minute Colab G4 Gate (Before Any Full Eval/Train Run)**:
   - Verify `vllm` nightly wheel installs cleanly on Colab's CUDA/PyTorch without Docker, boots `Qwen4-35B-A3B-FP8` (and BF16) with `--language-model-only --enable-lora --reasoning-parser qwen4 --tool-call-parser qwen4`, and confirms whether `--kv-cache-dtype nvfp4` works on SM120 RTX PRO 6000 (or falls back to `fp8`).
   - Verify `pip uninstall -y torchao` resolves `peft 0.22.0` LoRA injection cleanly.
   - Verify `flash-linear-attention` (`--no-deps`) Triton kernels execute on SM120 Blackwell (else fallback to PyTorch reference implementation).
   - Verify real `Qwen/Qwen4-35B-A3B` BF16 LoRA 3-step training peak VRAM & host RAM on G4 (and optionally test `Qwen/Qwen4-35B-A3B-FP8` `FineGrainedFP8` backward pass as a fast low-VRAM alternative).
