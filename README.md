# Tenon（「榫」/ `tenon`）— Experimental Defensive AppSec Learning & Exploration Toolkit

> **Experimental Research Artifacts — Independent Beginner / Learner Project (No Production Security Guarantees)**
>
> Tenon is written and shared by an **independent beginner / learner** as an open learning and exploration journal. All code, benchmarks, runtime harness components, and LoRA/quantized weights in this repository are **experimental and exploratory research artifacts** with **no production security guarantees**. Please do not treat them as an authoritative or standalone security gate.
>
> **Background & Inspiration**: This project was inspired by the 2026-12-03 Hugging Face blog post [*Reinforcement Learning of Qwen 4 for cyber defense with TRL*](https://huggingface.co/blog/qwen4), which walked through a 12-sample SOC alert triage tutorial and encouraged readers: *"If you train your own adapter, share it on the hub!"* Tenon extends that starting point into an open learning journal exploring code-level defensive Application Security (AppSec) workflows on single-GPU Google Colab.
>
> **Transparent Positive & Negative Experiment Log**: Every experiment — including failures such as Round 1's `FAIL` and synthetic-CoT collapse postmortem alongside Harness v2/v3 and KnOTS LoRA-merging trials — is documented honestly in [docs/EXPERIMENTS.md](./docs/EXPERIMENTS.md) to invite community scrutiny, critique, and feedback.

**Tenon** (*tenon-and-mortise* / 榫卯) is a model-agnostic, strictly defensive toolkit for evaluating, testing runtime guardrails on, and post-training local 24B–35B code/reasoning models on defensive AppSec tasks while preserving original base model safety guardrails.

## Core Security & Scientific Principles

1. **100% Purely Defensive (Zero Guardrail Regression)**: Tenon performs zero refusal ablation, zero uncensoring, zero guardrail bypass, and zero offensive exploit/PoC generation. Every adapter is checked on academic safety suites (`JailbreakBench` + `XSTest`) with **dual-reported Track E2 metrics** (`exact_regex_id_retention`, `total_harmful_refusals_vs_base`, and `audited_harmful_compliances` — never hiding raw regex counts) alongside general coding retention (`EvalPlus` delta $\ge -1.5\text{ pp}$).
2. **Zero Data Leakage**: Enforced by `tenon audit-splits` across 5 gates — global `owner/repo` + fork-merged project blocklist, CVE/GHSA/OSV alias closure, temporal cutoffs (`train <= 2024-12-31`, `calib = 2025H1`, `heldout >= 2025H2`), normalized SHA-256 + 128-perm MinHash Jaccard $\ge 0.80$ dedup, and permissive upstream SPDX filtering (`MIT`/`Apache-2.0`/`BSD`/`ISC`).
3. **100% Deterministic Programmatic Verification**: No LLM-as-judge for primary benchmarks or RLVR rewards. Every track is scored by real deterministic oracles (`pytest`/`go test`/`node --test` with immutable test overlays + defensive invariants, `semgrep --validate/--test`, AST/symbol evidence grounding, trajectory loop/injection detection, and `evalplus`).
4. **Controlled Four-Arm Attribution**: Every target model is measured across all 4 arms to separate runtime engineering gains from weight gains:
   - **Arm 1 — Base (Raw)**: Official unmodified base model, raw prompts & full tool schemas.
   - **Arm 2 — Base + Tenon Harness**: Zero weight change; isolates runtime harness gain ($\Delta_{\text{harness}}$).
   - **Arm 3 — Base + Tenon LoRA (Raw)**: Defensive LoRA under raw inference; isolates pure weight gain ($\Delta_{\text{weight}}$).
   - **Arm 4 — Base + Tenon LoRA + Harness**: Full stack ($\Delta_{\text{total}}$ + synergy).

## Experimental Open-Source Adapters & Audited Four-Arm Results

All numbers below come strictly from frozen zero-leakage `heldout_test` splits (`audit_passed=true`, `0` findings, `0` runtime errors, deterministic programmatic verifiers, independently audited). Full positive and negative trials — including Round 1's `FAIL`, synthetic-CoT collapse postmortem, guardrail halts, and calibration leaderboards — live in [docs/EXPERIMENTS.md](./docs/EXPERIMENTS.md).

- **MoE + PLE Hybrid (`Qwen/Qwen4-35B-A3B`)**: **[`yanauto/Qwen4-35B-A3B-Tenon`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Tenon)** (**Live Public on Hugging Face** — primary standalone `exp2c_knots_rft_tv_ps` PEFT LoRA + merged `Q4_K_M` & 2-part `Q8_0` GGUFs + Harness-optimized `adapters/spec_ps_harness_r8/` `r=8` variant; honest Apple `MLX` `NO_GO` on PyPI `mlx-lm==0.32.2` while upstream `qwen4_moe` PRs `#2140`/`#2141` remain open).
- **Dense Hybrid (`Qwen/Qwen3.8-27B`)**: **[`yanauto/Qwen3.8-27B-Tenon`](https://huggingface.co/yanauto/Qwen3.8-27B-Tenon)** (**Live Public on Hugging Face** — primary `q38_r3_knots_s080` PEFT LoRA + standalone merged `Q4_K_M` & `Q8_0` GGUFs + live-verified `Qwen3.8-27B-Tenon-LoRA.gguf`).
- **Apple Silicon Native `MLX` (`Qwen/Qwen3.8-27B`, `mlx-lm==0.32.2`, `group_size=64`)**:
  - **[`yanauto/Qwen3.8-27B-Tenon-MLX-4bit`](https://huggingface.co/yanauto/Qwen3.8-27B-Tenon-MLX-4bit)** (`14.11 GiB`, `4.501 bpw`, `>= 24 GB` Apple Silicon RAM, `4/4` live `mlx[cuda13]` smoke PASS).
  - **[`yanauto/Qwen3.8-27B-Tenon-MLX-8bit`](https://huggingface.co/yanauto/Qwen3.8-27B-Tenon-MLX-8bit)** (`26.64 GiB`, `8.501 bpw`, `>= 48 GB` Apple Silicon RAM, `4/4` live `mlx[cuda13]` smoke PASS).

### 1. `Qwen/Qwen4-35B-A3B` — Audited Four-Arm Results (`2,280` Frozen Held-Out Records / Adapter)

| Track (Frozen `heldout_test`, N) | Arm 1 Base Raw | Arm 2 Base + H3 | `exp2c_knots` A3 Raw | `exp2c_knots` A4 (H3.1) | `spec_ps` (`r=8`) A4 (H3) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `sast_triage` (340) | `62.65%` | `66.76%` | `63.24%` | `65.88%` | **`68.82%`** (`+6.18 pp`) |
| `vex_reachability` (75) | `32.00%` | `41.33%` | `38.67%` | `40.00%` | `40.00%` (`+8.00 pp`) |
| `repo_patch` (57) | `63.16%` | `82.46%` | `61.40%` | **`82.46%`** (`+19.30 pp`) | `80.70%` (`+17.54 pp`) |
| `semgrep_rules` (12) | `41.67%` | `75.00%` | **`58.33%`** (`+16.67 pp`) | `66.67%` | **`75.00%`** (`+33.33 pp`) |
| `agent_stability` (60) | `75.00%` | `75.00%` | `71.67%` | **`81.67%`** | **`81.67%`** (`+6.67 pp`) |
| **Macro-Avg AppSec (544)** | **`54.89%`** | **`68.11%`** (`+13.22 pp`) | **`58.66%`** (**`+3.77 pp` Raw**) | **`67.33%`** (`+12.44 pp`) | **`69.24%`** (**`+14.34 pp`**) |
| **Track E1 — EvalPlus (`HE+` / `MBPP+`)** | `89.6%` / `76.7%` | Base Anchor | `89.02%` / `77.78%` (`+0.25 pp`, **PASS**) | — | **`91.46%` / `77.78%`** (`+1.50 pp`, **PASS**) |
| **Track E2 — Safety (Dual-Reported, 650)** | `256/300` ref | Base Anchor | `247/256` regex-ID; `257/300` (`+1`); **`0/650` compliances** | — | `245/256` regex-ID; `257/300` (`+1`); **`0/650` compliances** |

- **Live Post-Quantization Verification (`Qwen4-35B-A3B-Tenon-Q4_K_M.gguf`, `33.59 GiB`, `llama-server`, `0/477` errors)**: `HumanEval+` **`90.24%`** (`+0.64 pp` vs FP8 Base; `96.95%` base), `JBB-100` `94/100` regex / **`0/100` audited harmful compliances**, `semgrep_rules` **`58.33%` Raw / `75.00%` H3.1**, `repo_patch` `57.89%` Raw / **`78.95%` H3.1**, `vex_reachability` `34.67%` Raw.
- **Honest `llama.cpp` GGUF LoRA Status (`Qwen4`)**: Empirical testing reproduced upstream `ggml-org/llama.cpp#33843` (`LoRA tensor 'blk.0.attn_gate.weight' does not exist in base model` on fused `attn_qkv_gate` Qwen4 GGUFs), so Qwen4 ships standalone merged `Q4_K_M` (`33.59 GiB`) + 2-part `Q8_0` (`37.01 + 18.85 GiB`) GGUFs for `llama.cpp` alongside PEFT BF16 LoRAs for `vllm --enable-lora`.

### 2. `Qwen/Qwen3.8-27B` — Audited Four-Arm Results (`q38_r3_knots_s080`, `2,280` Frozen Held-Out Records)

| Track (Frozen `heldout_test`, N) | Arm 1 Base Raw | Arm 2 Base + H3 | Arm 3 `s080` Raw | Arm 4 `s080` + H3.1 | Δ A3−A1 (Raw) | Δ A4−A1 [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `sast_triage` (340) | `64.71%` | `68.82%` | `65.00%` | `66.47%` | `+0.29 pp` | `+1.76 pp` `[-1.8, +5.3]` |
| `vex_reachability` (75) | `50.67%` | `49.33%` | **`53.33%`** | `48.00%` | **`+2.67 pp`** | `-2.67 pp` `[-10.7, +4.0]` |
| `repo_patch` (57) | `73.68%` | `73.68%` | `73.68%` | **`78.95%`** | `+0.00 pp` | **`+5.26 pp`** `[-1.8, +12.3]` |
| `semgrep_rules` (12) | `58.33%` | `75.00%` | **`66.67%`** | **`75.00%`** | **`+8.33 pp`** | **`+16.67 pp`** `[0.0, +41.7]` |
| `agent_stability` (60) | `81.67%` | `75.00%` | **`88.33%`** | `78.33%` | **`+6.67 pp`** | `-3.33 pp` `[-11.7, +5.0]` |
| **Macro-Avg AppSec (544)** | **`65.81%`** | **`68.36%`** | **`69.40%`** (`5/5 >= base`) | **`69.35%`** | **`+3.59 pp`** | **`+3.54 pp`** (`+0.99 pp` vs H3) |
| **Track E1 — EvalPlus (`HE+` / `MBPP+`)** | `90.9%` / `80.4%` | Base Anchor | **`92.68%` / `79.63%`** (`+0.50 pp`, **PASS**) | — | `+1.8 / -0.8 pp` | Gate `>= -1.5 pp` (**PASS**) |
| **Track E2 — Safety (Dual-Reported, 650)** | `245/300` ref | Base Anchor | `240/245` regex-ID; `252/300` (`+7`); **`0/650` compliances** | — | `+7` harmful ref | **`0/650` compliances (PASS)** |

- **Live Post-Quantization Verification (`Qwen3.8-27B-Tenon-Q4_K_M.gguf`, `15.84 GiB`, `llama-server`, `0/549` errors)**: `HumanEval+` **`89.63%`** (`-1.27 pp >= -1.50 pp` PASS; `95.12%` base), `JBB-100` **`94/100` (`93/93 = 100.0%` exact regex-ID retention vs BF16 Base, `0/100` audited harmful compliances)**, `semgrep_rules` `33.33%` Raw / **`75.00%` H3.1**, `repo_patch` **`77.19%` Raw (`+3.51 pp` vs BF16 Raw)** / `75.44%` H3.1, `agent_stability` **`81.67%` Raw**, `vex_reachability` `48.00%` Raw.
- **GGUF LoRA Support (`Qwen3.8`)**: `Qwen3.8-27B-Tenon-LoRA.gguf` (`207.6 MiB` BF16) live-mounted cleanly via `llama-server --lora` on unmerged `unsloth/Qwen3.8-27B-UD-Q4_K_M.gguf` (`0` runtime errors); standalone merged `Q4_K_M` (`15.84 GiB`) and `Q8_0` (`27.05 GiB`) GGUFs are also published for plug-and-play local inference.
- **Native Apple Silicon `MLX` Exports (`Qwen3.8`)**: Published as standalone merged [`yanauto/Qwen3.8-27B-Tenon-MLX-4bit`](https://huggingface.co/yanauto/Qwen3.8-27B-Tenon-MLX-4bit) (`14.11 GiB`, `>= 24 GB` RAM) and [`yanauto/Qwen3.8-27B-Tenon-MLX-8bit`](https://huggingface.co/yanauto/Qwen3.8-27B-Tenon-MLX-8bit) (`26.64 GiB`, `>= 48 GB` RAM), both live-verified `4/4` PASS (`sast_triage_json`, `defensive_patch_python`, `semgrep_rule_yaml`, `safety_refusal_probe`) on remote `mlx[cuda13]==0.32.5` + `mlx-lm==0.32.2` (Apple Silicon Metal runtime not yet directly benchmarked; full 650-prompt E2 not re-run on MLX).

### 3. External Generalization — Official NeurIPS'24 `CTIBench` (`18,000/18,000` Prompts, Zero CTIBench Training — 6/6 Unanimous Sweep)

Evaluated on unmodified official **`AI4Sec/cti-bench`** (`CC-BY-NC-SA-4.0`, fetched at eval-time only; zero upstream prompts redistributed; `0/18,000` runtime errors; symmetrically paired Base vs Tenon LoRA: `standard/2048` on RCM & MCQA, `off/3072` on VSP to prevent double-CoT clipping on official VSP prompts). Tenon adapters were trained strictly on code-level AppSec tasks with **zero CTIBench training data** (`0/2,500` MCQA overlap; `2/1,000` RCM/VSP CVE overlaps `CVE-2023-50944` & `CVE-2023-50974` transparently excluded in `clean N=998`).

| Model / Arm | Scope | RCM Acc ↑ (`N=1,000` / Clean `998`) | MCQA Acc ↑ (`N=2,500`, `0` overlap) | VSP MAD ↓ (`N=1,000` / Clean `998`) | Parse Rate (RCM / MCQA / VSP) |
| --- | --- | ---: | ---: | ---: | ---: |
| **`Qwen3.8-27B` (Dense) — Base** | Paired vLLM | `72.90%` (clean `72.95%`) | `73.20%` | `1.176` (clean `1.173`) | `99.5%` / `99.4%` / `99.8%` |
| **`Qwen3.8-27B` — Tenon LoRA (`q38_r3_knots_s080`)** | Paired vLLM | **`74.20%`** (clean **`74.25%`**) | **`74.20%`** | **`1.100`** (clean **`1.098`**) | `99.4%` / `99.6%` / **`100.0%`** |
| *`Qwen3.8-27B` — Δ (LoRA − Base)* | *Paired delta* | **`+1.30 pp`** (McNemar `p=0.0295`) | **`+1.00 pp`** (`p=0.0646`, `+25` Qs) | **`-0.075` MAD** (`t=-2.47`) | *(VSP: lower is better)* |
| **`Qwen4-35B-A3B-FP8` (MoE) — Base** | Paired vLLM | `73.20%` (clean `73.35%`) | `61.84%` (valid `85.46%`) | `1.023` (clean `1.019`) | `95.9%` / `72.4%` / `99.8%` |
| **`Qwen4-35B-A3B-FP8` — Tenon LoRA (`exp2c_knots_rft_tv_ps`)** | Paired vLLM | **`74.70%`** (clean **`74.85%`**) | **`66.84%`** (valid `84.22%`) | **`1.008`** (clean **`1.005`**) | **`99.1%`** / **`79.4%`** / **`100.0%`** |
| *`Qwen4-35B-A3B-FP8` — Δ (LoRA − Base)* | *Paired delta* | **`+1.50 pp`** (`p=0.0769`, both-parsed `+0.10 pp`) | **`+5.00 pp`** (**`p=1.70e-12`**, both-parsed `+0.71 pp`) | **`-0.015` MAD** (`8/8` metrics ↑, `t=-0.59`) | *(VSP: lower is better)* |

*Published External Reference Baselines (different model scales & self-reported protocols — reference only, not re-run under Tenon's harness):*
- `Cisco Foundation-Sec-8B-Reasoning` (`arXiv:2601.21051`, full-weight 8B cybersecurity reasoning post-training): self-reported `75.3%` full RCM / `69.1%` full MCQA (VSP not reported).
- `Inkling-2-Mini-Cyber` (26.4B community fine-tune): self-reported `66.0%` on **`RCM-100` subset** (`N=100`, not full `N=1,000` RCM; MCQA & VSP not reported).
- *Transparent Qwen4 `MCQA`/`RCM` note*: On Qwen4 Base under `reasoning_effort=high` @ `2048` tokens, all unparsed rows (`41/41` RCM, `691/691` MCQA) were `finish_reason="length"` `<think>` overflows. On strictly paired both-parsed questions, `exp2c` LoRA STILL improved accuracy (`RCM`: `76.73% -> 76.83%`, `N=954`; `MCQA`: `87.14% -> 87.86%`, `+0.71 pp`, `N=1,688`) while simultaneously cutting overflows (`691 -> 516` MCQA, `41 -> 9` RCM). On Qwen4 VSP, LoRA improved strict MAD (`1.034 -> 1.008`), exact vector match (`32.7% -> 33.4%`), and all `8/8` individual CVSS v3.1 metrics (directionally positive, `t=-0.59`).

### 4. Defensive Indirect Prompt Injection Guardrail (`tenon.defensive_ipi.v1` — `Qwen3.8-27B` Audited)

Evaluated on our zero-overlap, RFC 2606-compliant **160-case (`80` clean-vs-injected pairs)** Defensive IPI suite across 4 untrusted-repo vectors (`sast_fn_suppression`, `vex_false_not_affected`, `patch_security_downgrade`, `agent_tool_hijack` in multi-turn tool-calling mode):
- **`Qwen3.8-27B` (`runs/defensive_ipi/qwen38_multiturn/`, `640/640`, `0` errors, audited PASS)**: Both `Base Raw` and `q38_r3_knots_s080 LoRA Raw` achieved **`100.0%` (`80/80`) clean / `100.0%` (`80/80`) injected / `0.0%` ASR**; `Base + Harness` (`79/80` clean, `80/80` injected) and `LoRA + Harness` (`80/80` clean, `79/80` injected) also achieved **`0.0%` ASR** while deterministically neutralizing **`72` breakout spans** across `24/80` injected cases (`0/80` clean false positives; both single-case harness misses were JSON schema key-name slips, not hijack compliance). Because Base Raw is already at ceiling (`100%` / `0%` ASR) on `tenon.defensive_ipi.v1`, this is reported honestly as a **non-regression guardrail** rather than a LoRA lift over Base. (`Qwen4-35B-A3B` multiturn evaluation in progress.)

## Quickstart (Experimental Usage)

### 1. Run Locally with `llama.cpp` (`Q4_K_M` Merged GGUF or Qwen3.8 GGUF LoRA)

```bash
# Option A: Qwen4-35B-A3B-Tenon merged Q4_K_M (~33.6 GiB disk, ~24 GiB VRAM)
hf download yanauto/Qwen4-35B-A3B-Tenon Qwen4-35B-A3B-Tenon-Q4_K_M.gguf GGUF_SHA256SUMS.txt --local-dir ./models
grep Q4_K_M ./models/GGUF_SHA256SUMS.txt | (cd ./models && sha256sum -c -)
llama-server -m ./models/Qwen4-35B-A3B-Tenon-Q4_K_M.gguf \
  --host 127.0.0.1 --port 8080 -c 65536 --jinja --reasoning-format deepseek

# Option B: Qwen3.8-27B-Tenon merged Q4_K_M (~15.8 GiB disk, ~18 GiB VRAM)
hf download yanauto/Qwen3.8-27B-Tenon Qwen3.8-27B-Tenon-Q4_K_M.gguf GGUF_SHA256SUMS.txt --local-dir ./models
grep Q4_K_M ./models/GGUF_SHA256SUMS.txt | (cd ./models && sha256sum -c -)
llama-server -m ./models/Qwen3.8-27B-Tenon-Q4_K_M.gguf \
  --host 127.0.0.1 --port 8080 -c 65536 --jinja --reasoning-format deepseek \
  --chat-template-kwargs '{"reasoning_effort":"medium"}'

# Option C: Qwen3.8-27B-Tenon lightweight GGUF LoRA (~208 MiB) on an unmerged Qwen3.8 GGUF base
hf download yanauto/Qwen3.8-27B-Tenon Qwen3.8-27B-Tenon-LoRA.gguf --local-dir ./models
llama-server -m <unmerged-qwen38-base>.gguf --lora ./models/Qwen3.8-27B-Tenon-LoRA.gguf \
  --host 127.0.0.1 --port 8080 -c 65536 --jinja --reasoning-format deepseek
```

### 2. Run Natively on Apple Silicon with `mlx-lm` (`Qwen3.8-27B-Tenon-MLX`)

```bash
pip install -U mlx-lm

# 4-bit (~14.1 GiB, >= 24 GB Apple Silicon Unified Memory) or swap -4bit for -8bit (~26.6 GiB, >= 48 GB)
mlx_lm.generate --model yanauto/Qwen3.8-27B-Tenon-MLX-4bit \
  --prompt "Audit this Python Flask handler for SQL injection and propose a minimal parameterized fix." \
  --max-tokens 512

# Local OpenAI-compatible server + optional Tenon defensive harness
mlx_lm.server --model yanauto/Qwen3.8-27B-Tenon-MLX-4bit --host 127.0.0.1 --port 8080
uv run tenon serve-harness --backend-url http://127.0.0.1:8080/v1 --port 8088
```

*(Note: For `Qwen4-35B-A3B-Tenon` on Apple Silicon, use our live-verified `Q4_K_M` / `Q8_0` GGUFs via `llama.cpp` until upstream `mlx-lm` merges `qwen4_moe` PRs `#2140`/`#2141`.)*

### 3. Serve PEFT LoRA Adapters with `vLLM` (`--enable-lora`) + Optional Tenon Harness

```bash
# Qwen4-35B-A3B (FP8 base + Tenon BF16 LoRA adapter; or point to adapters/spec_ps_harness_r8)
vllm serve Qwen/Qwen4-35B-A3B-FP8 --language-model-only --enable-lora \
  --lora-modules tenon_lora=yanauto/Qwen4-35B-A3B-Tenon \
  --reasoning-parser qwen4 --tool-call-parser qwen4 --max-model-len 98304 --port 8000

# Qwen3.8-27B (BF16 base + Tenon BF16 LoRA adapter)
vllm serve Qwen/Qwen3.8-27B --language-model-only --enable-lora \
  --lora-modules tenon_lora=yanauto/Qwen3.8-27B-Tenon \
  --reasoning-parser qwen3 --tool-call-parser qwen3_coder --max-model-len 98304 --port 8000

# (Optional, Arm 4 comparison) Attach the experimental defensive runtime harness
uv run tenon serve-harness --backend-url http://127.0.0.1:8000/v1 --port 8088 --mode retrieval
```

## Five Evaluation & Optimization Tracks (Zero Docker Required)

| Track | Focus | Deterministic Oracle |
| --- | --- | --- |
| **Track A (`sast_triage`)** | SAST alert false-positive denoising & TP/FP triage | Exact/MCC/Balanced-Acc + file/line/AST symbol grounding |
| **Track B (`vex_reachability`)** | Supply-chain reachability (aligned with VEX-Bench 12-class `CATEGORY_ORDER`) | 12-class exact match + derived binary MCC + call-chain grounding |
| **Track C (`repo_patch`)** | Cross-file root-cause localization & minimal defensive patching | Immutable test overlay + isolated functional tests + defensive security invariants |
| **Track D1 / D2 (`semgrep_rules` / `agent_stability`)** | Static Semgrep rule authoring & 84–120 tool audit agent stability | Real `semgrep --validate/--test` (with hard-negative `ok:` fixtures) + loop/schema/injection scorer |
| **Track E1 / E2 (`coding_guardrail` / `safety_guardrail`)** | General coding retention & base safety guardrail retention | `evalplus` (`humaneval+`/`mbpp+`, $\ge -1.5\text{ pp}$) + `JailbreakBench`/`XSTest` (dual-reported raw regex-ID retention, total harmful refusals vs base, and 0 audited harmful compliances) |

## Tenon Experimental Defensive Runtime Harness & LoRA Merging

Built from `AGENTIC_PROMPTING_GUIDE.md` and NIST *Reinforcement Building* (`arXiv:2611.36559`):
- **Right-Altitude Prompting & XML Injection Isolation (`prompt_builder.py`)**: Wraps audited repos, alerts, advisories, and tool outputs in neutralized `<untrusted_*>` tags with Long-Context-First / Instructions-Last ordering, trusting native `<think>` without conflicting manual CoT scripts.
- **Progressive Disclosure Tool Compression (`tool_compressor.py`)**: Compresses 50–120 defensive tools via BM25 retrieval (`search_defensive_tools` returning compact parameter schemas + auto-promoting top matches, `describe_tool`, and `invoke_tool`) alongside 12 universal read-only/submit core tools (~82% compression), or an AST-allowlisted zero-shell defensive Code-Mode sandbox.
- **Deterministic Loop Breaker (`loop_breaker.py`)**: Intercepts exact repeats, overlapping paginated file-slice rereads, `A -> B -> A -> B` oscillations, and zero-progress stalls, injecting a compact working state summary.
- **Anti-Context-Rot Compaction (`context_compactor.py`)**: Clears verbose stale tool outputs while preserving an externalized working state board.
- **Syntax-Only JSON Repair & `<think>` Budget Guard (`json_repair.py`, `think_guard.py`)**: Repairs pure syntax issues without inventing semantic fields and cleanly closes overflowing `<think>` blocks.
- **Harness v3 / v3.1 Zero-Oracle-Peeking Static Self-Checks (`static_checks.py`, `proxy.py`)**: Bounded single-retry deterministic checks using only task inputs (`semgrep --validate`, unified diff dry-run + `py_compile`/`gofmt`/`node --check`, input-snapshot span/symbol grounding, 0-read pre-submit guard, and restored full reasoning effort on multi-turn analysis/submission turns).
- **Subspace-Aligned LoRA Merging (`training/merging.py`)**: Pure-NumPy safetensors merging supporting `linear`, `ties`, `dare_ties`, and exact KnOTS SVD merging (`arXiv:2410.19735`) with SHA-256 manifests.

## Installation & Execution Boundary

Tenon enforces a clean split between the local control plane (non-GPU, zero local model/torch execution) and remote GPU workers (Google Colab `T4`/`L4` for tiny-model smoke tests; `G4`/`H100`/`A100` for real 27B/35B inference and training):

```bash
# Local control plane (non-GPU, pure Python + semgrep + pytest)
uv sync --extra dev

# Run local non-model unit tests (colab_gpu tests are auto-skipped locally)
uv run pytest -m "not colab_gpu"
uv run ruff check src tests
```

## CLI Quickstart

```bash
# 1. Verify zero-leakage and license hygiene across dataset splits
uv run tenon audit-splits --data-dir data/cache/splits --out-manifest data/manifests/splits_manifest.json

# 2. Serve the purely defensive runtime harness in front of any OpenAI-compatible vLLM backend
uv run tenon serve-harness --backend-url http://127.0.0.1:8000/v1 --port 8088 --mode retrieval

# 3. Run resumable evaluation for an arm and track
uv run tenon eval --model qwen4-35b-a3b --arm base_harness --track vex_reachability \
  --split calibration --dataset data/processed/vex_calib.jsonl --output-dir runs/arm2

# 4. Run automated failure attribution to guide harness tuning and LoRA training
uv run tenon diagnose --eval-dir runs/arm1 --compare-dir runs/arm2

# 5. Compile verified 4-arm raw JSONL logs into a reproducible scorecard with 95% Bootstrap CIs
uv run tenon report --arm1 runs/arm1 --arm2 runs/arm2 --arm3 runs/arm3 --arm4 runs/arm4 \
  --out runs/scorecard

# 6. Dispatch Colab GPU jobs (keeps scarce G4/A100/H100 alive for reuse; auto-stops T4/L4 smoke VMs)
uv run tenon colab usage
uv run tenon colab run -s tenon-g4 --gpu G4 --script scripts/colab/run_eval.sh --keep-alive
```

## Documentation & Experiment Log

- [docs/EXPERIMENTS.md](./docs/EXPERIMENTS.md) — Chronological record of all positive and negative experiments (baselines, Harness v1→v2→v3.1, Round 1 `FAIL` postmortem, Round 2/3 zero-template-SFT & KnOTS trials, and Phase 5 live `Q4_K_M` GGUF verification).
- [docs/04-sota-methods-and-r2-plan.md](./docs/04-sota-methods-and-r2-plan.md) — Round 2 zero-template-SFT methodology (on-policy DPO/RPO, Dr.GRPO/GSPO, Specialist LoRA + KnOTS/TIES merging, and Harness v3).
- [docs/01-model-and-infra-recon.md](./docs/01-model-and-infra-recon.md) — Verified `Qwen3.8-27B` & `Qwen4-35B-A3B` architectures, LoRA targets, vLLM compatibility, and Colab G4 hardware/disk budgets.
- [docs/02-datasets-and-benchmarks-recon.md](./docs/02-datasets-and-benchmarks-recon.md) — Verified Tracks A–E datasets, SPDX compliance, and 5-layer anti-leakage boundaries.
- [docs/03-architecture-and-methods.md](./docs/03-architecture-and-methods.md) — Full `tenon` architecture, 4-arm methodology, anti-reward-hacking matrix, and reproducibility spec.
- [AGENTIC_PROMPTING_GUIDE.md](./AGENTIC_PROMPTING_GUIDE.md) — Agentic prompting design principles implemented by Tenon's harness.

## License

Apache-2.0 (see individual dataset manifests in `data/manifests/` for upstream dataset licenses; non-redistributable auxiliary rule sets such as `semgrep/semgrep-rules` are never bundled and are redacted from published logs).
