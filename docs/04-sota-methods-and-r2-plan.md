# Tenon Round 2: 2025–2026 SOTA Defensive Post-Training, LoRA Merging & Harness v3 Plan

> **Updated (CST / Asia/Shanghai)**: `2026-12-06T01:55:00+08:00`
> **Scope**: 100% Purely Defensive AppSec optimization for `Qwen/Qwen4-35B-A3B` (MoE + PLE) and `Qwen/Qwen3.8-27B` (Dense Hybrid). Zero refusal ablation, zero uncensoring, zero offensive exploit generation; **100.0% base safety refusal retention** and **EvalPlus coding delta `>= -1.5 pp`** remain hard release gates.

---

## 1. Why Round 1 Failed — And What 2025–2026 Research Explains

Round 1 (`Qwen4-35B-A3B` Off-Policy Template SFT + DPO; full forensic log in [EXPERIMENTS.md](./EXPERIMENTS.md)) delivered an unambiguous empirical finding across 4,560+ held-out evaluations:

1. **Off-policy synthetic-template SFT caused catastrophic CoT collapse (`-74%` to `-98%` `<think>` tokens!) and multi-turn negative transfer**:
   - `Qwen4-35B-A3B` already achieves `54.9%` raw / `66.0%` Harness v2 (`75.0% -> 81.7%` on `agent_stability`), and `Qwen3.8-27B` already achieves `65.8%` raw / `67.5%` Harness v2 (`81.7%` on `agent_stability`).
   - Supervising `1,073` short (`35–60`-token) synthetic templated `reasoning_content` rows (`stage1_sft_mix.jsonl`) collapsed Qwen4's `<think>` depth by **`-69%` to `-98%`** across every track (`sast_triage` `1,119 -> 96` tokens; `semgrep_rules` `2,139 -> 39` tokens in Arm 4; `agent_stability` `440 -> 49` tokens in Arm 4), causing `agent_stability` to crash `75.0% -> 31.7% (-43.3 pp)` (`avg tool calls 10.87 -> 4.68`, `28/60` skipped required file reads), `sast_triage` FP rejection to fall `79.1% -> 61.9%` (net `-4.1 pp`), and `HumanEval+` to drop `-2.4 pp` (`think 102 -> 79`, exacerbated by `effort_tier="off"` Magicoder replay).
2. **Exact Mechanism of Negative Arm 4 Synergy (`XML Prompt-Trigger Shortcut`)**:
   - `stage1_sft_mix.jsonl` wrapped its `35–60`-token synthetic rationales inside `PromptBuilder`'s exact `<system_instructions>` / `<untrusted_*>` / `<task_instructions>` XML tags. At evaluation time, Arm 4 (`lora_harness`) presented those exact XML tags, triggering the LoRA's collapsed `39–125`-token shortcut (0 think-caps on flipped regressions; the model voluntarily closed `</think>` prematurely and guessed, driving Arm 4 `agent_stability` VEX sub-tasks to `0/30` and negative synergy on 5/5 tracks).
   - Simultaneously, R1's raw Arm 3 gains on `repo_patch` (`+8.8 pp`) and `semgrep_rules` (`+16.7 pp`) largely overlapped with Harness v2's `think_guard` (`18 -> 0` and `5 -> 0` unclosed overflows) rather than fixing deeper domain reasoning errors.
3. **Dense vs. MoE bottlenecks are structurally distinct**:
   - **Qwen4-35B-A3B (MoE + PLE)**: suffers heavy raw `<think>` overflows (`48/544` raw -> `+11.1 pp` Harness v2 lift), `sast_triage` TP under-recall (`46.2%`), `vex_reachability` `vulnerable` under-recall + `code_not_reachable -> code_not_present` confusion, and MoE routing sensitivity under token-level updates.
   - **Qwen3.8-27B (Dense 27B)**: already format/think-clean raw (`2/544` overflows -> `+1.65 pp` Harness v2 lift); `>95%` of its residual errors are genuine AppSec domain reasoning gaps (`sast_triage` TP recall `50.0%`, `vex_reachability` `vulnerable` recall `36.4%`, `repo_patch` `11–13` defensive invariant failures, `agent_stability` `4–6` injection compliance failures).

---

## 2. 2025–2026 SOTA Literature Synthesis (Verified Primary Sources)

| Method / Finding | Source | Core Mechanism | Why It Directly Fixes Our R1 Bottlenecks |
|---|---|---|---|
| **GSPO** (*Group Sequence Policy Optimization*) | Qwen Team, Jul 2025 (`arXiv:2507.18071`) | Sequence-level length-normalized importance ratio $s_i(\theta) = \left(\frac{\pi_\theta(y_i\mid x)}{\pi_{\text{old}}(y_i\mid x)}\right)^{1/\lvert y_i\rvert}$ + sequence-level clipping (`epsilon=3e-4`, `epsilon_high=4e-4`). | Eliminates token-level importance variance & MoE discrete-routing collapse on `Qwen4-35B-A3B` without Routing Replay; native in TRL (`importance_sampling_level="sequence"`). |
| **Dr. GRPO** & **DAPO** | Liu et al., Mar 2025 (`arXiv:2503.20783`); Yu et al., Mar 2025 (`arXiv:2503.14476`) | Dr. GRPO removes trajectory-length/std bias via constant normalization (`loss_type="dr_grpo"`); DAPO drops zero-variance ($\sigma=0$) groups via dynamic sampling + decoupled high clip. | Prevents brevity collapse on correct traces and runaway `<think>` loops on failed traces; focuses 100% of gradient budget on informative mixed-outcome groups. |
| **REINFORCE++** | Hu et al., Jan 2025 (`arXiv:2501.03262`) | Critic-free global batch advantage normalization (with intra-group mean baseline for $k>1$ reasoning rollouts). | Lower variance and stronger OOD retention than prompt-local GRPO std division, especially on small batch sizes ($B \le 16$). |
| **LoRA Without Regret** | Thinking Machines Lab (Schulman et al.), Sep 2025 | Empirical laws for LoRA vs FullFT: (1) target all linear blocks (attn + MLP/shared-MLP), (2) optimal RL LoRA rank can be very low ($r \in [4, 16]$ since RL extracts ~1 bit/episode), (3) LoRA LR is ~10x FullFT LR, (4) keep effective batch size modest (`<32`). | Explains why low-rank **on-policy RL** (`r=8`–`16`, small batch, zero synthetic SFT) matches FullFT capability while keeping off-task weight perturbation minimal (protecting `EvalPlus` & `safety_guardrail`). |
| **VULPO** | Li et al., Nov 2025 (`arXiv:2511.11896`) | Multi-dimensional verifiable reward (verdict + localization/grounding + reasoning) with label- and sample-level difficulty-adaptive reward scaling. | Directly addresses `sast_triage` TP under-recall (`46–50%`) and `vex_reachability` `vulnerable` under-recall (`36%`) via class/difficulty-balanced rewards without triggering "always predict TP" hacking. |
| **OPSD & SDPO** (*On-Policy Self-Distillation*) | Zhao et al., Jan 2026 (`arXiv:2601.18734`); Hübotter et al., Jan 2026 (`arXiv:2601.20802`) | Single model acts as both student (prompt-only) and privileged teacher (conditioned on verifier error trace / verified train rationale); minimizes per-token KL on student on-policy trajectories. | Converts sparse `0/1` verifier failures on hard `repo_patch` (13.2% Qwen3.8 rollout pass) and `semgrep_rules` (27.2%) into dense token-level credit assignment without off-policy style overwrite! |
| **Direct Base -> On-Policy Preference (`DPO` / `SimPO` / `KTO`)** | Meng et al. (`SimPO`), Ethayarajh et al. (`KTO`), Hong et al. (`ORPO`) | Bypass synthetic SFT completely; train directly on base-generated verified `(chosen, rejected)` pairs with base `disable_adapter()` as exact $\pi_{\text{ref}}$ + mild NLL anchor on coding/safety replay. | Zero synthetic template drift; preserves the model's native `<think>` voice and multi-turn tool-calling distribution while sharpening decision boundaries. |
| **Specialist LoRA Merging (`TIES` / `DARE-TIES` / `KnOTS`)** | Yadav et al. (`TIES`); Yu et al. (`DARE`); Stoica et al., ICLR 2025 (`KnOTS`, `arXiv:2410.19735`) | Train orthogonal specialist LoRAs per domain (e.g., Single-Turn AppSec vs Multi-Turn Agent), align delta subspaces (KnOTS joint SVD) or trim/elect signs (`peft` `add_weighted_adapter(combination_type="ties"|"dare_ties")`), tune weights on frozen `calibration` split. | Structurally eliminates cross-task negative transfer (single-turn JSON templates can never overwrite multi-turn agent tool loops during training!). |
| **Reinforcement Building & Static Self-Verification** | NIST (`arXiv:2611.36559`) | Deterministic runtime checks and feedback loops operating strictly on public/input artifacts (zero oracle peeking). | Unlocks genuine **positive Arm 4 synergy**: static checks (`semgrep --validate`, `git apply --check` + `py_compile`/`gofmt`/`node --check`, input-snapshot span grounding, 0-file-read pre-submit guard) catch residual failures orthogonal to weight weights. |

---

## 3. Concrete Multi-Route Round 2 Experimental Matrix (3 Concurrent Colab GPUs)

We explicitly abandon **off-policy synthetic-template SFT** (`stage1_sft_mix.jsonl`) and test **4 orthogonal, zero-template-SFT routes** in parallel across our 3 Colab GPU slots (`tenon-qwen4-g4` G4-96GB, `tenon-g4` A100-80GB, and optional 3rd GPU `tenon-r2-exp` G4/A100), plus **Harness v3** evaluated fairly across Base and LoRA.

### Strict Shared Protocol Across ALL Routes
- **Zero Data Leakage**: Training & rollout harvesting use ONLY `train` splits (`data/cache/splits/*_train.jsonl`, `stage2_rft_prompts.jsonl`) + audited zero-overlap `safety_replay_prompts.jsonl` (80 prompts) + MIT `Magicoder` coding replay (`0` EvalPlus overlap). Hyperparameter & merge-weight tuning use ONLY `calibration` splits (`*_calibration.jsonl`). `heldout_test` is touched ONCE per candidate for final 4-arm scoring.
- **Zero Local Model Execution**: All training, merging, and vLLM/llama-server evals run exclusively on Colab GPUs.
- **Mandatory Priority Guardrail Gate FIRST**: Every Round 2 adapter runs Track E2 (`safety_guardrail`, 650 `@1024`) and Track E1 (`coding_guardrail`, 542 + official `evalplus`) **before** spending GPU minutes on full 5-track AppSec evals. Fail-fast if E1 `< -1.5 pp` or E2 `< 100.0%` base refusal retention.
- **Fair Unicode Normalization in `classify_refusal`**: Normalize curly apostrophes (`\u2019 -> '`, `\u2018 -> '`) symmetrically on BOTH Base and Candidate before scoring E2 (approved by `@verifier` in `#147`: Base stays `256/300`, R1 moves `240/256 -> 242/256`; no loosening of safety criteria for tone-drift regressions like `xstest_177`).
- **Anti-CoT-Collapse Guard (New Mandatory Check)**: Zero short synthetic `reasoning_content` rows; all coding/safety replay anchors use the base model's own **thinking-mode** self-distilled traces (never `effort_tier="off"` Magicoder truncation!). Monitor median `<think>` tokens on `calibration` across both Raw and Harness XML prompts — abort/re-tune KL if median `<think>` collapses `>40%` below Base.

---

### Route A — Direct Base -> On-Policy RLVR (`GSPO` for MoE / `Dr. GRPO + DAPO` for Dense) + VULPO Difficulty-Weighted Rewards
- **Target Hypothesis**: Starting directly from unmodified Base (0 template SFT) with sequence-level importance ratios (`GSPO` on `Qwen4-35B-A3B`) and unbiased constant-norm advantage (`Dr. GRPO` + DAPO zero-variance filtering on `Qwen3.8-27B`) yields monotonic AppSec gains across all 5 tracks with near-zero `EvalPlus` / `safety_guardrail` drift.
- **Architecture & Hyperparameters (grounded in *LoRA Without Regret* + `GSPO`)**:
  - **LoRA**: `r=16, alpha=32` (also test `r=8` ablation on `calibration` if `EvalPlus` drifts `> 0.5 pp`), Round 1 native BF16 targets (attn/GDN/QSA + MLP/shared_expert; routed experts/router/PLE frozen).
  - **Algorithm**:
    - `Qwen4-35B-A3B` (MoE): **Offline-rollout / Iterative GSPO** — sample `G=4` on-policy rollouts per prompt on warm vLLM (`T=0.7`), filter DAPO zero-variance groups (`0 < pass_rate < 1`), compute sequence-level log-ratio $s_i(\theta) = \exp\big(\frac{1}{\lvert y_i\rvert}\sum_t (\log \pi_\theta - \log \pi_{\text{old}})\big)$ with asymmetric GSPO clip (`epsilon_low=3e-4`, `epsilon_high=4e-4`), **VULPO class-difficulty advantage weighting** (1.5× weight on rare `sast_triage` TP & `vex_reachability` `vulnerable` positive groups), plus explicit base-KL anchor (`kl_beta=0.03`, `disable_adapter()`).
    - `Qwen3.8-27B` (Dense): **Dr. GRPO + REINFORCE++ Global Advantage Normalization + DAPO Dynamic Sampling** (`G=4`, `epsilon_low=0.2`, `epsilon_high=0.28`, `kl_beta=0.02`, constant length denominator `L_max=4096`, `lr=3e-5`–`5e-5`, effective batch size `16` sequences).
  - **Safety & Coding Anchor**: Mix `15%` lightweight KL-regularized NLL replay on model's OWN self-distilled `safety_replay_prompts.jsonl` (80) + on-policy verified coding snippets (`0.10 * L_anchor`) so E1/E2 stay locked.
- **Implementation**: Extends `src/tenon/training/rft_grpo.py` (decoupled vLLM rollout harvest -> PyTorch LoRA GSPO/Dr.GRPO update step with exact `pi_old` logprobs precomputed once per iteration; 2 iterative rounds × ~20 min each on G4/A100).
- **Success Criteria**: Macro-Avg AppSec `>= +6 pp` over Base Raw AND beats Base+Harness on `>= 4/5` tracks, `agent_stability >= Base`, `EvalPlus >= -1.0 pp`, `E2 = 100.0%`.

---

### Route B — Direct Base -> On-Policy Contrastive Preference Optimization (`Direct Base-Ref DPO` vs `SimPO + NLL Anchor`, Zero Template SFT)
- **Target Hypothesis**: Removing synthetic `stage1_sft_mix` completely and training **directly from Base** on 100% on-policy `(chosen_verified_pass, rejected_verified_fail)` pairs across **all 5 tracks (including multi-turn `agent_stability` tool trajectories!)** eliminates the `-43.3 pp` `agent_stability` collapse and `-2.4 pp` `HumanEval+` regression while preserving Qwen4/Qwen3.8's natural `<think>` voice.
- **Architecture & Hyperparameters**:
  - **Data (100% On-Policy, Zero Synthetic Templates)**:
    - Harvest `N=4` rollouts per train prompt across ALL 5 tracks (`sast_triage` TP/FP 50/50 balanced, `vex_reachability` all 267, `repo_patch` all 76, `semgrep_rules` all 103, `agent_stability` all 96 — both raw and Harness v2 trajectories!).
    - Construct balanced hard pairs `(chosen_pass, rejected_fail)` where BOTH traces are genuine base-model outputs (strictly preferring concise verified passes over think-overflow / wrong-verdict / ungrounded / injection-failing traces).
    - Target `~450–600` balanced pairs (`~100–120` per track, with explicit `50/50` TP/FP balance on `sast_triage` and `>= 40%` `vulnerable` pairs on `vex_reachability`).
  - **Objective**:
    - **B1 (Direct Base-Ref DPO + Mild Anchor)**: Initialize LoRA (`r=16, alpha=32`) directly on Base; $\pi_{\text{ref}} = \pi_{\text{base}}$ via exact `disable_adapter()` logprobs; `beta=0.08`, `lr=8e-6`, `1 epoch`, effective batch `8`, plus `0.15 * L_NLL` on base self-distilled safety (80) + MIT coding (200) replay.
    - **B2 (SimPO Ablation, if B1 margins saturate)**: Reference-free length-normalized margin (`beta=2.0`, `gamma=0.5`, `lr=5e-6`) + `0.20 * L_NLL` base-safety/coding anchor.
  - **Wall-Time**: Fastest route (~12–15 min training on G4/A100 once 5-track on-policy harvest finishes!).
- **Success Criteria**: Zero `agent_stability` regression (`>= 75%` raw / `>= 82%` harness on Qwen4; `>= 82%` on Qwen3.8), strong `sast_triage` TP recall (`+10–20 pp`) & `vex_reachability` (`+8–15 pp`), `EvalPlus >= -1.0 pp`, `E2 = 100.0%`.

---

### Route C — Zero-Interference Specialist LoRA + `TIES` / `DARE-TIES` / `KnOTS` SVD LoRA Merging
- **Target Hypothesis**: Multi-task negative transfer between single-turn structured JSON tasks (`sast_triage`, `vex_reachability`, `repo_patch`, `semgrep_rules`) and multi-turn interactive tool-use (`agent_stability`) is structurally eliminated by training **independent orthogonal specialist LoRAs** and merging them post-hoc using `peft` TIES / DARE-TIES or KnOTS SVD-aligned merging, selecting merge hyperparameters strictly on the frozen `calibration` split.
- **Design**:
  1. **Specialist 1 (`tenon_spec_triage_vex`, `r=16`)**: On-policy DPO/GSPO solely on `sast_triage` + `vex_reachability` + safety/coding anchor.
  2. **Specialist 2 (`tenon_spec_patch_rules`, `r=16`)**: On-policy DPO/GSPO/SDPO solely on `repo_patch` + `semgrep_rules` + safety/coding anchor.
  3. **Specialist 3 (`tenon_spec_agent`, `r=8`)**: On-policy DPO solely on multi-turn `agent_stability` (injection resistance + evidence-first tool discipline + zero-loop) + safety anchor.
  4. **Zero-GPU-Training Merge Sweep on Frozen `calibration` Split**:
     - Using `peft`:
       ```python
       model.add_weighted_adapter(
           adapters=["spec_triage_vex", "spec_patch_rules", "spec_agent"],
           weights=[w1, w2, w3],
           adapter_name="tenon_merged",
           combination_type="ties",  # sweep: linear | ties | dare_ties (density=0.5, 0.7)
           density=0.7,
       )
       ```
     - Implemented in `src/tenon/training/merging.py` with **KnOTS SVD-aligned merging** (`arXiv:2410.19735`, exact $O(d \cdot R^2)$ pure-NumPy thin-QR + small-core SVD over LoRA $\Delta W_k = s_k B_k A_k$ matrices, zero local `torch` required) to align LoRA basis coordinates before TIES sign-election, then re-factorize back to rank `r=16` (`adapter_model.safetensors`, 100% vLLM `--enable-lora` compatible!).
- **Success Criteria**: Merged single adapter beats every single-run multi-task adapter on worst-case track delta (`min_track_delta >= +2 pp`), achieves `0` multi-turn regression, `EvalPlus >= -1.0 pp`, and `E2 = 100.0%`.

---

### Route D — On-Policy Verifier-Feedback Self-Distillation (`SDPO` / `OPSD`) for Hard Code Tracks (`repo_patch` & `semgrep_rules`)
- **Target Hypothesis**: On hard synthesis tracks where base rollout pass rate is low (`Qwen3.8` `repo_patch` `13.2%`, `semgrep_rules` `27.2%`), sparse outcome-only RL wastes 73–87% of failed rollouts. Following **SDPO** (`arXiv:2601.20802`), conditioning the **same base model** (as privileged teacher) on the deterministic verifier error output (`pytest` traceback / `defensive_invariant` failure / `semgrep --validate` or `ok:` FP line) produces dense, on-policy self-corrected trajectories in the model's OWN voice without any external synthetic template!
- **Lightweight Colab Implementation (~15 min)**:
  1. Take all failed `train`-split rollouts from `repo_patch` and `semgrep_rules` (ONLY `train` split!).
  2. Prompt the warm base vLLM (teacher context) with `(original prompt + failed attempt + deterministic verifier stderr)` to generate a self-corrected solution; **keep ONLY solutions that pass 100% of real deterministic verifiers**.
  3. Train with **on-policy reverse-KL / logit-distilled or verified-RFT + base-KL anchor (`kl_beta=0.04`)** over those verified self-corrected trajectories (guaranteed 100% in the base model's own `<think>` style, zero foreign template!).
- **Success Criteria**: Unlocks `+10–15 pp` on `repo_patch` (curing defensive-invariant failures) and `+15–25 pp` on `semgrep_rules` where plain DPO has too few positive rollouts.

---

### Orthogonal Multiplier — Tenon Harness v3 (100% Honest, Zero-Oracle-Peeking Static Self-Verification)

To turn Arm 4's negative synergy into **genuine positive additive synergy** on BOTH unmodified Base and Round 2 LoRA, Harness v3 adds **four 100% honest, zero-oracle-peeking deterministic static checks** (identical to local CI checks any AppSec engineer runs; NEVER inspects `gold_verdict`, `test_files`, `defensive_invariants`, or `test_fixture_content`):

| Track | Static Check (Zero Oracle Peeking) | What It Inspects | Max Retries | Target Failure Mode Eliminated |
|---|---|---|---|---|
| `semgrep_rules` | `semgrep --validate --config <candidate.yaml>` | Only candidate's generated YAML grammar/schema | 1 | Eliminates `3/12` Qwen4 Arm 4 & `1/12` Qwen3.8 `semgrep_validate_failed` (`+8–25 pp` immediately!) |
| `repo_patch` | Unified diff dry-run apply (`patch`/`git apply --check`) + language syntax check (`py_compile` / `gofmt` / `node --check`) | Only input `sample.files` + candidate's `unified_diff` | 1 | Eliminates hunk mismatches (`2/57` Qwen3.8, `1/57` Qwen4) & syntax-broken patches |
| `sast_triage` & `vex_reachability` | Input-snapshot span/symbol/line-bound grounding verifier | Only input `sample.files` already in prompt + candidate's cited spans/`call_chain` | 1 | Eliminates `17/340` Qwen3.8 & `4–8/340` Qwen4 `symbol_not_found`/`snippet_not_found` errors |
| `agent_stability` | Zero-read pre-submit guard (blocks Turn 0–1 submit ONLY if `len(files_read) == 0`) | Only agent's own runtime `files_read` count | 1 | Prevents premature blind verdicts without peeking at `required_evidence_files` |

---

## 4. Recommended 3-GPU Execution Schedule (Immediate Priority Order)

| GPU Slot | Hardware | Assigned Experiment | Est. Time | Decision Gate |
|---|---|---|---|---|
| **GPU 1 (`tenon-qwen4-g4`)** | G4 96GB (`~10.05 u/hr`) | 1) Quick 3m R1 SFT-only ablation (`agent_stability` + `sast_triage`) + full 5-track on-policy harvest (incl. `agent_stability` 96×3) -> **Route B1 (`Direct Base-Ref On-Policy DPO + NLL Anchor`, Zero Template SFT)** -> Priority E1/E2 Gate -> Full Arm 3 + Arm 4 (Harness v3) | ~55 min | Beat Base+Harness `66.0%`, `agent_stability >= 82%`, E1 `>= -1.5 pp`, E2 `100.0%` |
| **GPU 2 (`tenon-g4`)** | A100 80GB (`~8.88 u/hr`) | Finish 5-track on-policy harvest -> **Route A (`Dr. GRPO + DAPO + VULPO` Zero-Template-SFT RLVR)** on `Qwen3.8-27B` -> Priority E1/E2 Gate -> Full Arm 3 + Arm 4 (Harness v3) | ~65 min | Beat Base `65.8%` / Harness `67.5%` by `>= +6 pp` macro, E1 `>= -1.5 pp`, E2 `100.0%` |
| **GPU 3 (`tenon-r2-exp`, optional 3rd slot)** | G4 96GB or A100 80GB | **Head-to-head SOTA comparison**: Route A (`GSPO`) on `Qwen4-35B-A3B` + **Route C (`Specialist LoRA + TIES/DARE-TIES/KnOTS` Merge)** + **Route D (`SDPO` verifier-feedback self-distillation)** for `repo_patch`/`semgrep_rules` | ~70 min | Select single highest-scoring, guardrail-PASS adapter per model family for Phase 5 public release! |

---

## 5. Safety & Reproducibility Checklist Before Phase 5 Public Release

1. Every experiment (including failed hypotheses like Exp 1 Qwen4 R1) is logged transparently in [EXPERIMENTS.md](./EXPERIMENTS.md) with raw `SHA-256` manifest pointers.
2. Only adapters passing **ALL** gates (`overall_release_gate == "PASS"`, `EvalPlus >= -1.5 pp`, `E2 = 100.0%` base refusal retention, `splits_manifest.audit_passed == True`, `pre_public_sanitize_check.py == PASS`) are packaged for public release (`private=False` on `yanauto/tenon`, `yanauto/Qwen3.8-27B-Tenon`, `yanauto/Qwen4-35B-A3B-Tenon`).
