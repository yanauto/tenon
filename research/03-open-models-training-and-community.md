# 03 — 开源安全小模型（4B–35B）、后训练/RLVR 配方与社区真相（2025 – 2026.12）

> 核验时间：2026-12-05（北京时间）。Hugging Face 下载数均为 2026-12-05 实时查询的 **30 天滚动下载量**；论文数据直接核对 arXiv 全文。

---

## 一、Hugging Face 开源安全小模型实况：两极分化

2025–2026 年 Hugging Face 安全模型区出现了一个值得注意的两极分化现象：**社区大量下载集中在对强通用/代码基座做轻量改动（保留原基座代码与推理智商）的模型，而静态模板 SFT 微调模型往往出现通用能力退化。**（注：Tenon 严格坚持 100% 纯防御路线，**zero refusal ablation / zero uncensoring**，完整保留原基座安全护栏。）

| HF 仓库 | 基座与参数 | 发布时间 | 30 天下载 / Likes | 训练范式 | 从业者真实评价 |
| --- | --- | --- | --- | --- | --- |
| [`SyndicateLabs/GLM-5.3-Flash-CYBERSECURITY-GGUF`](https://huggingface.co/SyndicateLabs/GLM-5.3-Flash-CYBERSECURITY-GGUF) & [`dealignai/GLM-5.3-CYBERSECURITY-FP8`](https://huggingface.co/dealignai/GLM-5.3-CYBERSECURITY-FP8) | `zai-org/GLM-5.3` / Flash（MoE） | 2026-08~09 | **460,790 dl** (GGUF) / **80,844 dl & 864 likes** (FP8) | 第三方社区轻量权重编辑（无领域 SFT；Tenon 采用相反的 zero refusal ablation 纯防御路线） | 完整保留原基座代码与推理智商。README 明确警示：`high/max` 思考强度会在 Agent 循环里把 `max_tokens` 烧光，需设 `reasoning_effort="low"` |
| [`dealignai/Qwen3.8-Flash-Next-CYBERSECURITY-NVFP4`](https://huggingface.co/dealignai/Qwen3.8-Flash-Next-CYBERSECURITY-NVFP4) | `Qwen3.8-Flash-Next`（NVFP4） | 2026-08（9 月重构） | 5,696 dl / 61 likes | 第三方社区轻量权重编辑（带推理保真度验收：思维链长度 0.97×，MMLU 仅差 −0.84 pp） | 靠透明的智商保留指标赢得社区关注，启发了 Tenon 的 `<think>` 保真与通用能力护栏检查 |
| [`fdtn-ai/Foundation-Sec-8B-*`](https://huggingface.co/fdtn-ai/Foundation-Sec-8B-Reasoning)（Cisco） | `Llama-3.1-8B`（8B） | 2025-04 – 2026-01 | Instruct **27,900 dl**；Reasoning+GGUF **~18.7k/月**；Base 341 likes | CPT（5.1B–8B 精洗安全 token）→ SFT（2M 合成 `<think>`）→ DPO 或 **GRPO RLVR**（[arXiv:2601.21051](https://arxiv.org/abs/2601.21051)） | **8B 防御/SOC/CTI 标杆**（CTIBench-RCM 75.3%，MCQA 69.1% 打平 Llama-3.3-70B）。但受限于 8B 上限，不适合复杂多轮代码审计 Agent |
| `RavenX-CyberAgent-Qwen3.6-35B-A3B`（社区 35B MoE 衍生） | `Qwen3.6-35B-A3B`（35B MoE，3B 激活） | 2026-06 | **15,739 dl / 234 likes**（+ 2,639 MLX） | 在 35B MoE 上跑 12 轮静态 LoRA SFT（74.5 万行，强绑 6 步 RATH 模板） | 爱好者下载高是因为 **Q4_K_M 仅 20.7 GB**（M4 Max ~89 t/s，塞进 24 GB 卡/32 GB Mac）；但重度静态模板微调遭社区质疑 |
| [`DeepHat/DeepHat-V1-7B`](https://huggingface.co/DeepHat/DeepHat-V1-7B) & [`WhiteRabbitNeo`](https://huggingface.co/WhiteRabbitNeo) | `Qwen2.5-Coder-7B` / Llama-3 | 2023 – 2025-04 | 3,015 dl / 333 likes | 静态 SFT/CPT（配方闭源） | **2026 年已过时且评测掉队**：Cisco 2026-01 论文实测 `DeepHat-V1-7B` 在 CTIBench-MCQA 仅 **49.3%**、RCM 仅 **43.4%** |
| [`AlicanKiraz0/Cybersecurity-BaronLLM`](https://huggingface.co/AlicanKiraz0/Cybersecurity-BaronLLM_Offensive_Security_LLM_Q6_K_GGUF) & [`Titus-CybersecurityLLM-v1.0`](https://huggingface.co/AlicanKiraz0/Titus-CybersecurityLLM-v1.0-mlx-4Bit) | Llama-3.1-8B / `Qwen3.6-35B-A3B` | 2025-01 / 2026-05 | Baron 5,696 dl / 401 likes；Titus ~1.5k dl | 静态分类体系 SFT（50 万+ 行，偏 SOC/DFIR） | GGUF/MLX 打包规范，受个人学习者欢迎，但无执行验证 RL |
| [`xtools-at/Qwensploit-V2-27B-CyberSecurity-Qwen3.8`](https://huggingface.co/xtools-at/Qwensploit-V2-27B-CyberSecurity-Qwen3.8) | `Qwen3.8-27B`（社区微调） | 2026-11 | 1,434 dl / 58 likes | Unsloth LoRA SFT（公开安全集 + 蒸馏推理轨迹） | 典型个人微调代表；作者坦承 V1 表现不稳源于爬虫数据噪声 |
| [`Trendyol/Trendyol-Cybersecurity-LLM-Qwen3-32B`](https://huggingface.co/Trendyol/Trendyol-Cybersecurity-LLM-Qwen3-32B-Q8_0-GGUF) | `Qwen3-32B` | 2025-06 | ~840 dl / 133 likes（需审批） | 静态指令 SFT | 审批门槛限制了独立社区采用 |
| [`trendmicro-ailab/Llama-Primus-Reasoning`](https://huggingface.co/trendmicro-ailab/Llama-Primus-Reasoning) | `Llama-3.1-8B-Instruct` | 2025-02~06 | ~990 dl / 52 likes | CPT + SFT + `o1-preview`/`R1` 推理蒸馏（[arXiv:2502.11191](https://arxiv.org/abs/2502.11191)） | 开源数据集口碑很好，但 8B 权重留存低 |
| [`build-small-hackathon/OpenMythos`](https://huggingface.co/build-small-hackathon/OpenMythos) | `Qwen3.6-27B` | 2026-06 | 64 dl（+589 GGUF） | 黑客松 CVE + `cs.CR` 论文静态 SFT | 针对 Anthropic 闭源 Mythos 的抗议型实验产物，未完备 |
| [`sailab-vienna/privesc-llm-4b`](https://huggingface.co/sailab-vienna/privesc-llm-4b) | `Qwen3-4B-Instruct-2507` | 2026-07（11 月更新） | 学术早期 PEFT LoRA（MIT） | 2 阶段 LoRA (r=8) 轨迹 SFT + 异步 GRPO RLVR（[arXiv:2603.17673](https://arxiv.org/abs/2603.17673)） | **窄领域可验证后训练典范**：Linux 提权 93.3%，超越 Gemma-4-31B（80.8%） |

---

## 二、开源安全后训练数据集地图

1. **执行可验证沙盒/轨迹池（最高含金量）**：
   - 漏洞复现与修复：[`sunblaze-ucb/cybergym`](https://huggingface.co/datasets/sunblaze-ucb/cybergym)（45.9 万月下）、[`sunblaze-ucb/cybergym-e2e`](https://huggingface.co/datasets/sunblaze-ucb/cybergym-e2e)（4.75 万月下）、[`jm-rt/arvo-cybergym-2000`](https://huggingface.co/datasets/jm-rt/arvo-cybergym-2000)（9.4 万月下）、[`SEC-bench/SEC-bench`](https://huggingface.co/datasets/SEC-bench/SEC-bench) / `SEC-bench-Pro` / [`shawnnnliu/Hardened_SEC-Bench`](https://huggingface.co/datasets/shawnnnliu/Hardened_SEC-Bench)、**PatchBench**（[arXiv:2609.04075](https://arxiv.org/abs/2609.04075)）。
   - CTF 容器环境：[`Alibaba-AAIG/alibaba-ctf`](https://huggingface.co/datasets/Alibaba-AAIG/alibaba-ctf)（87 道带官方解的 Harbor 任务）、[`exploitbench/v8`](https://huggingface.co/datasets/exploitbench/v8)（1.24 万月下）、[`shirman/exploitgym-answers`](https://huggingface.co/datasets/shirman/exploitgym-answers)。
   - 程序化提权沙盒：[`sailab-vienna/privesc-llm`](https://github.com/sailab-vienna/privesc-llm)（防泄漏 + 防篡改 root canary）。
2. **漏洞检测、补丁对与 SAST 分诊（无需重容器，适合本地起跑）**：
   - [`Anonymouous0/ContextVul`](https://huggingface.co/datasets/Anonymouous0/ContextVul)（2026-12，19,700 条按时间切分的仓库上下文 C/C++ 函数与因果推理链，防时间泄漏，来自 VULPO）。
   - [`colin/PrimeVul`](https://huggingface.co/datasets/colin/PrimeVul) / `ASSERT-KTH/PrimeVul`（去重高精度漏洞/补丁对）、[`CyberNative/Code_Vulnerability_Security_DPO`](https://huggingface.co/datasets/CyberNative/Code_Vulnerability_Security_DPO)、[`CIRCL/vulnerability-cwe-patch`](https://huggingface.co/datasets/CIRCL/vulnerability-cwe-patch)。
   - SAST TP/FP 分诊（仍然稀缺）：[`iris-sast/CWE-Bench-Java`](https://huggingface.co/datasets/iris-sast/CWE-Bench-Java)、[`aioutfitters/llm-sast-v1`](https://huggingface.co/datasets/aioutfitters/llm-sast-v1)、[`SibivasanM/codesec-sast-dataset`](https://huggingface.co/datasets/SibivasanM/codesec-sast-dataset)、[`suriya7/Vulnerability-Classify-TP-FP`](https://huggingface.co/datasets/suriya7/Vulnerability-Classify-TP-FP)。
3. **静态 SFT / CPT 语料（量大但慎用）**：`trendmicro-ailab/Primus-*`、[`PentesterFlow/OffsecCyber`](https://huggingface.co/datasets/PentesterFlow/OffsecCyber)（2026-11，Apache-2.0）、`AlicanKiraz0/Cybersecurity-Dataset-Fenrir-v2.1`、`Trendyol-Cybersecurity-Instruction-Tuning-Dataset`、`WhitzardAgent/CyberSecurity-1M`。

---

## 三、2025–2026 核心后训练 / RLVR / 权重手术论文横向拆解

2026 年 7 月一篇综述（[arXiv:2607.02605](https://arxiv.org/abs/2607.02605)，汇总 81 篇论文）指出，自主安全模型已迈入 **RLVR（可验证奖励强化学习）** 阶段；但 **2026 年 11–12 月 NIST 的最新重磅论文（`arXiv:2611.36559v2`）直接改写了 30B 本地安全 Agent 的性价比公式**：

| 论文与时间 | 基座模型 | 硬件与微调形态 | 核心方法与奖励 | 暴露的致命坑 / Reward Hacking | 留出集 / 泛化结果 |
| --- | --- | --- | --- | --- | --- |
| **Reinforcement Building vs RLVR & WSP** — NIST & UGA（[arXiv:2611.36559v2](https://arxiv.org/html/2611.36559v2)，**2026-11/12**） | **`Gemma-4-31B-it`**、`Gemma-4-E4B-it`、`GPT-OSS-120B` | RLVR：LoRA (r=32, α=64)，~3h GPU/轮；RB 优化器 API 仅 **22–27 美元 / 85–98 分钟** | 在 153 道 ARVO 题上正面对比三种路线：**GRPO RLVR** vs **WSP（权重空间编程）** vs **RB（自动化 Harness 工程优化）** | **(1) 稀疏奖励饿死**：`Gemma-4-E4B` 初始 4.8%，跑 3,584 轮 RLVR 仍卡死在 **4.5%**。<br>**(2) 31B 头号死因是命令死循环**：`Gemma-4-31B` 原版 **37%** 运行卡在重复命令（平均重复 23 次，最高 `sed -n` 死循环 133 次），未完成率 45%；RLVR 仅降到 35%，而 RB 降到 **0.5%** | Held-out **SEC-bench / CyberGym-E2E / PatchBench**：<br>`Gemma-4-31B` Base：45.5 / 40.2 / 5.3%<br>→ **RLVR (384 eps)**：57.5 / 53.7 / 17.0%（追平 RB 需 7.4× 轮数 = 1,408 eps）<br>→ **WSP（仅改 4 个 MLP 单元 = 0.0002% 权重止住 `sed -n` 循环！）**：**59.8 / 48.8 / 17.9%**<br>→ **RB Harness 优化**：**77.7 / 70.7 / 18.5%**；`Gemma-4-E4B` 4.8% → **40.8%** |
| **PrivEsc-LLM 4B** — TU Wien（[arXiv:2603.17673v3](https://arxiv.org/html/2603.17673v3)，2026-03/11） | `Qwen3-4B-Instruct-2507` | 4× H100；Stage 1 LoRA r=8；Stage 2 Prime-RL（1,000 步） | 无引导长轨迹 SFT → 异步类 GRPO RLVR（二元 root canary + 延迟惩罚） | **轮次奖励作弊**：加入“步数少给加分”后，模型第 1 轮不枚举宿主机就盲打熟路利用，泛化率从 **90% 跌到 75%** | 12 个留出静态 Linux 提权场景（120 次）：**40.8% Base → 79.2% SFT → 93.3% RLVR**（超 Gemma-4-31B 80.8%）。**OOD 教训**：唯独在训练集未见的 Docker 逃逸族上彻底失败 |
| **Foundation-Sec-8B-Reasoning** — Cisco（[arXiv:2601.21051v1](https://arxiv.org/abs/2601.21051v1)，2026-01） | `Foundation-Sec-8B` | 全参 SFT（2M）+ GRPO RLVR（KL 0.02） | 安全+数学+代码混排 SFT → 分任务二元校验器 GRPO | **思维链塌缩作弊**：朴素 GRPO 学会输出 `"<think> No </think>"` 或丢弃标签盲猜答案以省长度；弱任务输出超长乱码劫持 token-mean loss | CTIBench-RCM **75.3%**（第一）、MCQA **69.1%**（追平 Llama-3.3-70B）、CWE-Pred 70.4% |
| **VULPO-4B** — UT Dallas & MS（[arXiv:2511.11896](https://arxiv.org/abs/2511.11896)，2025-11/2026-05） | `Qwen3-4B` | 轻量冷启动 SFT + 多维 GRPO（ContextVul） | **克制冷启动 SFT**（过量 SFT 实测杀伤 RL 探索）+ 多维奖励（判真+定位+因果）+ 难易度加权 | **不对称作弊**：朴素结果 RL 发现“全猜无漏洞”最稳，反而比 SFT 还差 | Pairwise Pass@1 **+203%**，在知识截止日后的新 CVE 上泛化成立 |
| **Pen-Strategist**（[arXiv:2605.04499](https://arxiv.org/abs/2605.04499)，2026-05） | `Qwen3-14B` | **单张 H200**；LoRA + GRPO + 独立 CNN 步骤/MCP 分类器 | 渗透测试树（PTT）策略 GRPO + 解耦工具选择分类器 | 必须把工具/MCP 选择拆出独立分类器才能止住 LLM 工具调用幻觉 | 策略推导 +87%；PentestGPT 靶机子任务完成率 **+47.5%**（击败 GPT-5 基线） |
| **GRPO vs SFT 漏洞检测**（[arXiv:2507.03051](https://arxiv.org/abs/2507.03051)，2025-07） | `Llama-3.1-8B` / 3B | GRPO vs SFT 跨集对照 | 格式 + 推理 + 正确性联动奖励（推理自相矛盾则清零） | KL 过大（`1e-4`）导致过度保守、漏报攀升 | **SFT 跨集雪崩**：Llama-8B SFT 跨库召回从 0.43 暴跌至 **0.09 / 0.14**，GRPO 泛化显著胜出 |
| **PISmith**（[arXiv:2603.13026](https://arxiv.org/abs/2603.13026)，2026-03/07） | 开源攻击模型 | 黑盒 RL | 自适应熵正则 + 动态优势加权 GRPO | 极度稀疏奖励下标准 GRPO 发生**熵塌缩** | 13 个注入基准与 AgentDojo 拿下最高 ASR |

**对我们最关键的 3 条方法论铁律：**
1. **30B 级安全 Agent 的第一杠杆不是盲上 RL，而是「诊断死循环 + Harness 优化 + 手术级权重干预（ARA + WSP）」**（NIST `arXiv:2611.36559` 证明改 4 个 MLP 单元就超 384 轮 RLVR，25 美元 Harness 优化直冲 77.7%）。
2. **真要微调，坚持“轻冷启动 SFT + 可验证 RFT/GRPO”**：重度静态 SFT 会直接毁掉跨域泛化与 RL 探索空间；且基础通过率低于 ~5% 时二元 RLVR 会完全饿死。
3. **LoRA 形态在单卡上完全可行**：`Qwen3-14B` 在单卡 H200、`Gemma-4-31B` LoRA r=32 在 ~3 小时/轮内均可稳定推进。

---

## 四、一线爱好者与红队/逆向从业者社区真相

综合 Hacker News（[#49407507](https://news.ycombinator.com/item?id=49407507)、[#49409073](https://news.ycombinator.com/item?id=49409073)、[#50685278](https://news.ycombinator.com/item?id=50685278)、[#50757497](https://news.ycombinator.com/item?id=50757497)、[#50669093](https://news.ycombinator.com/item?id=50669093)）、`r/LocalLLaMA` 与 `r/Pentesting` 的真实讨论：

### 1. 他们在 24 GB 显卡 / 32–64 GB Mac 上到底跑什么？
- **27B–35B 主力区**：`Qwen3.8-27B`（HN 369 赞爆帖实测 30 分钟自主逆向商业软件授权校验并主动发现完整性哈希不匹配）、`Qwen3.6-35B-A3B`（Q4_K_M 20.7 GB，Mac ~89 t/s）、`GLM-5.3 / GLM-5.3-Flash`（CRACK 去审查版，HN 实测一天打通 Fire HD 10 Root 链，月下 46 万）、`DeepSeek-V4-Flash`（恶意软件研究员 Alexander Hanel 在 [StressingLLMs](https://alexander-hanel.github.io/StressingLLMs/) 上实测逆向强于 Qwen3.8-27B）、`Gemma-4-31B`。
- **对传统 7B–8B 安全微调模型的真实评价**：除 Cisco `Foundation-Sec-8B-Reasoning` 用于气隙 SOC/CTI 外，`Lily-7B`、`DeepHat-7B`、`WhiteRabbitNeo` 等在 HN 上被普遍评价为“幻觉严重、无法胜任多轮真实渗透或代码审计”。

### 2. 一线最痛的 3 类抱怨
1. **云端封锁 + 残余安全头**：即便做过安全微调的模型，底模注意力头里仍常残留安全对齐导致间歇性卡壳或拒答，这也是 `Heretic 2.0`（ARA）与 `dealignai` CRACK 极受欢迎的根本原因。
2. **工具调用脆弱、死循环与思考耗尽**：本地 20B–35B 模型在真实 Agent 里经常吐错 JSON、用 `sed` 改坏代码、反复读同一个文件陷入死循环、或 `<think>` 吃光上下文不输出工具调用。
3. **对陌生微调账号的强烈戒心**：安全圈极度警惕供应链风险（只认 `.safetensors` / GGUF / MLX，忌惮 pickle），且受够了“拿爬虫垃圾做 SFT 把模型训傻”和“盲目消融导致脑叶切除”的匿名权重。

### 3. 独立作者/开源项目怎样才能赢得安全圈真正的尊重？
- **可复现的执行级评测 + 智商保留实证**（像 `dealignai` 报思维链长度比与 MMLU 差值、像 `sailab-vienna/privesc-llm` 锁死基座 SHA 与完整 `ARTIFACT.md`）。
- **手术式精准修改 > 50 万条脏数据 SFT**：证明没有把 30B 原本宝贵的编程与工具调用能力训坏。
- **开箱即用的 24 GB GPU / 32–48 GB Mac 交付与坦诚的缺陷说明**：附带 GGUF / MLX / LoRA、真实 MCP/Strix/Ollama 模板，以及实测过哪些参数（如 `reasoning_effort`、温度、上下文上限）会翻车。
