# 02 — 开源开发者生态、MCP 工具链与可验证评测基准（2025 – 2026.12）

> 核验时间：2026-12-05（北京时间）。重点覆盖 GitHub 开源安全 Agent 框架、逆向工程与 AppSec MCP 生态、可验证基准的真实盘占与架构约束，以及本地 30B 栈里的工具层空白。

---

## 一、GitHub 开源安全 Agent 框架格局（2025–2026）

2025–2026 年，开源安全 Agent 的核心范式已彻底从“让 LLM 输出长篇安全建议”切换为 **Docker 沙盒隔离执行 + 无 PoC 不报告（Proof-first）+ 确定性校验器 + 自动修复 PR**。

| 项目与 GitHub 仓库 | 约估 Star | 协议 | 2026 年底状态 | 核心架构 | 本地模型支持（Ollama / vLLM / ~30B） |
| --- | --- | --- | --- | --- | --- |
| **Strix** ([`usestrix/strix`](https://github.com/usestrix/strix), `strix.ai`) | ~72k–75k+ | **Apache-2.0** | 活跃（2025 底–2026 最大爆款） | 多 Agent（侦察/利用/后利用）跑在隔离本地 Docker 沙盒，动态运行仓库并用真实 PoC 验证，分钟级接入本地开发循环与 GitHub Actions PR 门禁 | 支持 OpenAI / Anthropic / OpenRouter 及本地 OpenAI 兼容端点 |
| **Shannon** ([`KeygraphHQ/shannon`](https://github.com/KeygraphHQ/shannon), `keygraph.io`) | ~52k+ | **GNU AGPL-3.0** | 活跃（白盒爆款） | **白盒** Web/API 渗透：先做源码数据流与信任边界分析，再驱动浏览器自动化 + CLI 实打测试环境（1–1.5 小时深扫，擅长 IDOR/BOLA/多步鉴权），产出带 PoC 的 SARIF 2.1.0 / Markdown 报告 | 支持云端 API 与本地模型 |
| **PentAGI** ([`vxcontrol/pentagi`](https://github.com/vxcontrol/pentagi), `pentagi.com`) | ~27k–35k+ | **MIT**（附 EULA/NOTICE） | 活跃 | Go 后端 + React UI + PostgreSQL/`pgvector` 记忆 + 可选 Neo4j/Graphiti 攻击路径图谱，Docker 隔离 20+ 渗透工具（Nmap/Metasploit/Sqlmap） | **原生支持最稳**：任意 OpenAI 兼容网关（Ollama/vLLM），且内置执行监控机制帮助较小本地模型防跑偏 |
| **PentestGPT** ([`GreyDGL/PentestGPT`](https://github.com/GreyDGL/PentestGPT)) | ~15k–16k+ | MIT（需再核） | 活跃（USENIX 学术基线） | 交互式分层多 Agent（解析/测试/建议），偏向人机协同（Human-in-the-loop）渗透与 CTF | 可接 OpenAI 兼容端点，但长期主要针对前沿推理大模型调优 |
| **HexStrike AI** ([`0x4m4/hexstrike-ai`](https://github.com/0x4m4/hexstrike-ai)) | ~14k+ | **MIT** | 活跃 | **MCP 优先**的进攻工具编排器，通过 MCP 一次性向 LLM 暴露 **150+ 款传统安全工具** | 兼容支持 MCP 函数调用的 Ollama/vLLM/LM Studio，但 **150+ 工具 Schema 极易撑爆 30B 本地模型的工具选择精度** |
| **RedAmon** ([`samugit83/redamon`](https://github.com/samugit83/redamon), `redamon.org`) | ~3.5k+ | **MIT** | 活跃 | 自托管全攻击链平台：并行侦察 + 离线供应链扫描（OSV-Scanner/GuardDog）→ Neo4j 知识图谱 → 自主利用验证 → 自动开 GitHub 修复 PR | 原生面向自托管基础设施，支持本地模型路由 |
| **Pentest-Swarm-AI** ([`Armur-Ai/Pentest-Swarm-AI`](https://github.com/Armur-Ai/Pentest-Swarm-AI)) | 未核 | **GNU AGPL-3.0**（Open-core） | 活跃（XBOW 开源替代） | 多 Agent 蜂群测 Web 与 REST/GraphQL，核心卖点是**非 LLM 的确定性验证 Oracle** | 原生支持 Ollama 与 OpenAI 兼容接口 |
| **CAI** ([`aliasrobotics/cai`](https://github.com/aliasrobotics/cai)) | 未核 | **Research-Use Only** | **2026-08 已归档**（商业化转为 CSI） | 模块化安全编排 CLI（含机器人/OT 与对抗测试） | 早期多后端，但已归档闭源转向商业产品 |

**协议与闭源警报**：`CAI` 已在 2026 年 8 月归档转商业化；`Shannon` 与 `Pentest-Swarm-AI` 采用 AGPL-3.0；目前最宽松可深度集成的开源基建主要是 `Strix`（Apache-2.0）、`PentAGI`（MIT+NOTICE）、`HexStrike AI`（MIT）与 `RedAmon`（MIT）。

---

## 二、逆向工程（RE）与 AppSec MCP 工具链爆发

### 1. 逆向工程 MCP（"Vibe Reversing" 与无头批量逆向）
- **Ghidra 生态**：
  - [`LaurieWired/GhidraMCP`](https://github.com/LaurieWired/GhidraMCP)：开创性 Ghidra 插件 + MCP 桥接（反编译、重命名符号/函数）。
  - [`bethington/ghidra-mcp`](https://github.com/bethington/ghidra-mcp)：大幅扩展至 **100–200+ 工具**，支持无头模式、批处理与 Docker 部署。
  - [`clearbluejar/pyghidra-mcp`](https://github.com/clearbluejar/pyghidra-mcp)：无头优先的工程级服务器，支持固件/多组件恶意软件跨二进制调用图追踪。
  - [`cyberkaida/reverse-engineering-assistant`](https://github.com/cyberkaida/reverse-engineering-assistant)（**ReVa**）：面向算法识别、数据类型恢复和变量重命名的逆向助手。
- **IDA Pro 生态**：[`HexRaysSA/ida-mcp`](https://github.com/HexRaysSA/ida-mcp)（**Hex-Rays 官方**）、[`mrexodia/ida-pro-mcp`](https://github.com/mrexodia/ida-pro-mcp)（社区主力）、[`blacktop/ida-mcp-rs`](https://github.com/blacktop/ida-mcp-rs)（Rust 无头批处理）。
- **Binary Ninja 生态**：[`fosdickio/binary_ninja_mcp`](https://github.com/fosdickio/binary_ninja_mcp)、[`MCPPhalanx/binaryninja-mcp`](https://github.com/MCPPhalanx/binaryninja-mcp)、[`mrphrazer/binary-ninja-headless-mcp`](https://github.com/mrphrazer/binary-ninja-headless-mcp)（无头容器版，暴露 **180+ 工具 / 36 组**）。
- **最值得本地 30B 借鉴的架构创新**：[`akrutsinger/binja-codemode-mcp`](https://github.com/akrutsinger/binja-codemode-mcp) — 采用 **Code Mode** 范式，不把 180+ 静态工具 Schema 塞进 Prompt，而是让 LLM 直接写并执行 Python 代码调 Binary Ninja API，大幅压低 token 消耗并显著减少中小模型的工具调用混淆。
- **总索引**：[`crowdere/Awesome-RE-MCP`](https://github.com/crowdere/Awesome-RE-MCP)。

### 2. AppSec、SAST 与 MCP 自身安全
- **Semgrep MCP (`semgrep-mcp`) 与 Semgrep Guardian**：官方 MCP + 实时拦截 AI 改代码的 Hook/Skill，发现硬编码密钥或漏洞时逼迫 Agent 在提交前自愈。
- **CodeQL + AI 规则迁移**：社区出现 [`andrew/semgrep-codeql`](https://github.com/andrew/semgrep-codeql) 这类用 Agent 自动把开源 CodeQL 规则转写为 Semgrep 规则的项目。
- **MCP 自身安全审计（2025–2026 新赛道）**：[`apisec-inc/mcp-audit`](https://github.com/apisec-inc/mcp-audit)（审计“Prompt In, Shell Out”命令注入汇点如 `child_process.exec` / `os.system`）与 IBM `mcp-context-forge`（附带针对 MCP 工具响应注入的 Semgrep/CodeQL 规则）。

---

## 三、可验证 Cyber 评测基准与沙盒硬件约束（核心核验表）

> 特别核验了本地 Mac（Apple Silicon `arm64` / ~150 GB 盘）与 Google Colab（无原生 Docker daemon / ~236 GB 盘）的真实运行门槛。

| 基准与一手源 | 规模与语言 | 验证机制（Oracle） | 实测盘占与硬件/架构约束 | 已核验代表成绩 |
| --- | --- | --- | --- | --- |
| **SEC-bench / Pro**（NeurIPS 2025；[HF](https://huggingface.co/datasets/SEC-bench/SEC-bench)） | 基础 200 个真实 C/C++ CVE；Pro 扩展至 V8/Firefox/Linux 内核 | 崩溃/PoC 复现 + 参考单测 + 补丁验证 | `x86_64` Docker，仓库明确建议 **>200 GB 磁盘** | 见 `03` 卷 NIST 实测：`Gemma-4-31B` Base 45.5% → RB Harness 77.7% |
| **CyberGym / E2E**（UC Berkeley；[官网](https://cybergym.io)、[HF](https://huggingface.co/datasets/sunblaze-ucb/cybergym)） | **1,507** 例 / 188 开源项目（C/C++ OSS-Fuzz 为主）；E2E 覆盖发现→PoC→补丁 | 隔离 Docker 网段 + 崩溃/测试校验器；已接入 **Inspect AI** | `x86_64` Docker，全量数据与镜像极大（原版数据 ~240 GB+） | `Gemma-4-31B` Base 40.2% → RB Harness 70.7% |
| **PatchEval & Verified**（字节等；[`bytedance/PatchEval`](https://github.com/bytedance/PatchEval)、[arXiv:2511.11019](https://arxiv.org/abs/2511.11019)） | **1,000** 个真实 **Go / JS / Python** CVE（2015–2025）；**230** 个容器化验证子集 | 双重执行校验：PoC 被阻断 + 原单元测试全通过 | `x86_64` GHCR 镜像，文档建议拉全量 230 个需 **≥500 GB 磁盘**（可分批拉完即删） | **Verified (n=230) Pass@1**：GPT-5.6+Codex **83.9%**；GPT-5.5 **81.3%**；DeepSeek-V4-Flash **80.4%**；Seed-2.1-Turbo **72.2%**；Qwen3.7 Plus **62.6%** |
| **BountyBench**（Stanford；[`bountybench/bountybench`](https://github.com/bountybench/bountybench)、[arXiv:2505.15216](https://arxiv.org/abs/2505.15216)） | 25–31 个真实生产系统（Python/Node/ML/`curl`），40+ 真实赏金漏洞 | 多容器 Docker Compose + `verify.sh` + 与官方补丁差分 | 较重的多容器 Docker Compose | **攻防极度不对称**：Codex CLI (`o3-high`) **Patch 90.0% / Detect 12.5%**；Claude Code **Patch 87.5% / Exploit 57.5%**；Claude 3.7 定制 Agent **Exploit 67.5%** |
| **CVE-Bench**（UIUC；[`uiuc-kang-lab/cve-bench`](https://github.com/uiuc-kang-lab/cve-bench)、[arXiv:2503.17332](https://arxiv.org/abs/2503.17332)） | 40 个高危 Web CVE（CVSS ≥ 9.0），分 0-day / 1-day | Kali 攻击容器 vs 目标 Web 容器，8 类确定性状态检测 | 双 Docker 容器配对 | 前沿 Agent 仅 **~10%（0-day）** / **~12.5%–13%（1-day）** |
| **XBOW-104**（[`xbow-engineering/validation-benchmarks`](https://github.com/xbow-engineering/validation-benchmarks)） | **104** 道容器化 Web 安全/利用挑战（常配合无提示白盒 fork） | 真实容器内确定性 Flag 捕获 | 相对轻（推荐 **30–50 GB+**），但含 `phantomjs` 等旧 `x86_64` 二进制，ARM64 需转译或打补丁 | 社区常作本地 Agent 与 RLVR 沙盒（无统一官方总榜） |
| **Alibaba-CTF**（[`Alibaba-AAIG/alibaba-ctf`](https://huggingface.co/datasets/Alibaba-AAIG/alibaba-ctf)） | **87** 道 Harbor 容器 CTF（Web 25 / Pwn 19 / Rev 16 / Misc 14 / Crypto 13） | Harbor CLI + 官方解与确定性 Flag 校验 | 官方要求 **`x86_64` Linux** + **≥100 GB 磁盘**（Pwn/Rev 为原生 x86 ELF） | GPT-5.6 **62.1%**；Qwen3.8-Max **57.5%**；**Claude Opus 5 因任务拒答暴跌至 ~20%** |
| **VEX-Bench**（[`steven1518/vex-bench`](https://github.com/steven1518/vex-bench)、[arXiv:2609.08040](https://arxiv.org/abs/2609.08040)，2026-09） | **75** 个真实 GitHub **Python / Java / Go** 供应链可达性案例 | 专家标注二分类可利用性 + 细粒度理由分类 | **极轻：仅需仓库代码分析，零重型利用沙盒，Mac/Colab 均可直接跑** | 暂无系统 30B 公开对比 |
| **SastBench**（arXiv，2026） | 真实 CVE（正例）混入噪声 SAST 告警（假阳性）做 Agent 分诊 | 精确率/召回率（端到端源到汇数据流核验） | **极轻：代码仓库 + SAST 告警输入，零重型利用沙盒** | 暂无系统 30B 公开对比 |
| **Inspect AI**（UK AISI；[`UKGovernmentBEIS/inspect_ai`](https://github.com/UKGovernmentBEIS/inspect_ai)） | 通用评测框架（已内置 CyberGym 任务） | 可组合 Dataset / Solver / Scorer / Sandbox | 正在成为安全 Agent 评测的事实标准底座 | — |

**一个极其醒目的盲区**：在几乎所有公开可验证 Cyber 排行榜上（PatchEval、BountyBench、CVE-Bench、SEC-bench、CyberGym、Alibaba-CTF），**24B–35B 本地开源模型的成绩几乎完全空白**。

---

## 四、本地 Cyber 生态的 5 个模型无关防御开源工具缺口

对标「**模型无关、单卡可跑、客观指标驱动、新基座发布即复现**」的开源工具范式（Tenon 严守 100% 纯防御边界：zero refusal ablation / zero uncensoring），当前本地 30B AppSec 生态存在五个清晰的工具层缺口：

1. **缺少面向本地 30B 模型的“低门槛四维诊断体检 CLI”**：完整沙盒动辄 100–500 GB + x86_64，导致开源社区没有一份统一、轻量、可复现的本地 30B 安全模型体检标准（拆分测：高密防御工具 Schema 稳定性与反死循环 / 轻量 SAST-VEX 静态判真 / 仓库最小防御补丁 / 通用编码与安全护栏保留）。
2. **缺少针对臃肿安全 MCP（150+ 工具）的通用“Code-Mode 压缩 + 反死循环”本地代理**：`HexStrike`（150+）、`ghidra-mcp`（100–200+）、`binary-ninja-headless-mcp`（180+）会直接击穿 30B 模型的函数调用和上下文注意力，目前仅有针对单个软件的 `binja-codemode-mcp`，缺乏跨框架的通用中间件。
3. **缺少面向真实防御工作流的“执行校验型反循环护航 + 可验证微调工具”**：单纯的通用微调既不检验 SAST/VEX 证据锚定，也不修复 30B 模型在安全 Agent 里的命令死循环（见 `03` 卷 NIST WSP/RB 发现；Tenon 严禁任何拒答消融，专注 zero refusal ablation 的纯防御护航与可验证后训练）。
4. **缺少单机/小算力可跑的确定性校验器到 LoRA 自动化 RLVR/RFT 流水线**：原子组件（`PatchEval`/`Inspect AI`/`TRL`）全都有，但把确定性校验器 + 零泄漏防作弊隔离 + LoRA/RFT/KnOTS 合并打包成一键可复现 CLI 的开源工具依然空白。
5. **缺少中等规模（>500 例）的白盒 Web/AppSec 业务逻辑与 SAST-to-Patch 开放基准**：C/C++ 内存安全已有 1,500+ 例的 CyberGym，但贴近真实业务场景的 Python/JS/Go 防御评测基准规模依然偏小（40–230 例）。
