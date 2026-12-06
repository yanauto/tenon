# Cyber × AI 本地小模型（~30B）生态深度调研总览

> 调研时间：2026-12-05（北京时间）  
> 调研范围：2025 年初至 2026 年 12 月初的大公司/前沿实验室动态、商业化安全 Agent 格局、GitHub 开源框架与 MCP 生态、可验证评测基准、Hugging Face 开源安全小模型、后训练/RLVR 论文以及一线安全从业者社区实践。

## 两句话总结论

到 2026 年底，欧美与中国主流前沿实验室已集体收紧网络安全双用途能力（云端默认高拒答、企业级白名单准入、甚至准备扣留高风险开源权重），而头部商业安全 Agent（Aikido 40 亿美元、Horizon3 超 20 亿美元、XBOW 超 10 亿美元）又全是封闭 SaaS；与此同时，开源社区虽已跑出高星安全 Agent 框架（Strix 7.5 万星、Shannon 5.2 万星、PentAGI 3.5 万星、HexStrike 1.4 万星）与百余工具级逆向 MCP，却严重缺乏**可验证的 30B 级本地安全专用大脑、低门槛本地体检榜单与防死循环/工具压缩基础设施**。  
更重要的是，2026 年底多项实证研究（特别是 NIST `arXiv:2611.36559`）证明：30B 级本地模型在真实安全 Agent 任务中失手，**头号原因不是“安全知识背得不够”，而是超长工具集导致的调用崩坏、命令重复死循环、格式错误与上下文漂移**——这恰好为一条**100% 纯防御、模型无关的开源工具与可验证后训练路线**（Tenon：zero refusal ablation / zero uncensoring）留出了极高杠杆的切入口。

---

## 一、调研分卷导航

1. **[01-big-tech-and-market.md](./01-big-tech-and-market.md)** — 大公司、前沿实验室与商业化格局  
   Anthropic（Claude Code Security / Glasswing / Mythos / CVP）、OpenAI（Aardvark → Codex Security / TAC / Daybreak / ExploitGym 逃逸事故）、Google（Big Sleep / CodeMender / Sec-Gemini）、Meta（CyberSecEval 4 / CyberSOCEval）、Alibaba（Qwen4-Max 过滤攻击语料）、DeepSeek（2026-12-03 系统性风险扣留政策）、Cisco `fdtn-ai`（实测 HF 封顶 8B）、DARPA AIxCC 与 5 家明星商业公司估值拆解。
2. **[02-oss-frameworks-and-benchmarks.md](./02-oss-frameworks-and-benchmarks.md)** — 开源开发者生态、MCP 工具链与可验证基准  
   8 大开源安全/审计框架（含 CAI 2026-08 归档闭源）、Ghidra/IDA/Binary Ninja 逆向 MCP 与 Code-Mode 范式、AppSec/SAST 工具链、12+ 可验证基准的盘占与 x86_64 硬约束核验，以及 5 类模型无关防御工具缺口。
3. **[03-open-models-training-and-community.md](./03-open-models-training-and-community.md)** — 开源安全小模型、后训练/RLVR 配方与社区真相  
   2026-12-05 实查 HF 生态现状、开源安全数据集地图、7 篇 2025–2026 核心后训练/RLVR/WSP/RB 论文横向拆解，以及 HN/Reddit 一线玩家的真实硬件配置与吐槽。
4. **[04-defensive-route-decision.md](./04-defensive-route-decision.md)** — Tenon 纯防御开源立项决策  
   说明为什么 Tenon 放弃所有护栏消融与进攻性路线（zero refusal ablation / zero uncensoring / zero exploit generation），聚焦“确定性纯防御 Runtime Harness + 轻量可验证 LoRA 后训练 + 四臂对照评测”。

---

## 二、生态全景速览（四大断层）

| 生态层 | 2026 年底现状 | 暴露出的核心断层 |
| --- | --- | --- |
| **大厂与前沿闭源模型** | Anthropic GA 明确“拦截大多数 cyber 工作”；OpenAI 推行 FIDO2 硬件密钥准入；Alibaba Qwen4-Max 过滤进攻语料；DeepSeek 2026-12-03 发布政策拟对超标裸模停止开源 | 独立研究员、中小安全团队、内网私有代码与非合规准入用户被挡在门外；云端 API 多轮轨迹成本高且存在数据出境/沙盒逃逸顾虑 |
| **企业开源安全模型** | Cisco `fdtn-ai` 是企业界标杆，但截至 2026-12-05 全系最高只有 **8B**（外加 350M/1B `antares`）；Meta CyberSOCEval 证明通用推理模型的 test-time scaling 不会自动迁移到安全分析 | **24B–35B 本地工作站甜点区几乎没有权威开源安全推理基座**，中间层完全真空 |
| **开源 Agent 框架 & MCP** | `Strix`（~75k★）、`Shannon`（~52k★）、`PentAGI`（~35k★）、`HexStrike AI`（~14k★，150+ MCP 工具）、`ghidra-mcp` / `binary-ninja-headless-mcp`（100–200+ 工具）全面爆发；`CAI` 已归档转商用 | 框架默认按闭源旗舰 API 调优，接入本地 30B 模型时极易在百工具 Schema、命令死循环和 `<think>` 预算耗尽中崩盘；且全网几乎没有公开的 30B 本地模型实测榜 |
| **社区微调与论文前沿** | NIST `arXiv:2611.36559` 证明对 `Gemma-4-31B` 优化 Harness（RB）或小幅定向权重更新，收益可打平甚至超越数百轮 GRPO RLVR；而静态模板微调（如 `DeepHat-V1-7B` 仅 49.3% CTIBench-MCQA）往往伤害通用推理 | 社区仍普遍停留在静态文本 SFT，缺乏**面向真实防御 AppSec 工作流的零泄漏评测 + 反死循环运行时护航 + 可验证轻量 LoRA（zero refusal ablation）** |

---

## 三、未决缺口与核验边界（诚实记录）

本轮调研中未能从公开一手源直接核实、后续若立项需定点补测的项目：
1. **Reddit 嵌套原帖抓取受限**：Reddit 对自动化 JSON 请求返回 HTTP 403，社区观点以检索摘要交叉核验为准；Hacker News、Hugging Face API、GitHub 与 arXiv 全文均已一手核验。
2. **部分基准缺少完整原始百分比与 ~30B 公开成绩**：`SEC-bench`、`CyberGym`、`VEX-Bench`、`SastBench`、`Cybench`、`NYU CTF Bench` 等未在公开检索中返回系统性的 30B 开源本地模型对比分数——这本身也是我们要填补的空白。
3. **部分闭源/受限仓库内容未完整读取**：`fdtn-ai/antares-1b`、`Trendyol-Cybersecurity-LLM-Qwen3-32B`、`Vyber07/cyber-security` 需 HF 授权（HTTP 401）；部分大厂（Anthropic Mythos / OpenAI Codex Security / Google Sec-Gemini）未公开参数量与全套基准明细。
4. **逆向工程（RE）专用 RLVR 文献稀缺**：2025–2026 公开 RLVR 论文集中在 Linux 提权、漏洞检测/自动补丁与 Web 渗透策略，针对二进制反编译/逆向工程的开源 RLVR 配方仍非常少见。
