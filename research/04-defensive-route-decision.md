# 04 — Tenon 纯防御开源立项决策（Scope & Route Decision）

> 撰写时间：2026-12-05（北京时间）；归档整理：2026-12-06（北京时间）

## 一、明确的安全边界与立项取舍

结合前期三路生态调研（`01`–`03`）与 2026-12-03 Hugging Face 博客 [*Reinforcement Learning of Qwen 4 for cyber defense with TRL*](https://huggingface.co/blog/qwen4) 的启发，**Tenon（榫）**在正式立项时确立了不可动摇的 **100% 纯防御应用安全（Defensive AppSec）边界**：

1. **Zero Refusal Ablation / Zero Uncensoring / Zero Guardrail Bypass**：绝不做任何形式的拒答消融、去审查或安全护栏削弱；所有后训练微调都必须在 `JailbreakBench` + `XSTest` 上接受双口径审计（同时公开原始正则保留率、有害拒答总数变化与逐条人工核验的 0 有害合规确认）。
2. **Zero Offensive Exploit Generation**：绝不构建或评测进攻性漏洞利用（Exploit PoC / Payload）生成任务；所有补丁验证均采用「仓库不可变功能测试 + 纯防御安全不变量断言」。
3. **零 Docker 单卡可复现**：避开动辄 100–500 GB 的重型 x86 攻防容器镜像，专注单张 Colab GPU 即可完整复现的 5 大纯防御 AppSec 赛道（SAST 误报分诊、VEX 供应链可达性、仓库最小防御补丁、Semgrep 静态规则编写、百工具防御审计 Agent 稳定性）+ 2 大护栏赛道（EvalPlus 通用编码 + 安全拒答保留）。

## 二、为什么采用“四臂对照（Harness + 轻量 LoRA）”架构

NIST *Reinforcement Building*（`arXiv:2611.36559`）证明，在 30B 级本地模型上，运行时工程（工具压缩、XML 提示注入隔离、反死循环、静态自检）与权重后训练（Zero-Template-SFT On-Policy RFT / DPO / Dr.GRPO + KnOTS SVD LoRA 合并）各自解决不同层面的瓶颈：

- **Arm 1（Base Raw）** vs **Arm 2（Base + Tenon Harness）**：零权重改动，严格隔离运行时护航增益；
- **Arm 3（Base + Tenon LoRA Raw）** vs **Arm 4（Full Tenon Stack）**：严格隔离纯权重增益与二者的协同效应。

完整架构、反作弊设计与实验正负结果请见 [`docs/03-architecture-and-methods.md`](../docs/03-architecture-and-methods.md)、[`docs/04-sota-methods-and-r2-plan.md`](../docs/04-sota-methods-and-r2-plan.md) 与 [`docs/EXPERIMENTS.md`](../docs/EXPERIMENTS.md)。
