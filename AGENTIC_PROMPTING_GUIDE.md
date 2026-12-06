# Agentic Prompting 实践指南（Anthropic / OpenAI / Google 官方共识）

> 整理时间：2026-12-05（北京时间）  
> 适用场景：给前沿推理 Agent 写长任务指令、Swarm Worker Brief，以及为本项目（**Tenon**）设计本地 30B 防御 AppSec Agent 的 System Prompt 与 Harness 交互提示词。

---

## 一、核心总纲：恰当的海拔高度（The Right Altitude）

Anthropic 在 *Effective Context Engineering for AI Agents* 中总结了提示词设计的两个典型失败极端，以及唯一高上限的“黄金区间”：

| 失败类型 | 常见写法 | 后果 |
| --- | --- | --- |
| **过度限制（Over-prompting）** | 用自然语言写死大量脆硬的 `if/else` 流程脚本、强行指定每个文件名/子命令/推理步骤 | 锁死强推理模型的自主架构与纠错上限；一旦遇到未预料边界立刻失灵 |
| **完全放任（Under-prompting）** | 只扔一句模糊愿景（“你自由发挥吧”），缺背景、缺验货标准、缺硬红线 | 模型回退到泛泛的预训练套话，在长任务中极易跑偏、过早收尾或用 Mock 敷衍验证 |
| **黄金海拔（Right Altitude）** | **彻底放开“怎么做（How）”，精准锚定“背景与为什么（Why）+ 终态（What）+ 客观验货标准（Verify）+ 极少不可逆红线（Guardrails）”** | 既释放模型最大推理与创造力，又保证结果客观可复现、不踩不可逆雷区 |

---

## 二、三大厂官方核心原则拆解

### 1. Anthropic（*Prompting Best Practices* / *Effective Context Engineering* / *Effective Harnesses for Long-Running Agents*）
1. **给背景、讲动机（Give Context & Motivation）**
   - 告诉模型一条规则**为什么存在**，远比只下达一条干巴巴的禁令更有效；模型理解底层动机后，会自动正确泛化到提示词未覆盖的边缘场景。
   - *例*：不要只写“禁止使用省略号”，而应写“输出会交给语音引擎朗读，省略号无法被正确读出，因此不要使用”。
2. **启发式原则优于死板脚本（Heuristics over Scripts）**
   - 给 Agent 提供清晰的概念级工程原则和判断边界，让它动态决定工具调用与多步循环，而不是试图用自然语言把每一步编排死。
3. **渐进披露（Progressive Disclosure）**
   - 严禁在开场就把几十 KB 文档或上百个工具的完整 Schema 一次性灌爆 System Prompt。
   - 先提供**轻量目录/索引或工具元数据**，让 Agent 在真正需要时再按需读取具体文件或展开具体工具（这对本地 30B 模型应对大仓库与高密 MCP 工具尤为致命）。
4. **对抗上下文腐烂（Context Rot）与长任务“交接班”机制**
   - 上下文是边际收益递减的有限资源，原始工具日志堆满窗口会显著拉低召回与逻辑精度。
   - 核心手段：**Compaction（阶段性摘要压缩）**、**Tool-Result Clearing（清理陈旧冗余的原始工具输出）**，以及**外置状态落盘**（用持久化的规划文档、进度清单、实验日志和 Git 提交作为跨轮次“唯一真相源”，而不是靠聊天记忆硬撑）。

### 2. OpenAI（*GPT-5 / Codex Agentic Prompting Guides*）
1. **自主 Agent 的四个核心锚点**
   - **Goal（明确终态）**：清晰定义交付什么、做到什么程度算完成；
   - **Context（背景与入口）**：指出已有架构、关键文档目录和约束来源，减少漫无目的的盲目探索（Intentional Exploration）；
   - **Actions / Canonical Tools（规范工具）**：优先使用原生/标准化的结构化工具签名（如标准 diff/patch、结构化 JSON 输出），避免脆弱的自由文本正则解析；
   - **Guardrails（不可逆边界）**：只划定真正不能越过的红线，防止失控循环或意外副作用。
2. **显式要求坚持与完整闭环（Persistence & Completeness）**
   - 强推理模型有时在遇到阻力时会倾向“过度简洁”或提前放弃。对复杂长任务，要显式说明：**遇阻时应分析失败归因并穷尽替代方案，直到通过客观验证，不要在半成品状态提前收工**。
3. **跨轮次保持推理连续性 & 阶段拆分**
   - 对复杂多阶段工作，要求模型先自行拆解出可验证的阶段里程碑，逐项闭环并保留每步实证记录，避免信息密度过高导致目标漂移。

### 3. Google DeepMind / Gemini（*Prompting Strategies for Reasoning & Agentic Models*）
1. **直白精准，拒绝旧时代“咒语”（Directness over Tricks）**
   - 新一代推理模型对清晰、直接的结构化指令响应最好；冗长的角色扮演套话或老派 prompt 技巧反而会稀释主任务甚至引发过度思考。
2. **信任原生思考能力（Trust Native Thinking）**
   - 对具备原生 Thinking / `<think>` 能力的模型，**先不要手动硬写死板的 CoT 步骤**，让模型内部思考机制自然驱动往往更干净。
   - **严禁反模式**：在 few-shot 示例中，绝对不要把最终结论/答案写在推理过程之前。
3. **无歧义边界与长上下文排序（Structure & Long-Context Ordering）**
   - 使用清晰的 Markdown 标题或 XML 标签（如 `<context>`、`<codebase>`、`<instructions>`）把**参考数据**与**执行指令**严格隔离——在 AppSec 场景里，这同时也是防范代码注释/外部文档触发**间接提示词注入（Indirect Prompt Injection）**的基础防线。
   - **长上下文放前面，核心任务指令放最后**：喂入大段代码库或长文档时，把具体指令放在资料末尾，并加一句明确的承接锚句（如“基于以上代码上下文，执行……”）。

---

## 三、落在本项目（Tenon）中的实操对照清单

无论你是主控 Agent 在给 Swarm Worker 写 Brief，还是在为 `Qwen3.8-27B` / `Qwen4-35B-A3B` 设计 AppSec 审计与补丁修复的 System Prompt，落笔前可快速过一遍这 6 条：

- [ ] **是否讲清了“为什么”？**（每一条核心要求背后都有理由，而不是无上下文的硬命令）
- [ ] **是否放开了“怎么做”？**（只卡终态与验收，不替强模型微操内部实现路径）
- [ ] **是否绑定了客观验货标准？**（靠编译器、单测、静态分析器、防泄漏评测集说话，不靠主观体感）
- [ ] **是否做了渐进披露与防注入隔离？**（代码/告警/仓库上下文用清晰边界包裹，不一次性灌入过多无关工具 Schema）
- [ ] **长任务是否外置了状态？**（规划、进度、实验指标落盘进文件与 Git 提交，而非堆在对话历史里）
- [ ] **本地 30B 推理预算是否匹配？**（对 `<think>` 模型避免硬写冲突的外部 CoT 模板，同时注意在多轮工具调用中防范思考 token 耗尽上下文）
