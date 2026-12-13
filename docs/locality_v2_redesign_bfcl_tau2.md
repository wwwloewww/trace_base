# 面向现代思考与长上下文工具 Agent 的“行为局部性”2.0 重构设计文档（BFCL-V4 & τ²-Bench）

> **状态**：设计定稿（待实现与零采集验证）<br>
> **适用基座与基准**：`Qwen3-14B Thinking` · `BFCL-V4 Multi-Turn (Main-4)` & `τ²-Bench (Retail + Airline)`<br>
> **硬边界声明**：本设计文档仅用于规范后续代码级实现与**基于已冻结训练池 + dev 集**的零采集验证；严禁读取或触碰任何封存独立测试清单（`BFCL test-200`、`τ²-Bench` 60 题测试集、`manifests/retail_independent_test_v1.json`）。

---

## 1. 问题复盘：从 1.0（ALFWorld / WebShop）到 BFCL-V4 / τ²-Bench 的结构性断层

### 1.1 跨基准实测对比

在经典短上下文、非思考动作环境（`ALFWorld`、`WebShop`）中，**1.0 方案**（在线 `Forward-KL` + 轨内正常延续步休眠锚定 + 固定 32 槽原地可逆残差 KV）取得了显著且稳定的收益；但迁移到 **现代长上下文 + 显式思考（`<think>...</think>`）+ 精细工具调用** 基准（`BFCL-V4`、`τ²-Bench`）后，在线 KV 与在线 LoRA 均未能稳定超越裸模型或离线监督微调：

| 基准与模型 | 代表配置 | 核心成功率结果 | 行为与局部性特征 |
| :--- | :--- | :--- | :--- |
| **ALFWorld**（`Qwen3-8B` no-think，1K 上下文）<br>[alfworld_closure_multiseed_playbook_results.md](../reports/alfworld_closure_multiseed_playbook_results.md) | `Bare` vs `Unanchored LoRA` vs `M¹` vs `M²`（H20 同型） | `12/92 → 0/92 → 39/92 → 50/92`（`valid_seen`）；三子代 `M²` unseen `50.00% ± 5.43%` | 休眠锚定彻底消除 `0/92` 导航坍缩，两轮原地迭代叠加显著拉开差距，并可逐比特回滚至 `M¹`。 |
| **WebShop test-500**（`Qwen3-8B` no-think）<br>[webshop_test500_blind_results.md](../reports/webshop_test500_blind_results.md) | `Bare` vs `Unanchored LoRA/KV` vs `Dormant LoRA/KV` vs `GapDormant` | `33/500 → 0/500 & 1/500 → 67/500 & 41/500 → 73/500 & 60/500` | `Unanchored LoRA` 500 局 0 次下单；休眠锚定救回下单能力并取得显著盲测收益（`Holm10 p = 1.36e-19`）。 |
| **BFCL-V4 dev-120**（`Qwen3-14B Thinking`，最长 77K）<br>[bfcl_v4_multiturn_results.md](../reports/bfcl_v4_multiturn_results.md)<br>[bfcl_v4_decision_focused_diagnostic.md](../reports/bfcl_v4_decision_focused_diagnostic.md) | `Bare` / `Playbook` / `1.0 M¹` / `DF-M¹` / `DF-Dormant LoRA` | `27/120` / `18/120` / `23/120` / `29/120`（`12W/10L, p=0.832`） / `30/120`（`11W/8L`） | ① `Playbook` 反跌至 `18/120`；② `Unanchored KV` 未闭合思考率翻倍（`4.24% → 8.23%`）；③ 改用决策段聚焦 KL 后 `DF-M¹` 回升 +6 题至 `29/120`，但仍出现 `12W/10L` 震荡互抵，未形成净稳胜。 |
| **τ²-Bench dev-30**（`Qwen3-14B Thinking`，中位 ~7.1K）<br>[tau2_local_sim_dev_results.md](../reports/tau2_local_sim_dev_results.md) | `Bare` / `M¹` / `M²` / `Dormant LoRA` / `Offline SFT LoRA` | `5/30` / `3/30`（`1W/3L`） / `5/30`（`3W/3L`） / `6/30` / **`7/30`** | ① `Dormant KV M¹` 反被压制到 `3/30`；② **`Offline SFT LoRA` 拿到全场最高 `7/30`**，且思考未闭合率从 `Bare` 的 `8.65%` 降至 **`4.76%`**（BFCL 中亦降至全场最低 `2.99%`）；③ `Offline SFT KV` 在 Airline 上工具语法合法率从 `100%` 降至 `94.12%`。 |

### 1.2 代码级三大根因定位

结合现有源码与 dev 诊断数据，1.0 方案在现代思考工具基准上失效并非偶然波动，而是由以下 **3 个结构性缺陷** 共同导致：

#### 根因 1：CoT 条件陷阱（Reasoning-Induced Teacher Lock-In）
* **源码位置**：[scripts/modern_train_benchmark.py](../scripts/modern_train_benchmark.py#L205-L215) 与 [src/dormant_kv/online_distill.py](../src/dormant_kv/online_distill.py#L26-L37)。
* **实证机制**：
  1. 训练步内，学生模型先以高发散采样（`temperature=1.0, top_p=1.0, top_k=0`，远高于推理部署时的 `0.6 / 0.95 / 20`）在线生成长达 400–600 token 的 `<think_wrong> ... </think> <wrong_tool>`；
  2. 随后 `completion_forward_kl` 执行 `inputs = torch.cat((teacher_prompt, completion[:-1]))`，把**学生已经推导出错误结论的 450 token `<think_wrong>`** 原封不动接在教师特权提示之后，让教师预测 `</think>` 后的决策 token；
  3. **后果**：自回归条件概率下，前缀 `<think_wrong>` 已经锁定了动作上下文，教师看到学生写出的“直接改订单”推导链后，其正确动作概率被严重压制，特权信息信号在决策处失效。
  4. **直接反证**：`Offline SFT`（[scripts/modern_train_benchmark.py](../scripts/modern_train_benchmark.py#L199-L203)）不使用学生乱采的错误思考，而是直接监督**经环境验证严格翻盘且 `</think>` 完整闭合的成功序列 `completion_ids`**——结果在 `τ²-Bench` 取得最高 `7/30` 且未闭合率减半（`8.65% → 4.76%`），在 `BFCL` 上把未闭合率压至最低 `2.99%`、截断率压至最低 `3.29%`。

#### 根因 2：7–20 倍的 `wake / dorm` 梯度量纲失衡
* **源码位置**：[src/dormant_kv/benchmark_decision_focused.py](../src/dormant_kv/benchmark_decision_focused.py#L16-L25) 与 [src/dormant_kv/online_distill.py](../src/dormant_kv/online_distill.py#L38-L45)。
* **实证机制**：
  * `decision_weights` 将 `</think>` 及之前权重设为 `0.05`、之后动作段设为 `1.0`，而 `completion_forward_kl` 按 `per_token.mean()`（即除以整段原始生成 token 总数）归约；
  * 当一条唤醒生成包含 450 token 思考 + 50 token 工具调用时，`wake` 样本的平均有效权重仅为 $(450\times 0.05 + 50\times 1.0)/500 = 0.145$；若采样思考未闭合，有效权重直接跌至 **`0.05`**；
  * 反观同批次 `dorm` 样本全序列每个 token 权重均为 **`1.0`**！这意味着 **`dorm` 对梯度的平均拉力比 `wake` 强 7–20 倍**。在 `τ²-Bench` 仅 24 对样本、18 步更新（`lr=5e-4`）的预算下，`Dormant KV M¹` 被死死拉回裸模型，导致仅得 `3/30`。

#### 根因 3：7K–77K 长上下文下的静态全层 KV 稀释与零负边界学习
* **源码位置**：[src/dormant_kv/residual_kv.py](../src/dormant_kv/residual_kv.py#L103-L151) 与 [src/dormant_kv/tau2_main.py](../src/dormant_kv/tau2_main.py#L15-L55)。
* **实证机制**：
  1. **静态全层常驻偏置**：32 个可训练 KV 槽固定在 `position 0..31` 且跨全部 40 层无条件激活。一方面，在 7K–77K 上下文中（[bfcl_v4_multiturn_results.md](../reports/bfcl_v4_multiturn_results.md#L221) 记录最长输入 77,738 tokens），前置静态槽占总键数不足 `0.04%–0.45%`；另一方面，低层（`0..19` 层）参与写入会扰动工具 JSON 语法与收束格式（如 `Offline SFT KV` 在 Airline 上语法合法率由 `100.00%` 降至 `94.12%`），且无条件常驻在非触发题目上造成正负互抵（BFCL `DF-M¹` 出现 `12 胜 10 负`，τ² `M²` 出现 `3 胜 3 负`）。
  2. **丢弃了天然的同前缀失败负例 $y^-$**：在反事实回滚采集中，每一个严格翻盘状态 $s_t$ 都天然伴随同一前缀下导致整局失败的原错误动作 $y^-$；现有池提取逻辑仅保留 $y^+$，在小样本（24 对 / 91 对）下浪费了最锐利的局部决策边界信号。

---

## 2. 2025–2026 前沿相关工作精读对标与防撞车边界

本节基于对 **5 篇核心论文 LaTeX 原文**（`arXiv:2606.23112`、`2612.07712`、`2604.10674`、`2510.10197`、`2610.18613`）及 **开源代码仓库**（`K1XE/Skill-SD`、`inclusionAI/AWorld-RL/EnvTuning`、`ZijunSong/EasyOPD-baseline`）的逐行精读，梳理可借鉴的工程/算法细节、实测已验证的坑，以及本文与上述工作的防撞车差异化壁垒。

### 2.1 原文公式与开源实现级对标

| 前沿工作（原文与代码核验） | 基准与设定 | 精读核实的真实实现、超参与局限 | 对 2.0 设计的直接启示 | 与本文的防撞车根本差异 |
| :--- | :--- | :--- | :--- | :--- |
| **Divergence-Point Preference Learning (`ToolGraph + DPO`)**<br>*(Tang, 2026.06, `arXiv:2606.23112`，无官方开源代码)* | `τ²-Bench` 375 题全集（`Qwen3.5-9B`，同基准内自演进，**无留出 test 切分**） | ① 用 `LCP_50` + `SequenceMatcher <= 0.80` + 状态签名构建 161 对分叉；经 `reward_info` 过滤掉 `26%` Airline / `57%` Retail 伪对；<br>② 全 16 组 4-bit QLoRA DPO（`q/k/v/o/gate/up/down`）Sweep：**唯一改善的是 `R2#4`（$\beta=0.20, \mathrm{lr}=5\times10^{-6}, 100$ 步，`chosen=+0.03`）**；一旦 **`chosen` 变负（如 `-0.28` / `-1.16`），哪怕 Margin 高达 `5.05`、Acc `0.94`，仍直接发生灾难性遗忘**；<br>③ 收益拆解：`ToolGraph` 提示编排+Best-of-3 贡献 `+0.034`（`0.304→0.338`），DPO 仅补 `+0.017`（`0.355`），且 Telecom 仍 `50.3%` 卡死 `MAX_STEPS`、DPO 在 Airline/Retail 分别回归 `7` 题和 `18` 题。 | ① 直接采用 $\beta = 0.20$；<br>② **强制要求 `chosen` 对数概率净增益 $> 0$**（因此必须保留 $\mathcal{L}_{\text{pos}}$ + $\mathcal{L}_{\text{dorm}}$ 护栏，绝不用裸 DPO）；<br>③ 加入 `sim <= 0.85` 去重防护，且保留“不单独切入 Telecom `MAX_STEPS` 域”的判断。 | ① `2606.23112` 为**无留出集同基准闭环 + 人工 `ToolGraph` 提示 + Best-of-3 重排 + 修改基座权重（无轨内正常步休眠）**；<br>② 本文**严格 train/dev/test 隔离、推理零额外提示与零 Best-of-N、固定 32 槽第 19 层不变隐状态门控 KV、支持 $M^2 \to M^1$ 逐比特回滚**。 |
| **ReActOPSD**<br>*When Teachers Follow Student Errors* *(Ye et al., 2026.12, `arXiv:2612.07712`)* | ALFWorld / WebShop / Search-QA（`Qwen2.5-1.5B/3B`） | ① **定量实锤**：采样动作 token 上的教师-学生对数概率差只有推理段的 **`1/6.8`**；正确推理前缀下参考动作概率 `>96%`，**换成错误推理前缀后师生双双跌破 `4%`**，只有去掉错误推理才恢复教师优势；<br>② Stage 1 全参 SFT 词表新增 `<RETHINK>`（后继损失按 `|u*|^{-1}` 归一化 + $\lambda_b=0.1$ BCE）；Stage 2 用 `w_{ij}=sg(\sigma(\beta(t_{ij}-s_{ij})))` 采样 token NLL + GRPO；全序列 `ref KL` 截断在 `10`。 | ① 从外部独立证实根因 1：绝不能把学生错误 `<think>` 喂给教师再蒸馏动作；<br>② 沿用其 `|u*|^{-1}` 长度独立归一化思想与逐 token 散度/比率安全截断习惯。 | `ReActOPSD` 必须修改词表插入 `<RETHINK>` 并做**两阶段全参数微调**；本文**冻结基座权重与词表、不改写推理轨迹结构**，直接用可热插拔 32 槽门控 KV 守住行为局部性。 |
| **Skill-SD**<br>*(Wang et al., 2026.04, `arXiv:2604.10674`，开源代码 `K1XE/Skill-SD`)* | AppWorld / Sokoban（`Qwen3-4B-Instruct-2507`） | ① **源码核验 `skill_sd_loss.py`**：使用采样 token Reverse-KL $\rho^{\text{on}} k_3(\ell)$（硬钳制 `(-ell).clamp(max=20.0)`、`log_rho_on.clamp(max=10.0)`）纯粹是因为 20K 多轮 `GRPO` 存不下全词表 logits（`Limitations` 第 527 行明确承认）；<br>② **无 RL 奖励的纯 `Vanilla OPD` 在 AppWorld 仅 `22.8%`（远低于 `GRPO 50.9%`）**；把技能直接塞进学生 prompt 的 `Skill-Augmented GRPO` 在 AppWorld/Sokoban **严重过拟合并跌至 `42.1%` / `20.3%`**；<br>③ 强调 **TITO（Token-In-Token-Out）** 不变量（避免重分词漂移）；技能模板采用 `(success_analysis, mistake_analysis, golden_workflow)` 三段前向总结。 | ① **证实不能只用纯采样 Reverse-KL**（必须搭配已验证翻盘正例 CE + 局部对比）；<br>② 证实经验规则只能给训练态教师（解释了 `Text Playbook` 为什么越写越掉点）；<br>③ 坚持 TITO 原始 `token_ids` 训练、对数比率做数值钳制。 | `Skill-SD` 属全参数 `verl` 多卡在线 `GRPO` 训练（改写整个基座，且依赖外部辅助 LLM 异步总结与 UCB 技能库）；本文零改基座、支持低样本局部修补与逐比特回滚。 |
| **Environment Tuning**<br>*(Lu et al., ICLR 2026, `arXiv:2510.10197`，开源代码 `inclusionAI/AWorld-RL/EnvTuning`)* | BFCL V3 400 题 train / 400 题 test + BFCL V4 OOD（`Qwen2.5-7B` / `Llama-3.1-8B`） | ① **源码核验 `new_multi_turn_fc.py` (`L132-145`)**：在 BFCL `Missing Functions / Missing Parameters` 轮次（`ground_truth_calls` 为空），**模型必须输出 `ResponseType.ANSWER`（拒答/澄清）才算正确；一旦幻觉调用工具直接判 `0.0`**！<br>② 训练端**改写了 BFCL 环境报错文本**（`Actionable Environment Augmentation`）并使用真值中间状态进度奖励 $R_P = \frac{1}{T}\sum (r_t^{\text{state}} r_t^{\text{exec}})$ + 4 阶段全参 `GRPO`（`lr=1e-6, kl_loss_coef=0.1, low_var_kl`）。 | ① **直接定位 BFCL `Missing Functions/Parameters` 提升抓手**：在分叉对与休眠池中必须显式保护并激活“空真值轮输出澄清文本而非强行调工具”的 `y+ vs y-` 对比对；<br>② 我们严格不修改评测环境报错也不读取真值状态奖励 $r_t^{\text{state}}$。 | 属于四阶段高算力全参数 `GRPO` 后训练，且需在训练期注入人工环境反馈提示；本文针对已部署基座做**零环境改造、单步局部可逆编译**。 |
| **Does Self-Distillation Improve Reasoning?**<br>*(Adhinarta et al., MIT, 2026.10, `arXiv:2610.18613`)* | 数学 / LiveCodeBench / SciKnowEval / 工具调用（`Qwen3-1.7B–14B`, `OLMo-3-7B`） | ① 在 `Qwen3-8B` Thinking 上，`OPSD` 使用真解 `Ref z` (`65.0`)、无解 `No z` (`65.3`)、乱序解 `Shuffled z` (`65.1`) 几乎无差，且**全部 24 个 OPSD 变体与留出集策略梯度呈负余弦相似度（`-0.172` 至 `-0.157`）**；<br>② `SDPO` 训科学推理后，**Tool Use OOD 准确率从 `57.9%` 暴跌至 `12.5%`–`35.1%`**，且显著压制 `wait/hmmm/perhaps` 等自我反思纠错习惯。 | **为 2.0 放弃纯 CoT 在线自蒸馏、严格把唤醒重音压在已验证决策段（`1.0` vs 思考段 `0.15`）并锁定轨内正常步 $\mathcal{N}^+$ 保护泛化工具能力提供直接定量背书。** | MIT 工作仅停留在诊断批判；本文以“已验证分叉正例 + 裸锚定对比 + 架构级条件休眠 KV”给出经实证的正向解法。 |

### 2.2 精读提炼：借鉴清单、避坑指南与防撞车边界

1. **直接借鉴的经验证工程与算法设计**：
   * **chosen 对数概率正性健康门控**（来自 `2606.23112`）：训练监控必须记录 $\bar{\Delta}_{\text{dec}}(y^+ \mid s_t; M)$，严防 `chosen` 变负导致正负例概率同步下掉；超参锚定 $\beta = 0.20$。
   * **高相似度近似冗余过滤**（来自 `2606.23112` 算法 1）：对 $(y^+_{\text{dec}}, y^-_{\text{dec}})$ 增加文本/序列相似度门槛（`SequenceMatcher <= 0.85` 且核心动作不同），避免仅标点/措辞微小差异污染对比梯度。
   * **BFCL 空调用澄清对比重点纳入**（来自 `AWorld-RL/EnvTuning` 源码 `new_multi_turn_fc.py`）：针对 `Missing Functions / Missing Parameters`，确保“正确输出澄清/拒答文本 $y^+$ vs 幻觉调工具 $y^-$”与“正确调工具 $y^+$ vs 漏参/错参 $y^-$”同等获得 `L_margin` 清晰边界。
   * **TITO 原生 Token ID 与数值钳制**（来自 `K1XE/Skill-SD`）：全程沿用 `student_input_ids + completion_ids` 原始分词序列，不做字符串再编解码；对数比率与单 token KL 加有限安全上界保护（避免 BF16 尖峰导致梯度爆炸）。
2. **主动避开的 4 个常见实现深坑**：
   * **坑 1（裸 DPO 的 Likelihood Displacement）**：绝不单独使用 $\mathcal{L}_{\text{margin}}$，必须与双段均值 $\mathcal{L}_{\text{pos}}$ 及 $\mathcal{L}_{\text{dorm}}$ 并行，保证正例概率不掉。
   * **坑 2（错推理前缀条件锁死）**：绝不在训练步用学生 `T=1.0` 乱采出的 `<think_wrong>` 作为教师预测动作的前缀（已由 `2612.07712` 与我方 `τ²` 数据双重证伪）。
   * **坑 3（无回报采样 Reverse-KL 弱信号）**：不把 `Skill-SD` 为省 20K 序列显存才退而求其次的“无奖励采样 `k_3`”直接搬进小样本修补（其纯 OPD 仅 `22.8%`），我方单回合局部修补直接采用已验证正例监督与全词表精确 `Forward KL`。
   * **坑 4（规则注入学生侧过拟合）**：借鉴 `Skill-SD` 实证（技能注入学生直降 `-22.8%`）与我方 `Playbook` 实证，**推理期学生保持 100% 干净原始提示**。
3. **与同期工作零撞车的核心壁垒**：
   * 本工作不是提示词工程（无推理期规则/图上下文注入与 Best-of-N 开销），也不是全参数离线 RL 后训练（不改写基座一丁点权重、不修改环境报错、不读中间真值状态奖励）；
   * **独创主线**：聚焦多轮 Agent **行为局部性破坏（Behavioral Locality Violation）**，通过 **① 轨内非触发延续步功能休眠（`N+`）** + **② 分叉点双段均衡正负边界学习** + **③ 冻结底层第 19 层不变隐状态驱动的“解码零额外开销”条件门控 32 槽残差 KV（`StateGatedResidualKV`）** + **④ 原地逐比特可逆自举（$M^2 \to M^1$，0 exception elements）**，形成完整且不可替代的技术与理论闭环。

---

## 3. 2.0 方法架构与数学规格

2.0 架构延续论文唯一核心主线——**多轮 Agent 持续自进化的行为局部性（Behavioral Locality）**，并将其升级为适配“显式思考 + 长上下文工具调用”的完整双粒度框架：

```
冻结已归档分叉分支 ──(1) 零采集提取分叉三元组 (s_t, y^+, y^-) + 同轨迹正常延续步 N^+
         │
         ├──► [模块一：唤醒/休眠双尺度平衡损失]
         │      ├─ 唤醒正锚 L_pos(s_t, y^+): 思考段(0.15)与决策段(1.0)各自独立段内均值 (避开CoT陷阱)
         │      ├─ 唤醒对比 L_margin(s_t, y^+, y^-): Bare锚定局部决策段 DPO/Margin (m_i ∈ {0,1})
         │      └─ 轨内休眠 L_dorm(N^+): 正常延续步同等双段均值 KL(pi_bare || pi_M) (1:1 量纲平衡)
         │
         └──► [模块二：递进双档固定32槽 KV 载体]
                ├─ 2.0-Base (TopLayerResidualKV): 冻结底层 0..19 残差=0，仅写高层 20..39
                └─ 2.0-Gated (StateGatedResidualKV): 第19层不变隐状态一次性生成回合门控 g(s_t) ∈ (0,1)
                       • 唤醒步 g -> 1, 正常步 g -> 0 (解码期 0.0ms 额外开销)
                       • 原地 32 槽叠加 M² = M¹ + g² ⊙ ΔM², 卸载即逐比特恢复 M¹ (0 exception elements)
```

### 3.1 零新增采集分叉对提取协议（Zero-New-Rollout Divergence-Pair Extraction）

**核心工程优势**：`BFCL-V4` 与 `τ²-Bench` 在 R1/R2 采集时已完整将 `root` 与接力成功 `branch` 归档在 Jindo/OSS。提取 $(s_t, y^+, y^-)$ **不需要重新跑任何 GPU 推理或环境交互**，且零触碰 `dev / test`。

1. **数据源绑定（与已有冻结清单 SHA-256 严格一致）**：
   * **BFCL-V4**：
     * R1 池：`91W + 91D`（manifest SHA `ac6b0fb3bb38881656fefcf9823da0caa4893bd41fa706de77fd98d8a32e2b8c`）；
     * R2 池：`25W + 25D`（manifest SHA `42f295bea47f8daf4024fd9a14bcf673ec26cff79c4b9ef91ec4a6eb1198de38`）；
     * 从 Jindo/OSS 源目录对应 case 的父轨迹（首次纠正取 `root.json`，深度 `depth=2` 翻盘的第二处纠正取 `branch-1.json`）按 `(task_id, step_index, prompt_sha256)` 精确匹配唤醒步对应的原失败回复。
   * **τ²-Bench**：
     * R1 池：`24W + 24D`（manifest SHA `6d0d39753a9d90e40774a03e5c6294f83d6b3d42e20bfe0c07f39d7453e14124`）；
     * R2 池：`12W + 12D`（manifest SHA `f12e4c24bf01ea0f5f05e65a3b76d8e02da60c0cc1a3432e7989fcee1d68e04f`）；
     * 从对应 R1/R2 分片科学归档中的父轨迹（`root` 或前序接力分支）按 `(task_id, turn, prompt_sha256)` 精确匹配唤醒步对应的原失败回复。

2. **Token 段切分与有效对比掩码 $m_i$ 契约**：
   * 记单 token `</think>` ID 为 `close_id`（通过 `benchmark_decision_focused.closing_token(tokenizer)` 校验为唯一单 token）。
   * 对任一非空 completion 序列 $y = (y_0, \dots, y_{T-1})$：
     * 若 `close_id` 存在且首次出现在下标 $c \in \{0, \dots, T-2\}$，定义：
       $$I_{\text{think}}(y) = \{0, \dots, c\}, \qquad I_{\text{dec}}(y) = \{c+1, \dots, T-1\}$$
     * 若 `close_id` 不存在（未闭合）或出现在最后一位（决策段为空），则 $I_{\text{think}}(y) = \{0, \dots, T-1\}$，$I_{\text{dec}}(y) = \emptyset$。
   * **正例不变量**：已冻结池中全部 `wake` 正例 $y^+$ 与 `dorm` 正常例 $y^{\text{dorm}}$ 均已在入池时校验 `think_closed == True`、`truncated == False` 且结尾为真实 `EOS`，因此 $|I_{\text{think}}(y^+)| \ge 1$ 且 $|I_{\text{dec}}(y^+)| \ge 1$ 恒成立。
   * **负例匹配与对比有效掩码 $m_i \in \{0, 1\}$**：
     * 为每条 `wake` 样本补充字段 `rejected_completion_ids`（即父轨迹在同一 `(prompt_sha256)` 状态上的原失败回复 `token_ids`）与布尔标志 `has_valid_decision_contrast`（即 $m_i$）；
     * **仅当同时满足以下 4 个条件时置 $m_i = 1$**（参考 `2606.23112` 算法 1 过滤思路并严格 TITO 保真）：
       1. 成功匹配到同 `prompt_sha256` 的父轨迹失败回合且 `rejected_completion_ids` 非空；
       2. $y^-$ 闭合且决策段非空（$|I_{\text{dec}}(y^-)| \ge 1$）；
       3. 决策段 token 序列与正例不同（$y^-_{I_{\text{dec}}(y^-)} \neq y^+_{I_{\text{dec}}(y^+)}$）；
       4. 去近冗余检查：正负决策段解码文本的 `difflib.SequenceMatcher` 相似度 $\le 0.85$（防止仅空格/微调措辞的伪负对进入对比损失；但对于 BFCL `Missing Functions/Parameters` 中“正确澄清/拒答文本 $y^+$ vs 幻觉调用工具 $y^-$”的异类对比对，`action_class` 不同则直接放行）。
     * **若 $y^-$ 因思考未闭合截断（常见于 Airline）或决策段为空/近重复**：置 $m_i = 0$，跳过负例对比项（不强行在残缺序列上计算长度归一对数比，防止边界退化与除零），该样本仍完整参与正例闭合监督 $\mathcal{L}_{\text{pos}}$（自然教会模型闭合思考并输出正确决策）。

3. **教师提示去剧透规范（Hindsight-Clean Teacher Prompt $\tilde{t}_t$）**：
   * 参考 `Skill-SD`（`arXiv:2604.10674`）的三段式前向技能表达，在训练池提取 $\tilde{t}_t$ 时剥离“事后失败剧透”语气前缀（如将 `"Before this action, apply this correction based only on observed evidence: "` 规范化为前向检查原则头 `"Decision policy reminder for this step: "`），同时严格保持 `TITO` 原始分词 IDs 不变。

---

### 3.2 模块一：分叉点验证对比唤醒 + 尺度均衡休眠损失

令 $\pi_{\text{bare}}$ 为内存中加载的冻结基座模型（与 `teacher` 共享完全相同的冻结基座权重，`use_cache=False` 一次前向仅增极低开销），$\pi_M$ 为挂载当前待训练载体（LoRA 或 2.0 KV）的学生模型。

#### (1) 双段独立归一化验证正例损失 $\mathcal{L}_{\text{pos}}(s_t, y^+; M)$
* 先在每个生成位置 $k \in \{0, \dots, |y^+|-1\}$ 计算锚定在**已验证正确序列 $y^+$** 上的混合监督损失（彻底消除学生高温错误思考前缀）：
  $$\ell_{\text{pos}}(k) = (1 - \eta)\,\Big(-\log \pi_M(y^+_k \mid s_t, y^+_{<k})\Big) + \eta\,\mathrm{KL}\Big(\pi_{\text{bare}}(\cdot \mid \tilde{t}_t, y^+_{<k}) \;\Big\|\; \pi_M(\cdot \mid s_t, y^+_{<k})\Big)$$
  其中混合系数默认 $\eta = 0.5$（同时保留已验证动作/闭合 `</think>` 的硬边界收束力与教师软分布平滑正则；消融可检验纯蒸馏 $\eta = 1.0$ vs 混合 $\eta = 0.5$ vs 纯验证 CE $\eta = 0.0$）。
* **双段各自独立求均值（彻底解决梯度稀释）**：
  $$\mathcal{L}_{\text{pos}}(s_t, y^+; M) = \alpha_{\text{think}}\,\frac{1}{|I_{\text{think}}(y^+)|} \sum_{k \in I_{\text{think}}(y^+)} \ell_{\text{pos}}(k) \;+\; 1.0\,\frac{1}{|I_{\text{dec}}(y^+)|} \sum_{k \in I_{\text{dec}}(y^+)} \ell_{\text{pos}}(k)$$
  * 默认 $\alpha_{\text{think}} = 0.15$。无论 `<think>` 长达 400 token 还是 800 token，**决策段权重之和恒为 `1.0`**，思考段总梯度占比严格控制在约 `13%`（`0.15 / 1.15`），永不被长思考吞没。

#### (2) 裸模型锚定的局部决策对比损失 $\mathcal{L}_{\text{margin}}(s_t, y^+, y^-; M)$
* 当 $m_i = 1$ 时，仅在**决策段** $I_{\text{dec}}$ 上计算长度归一化的对数概率偏移：
  $$\Delta_{\text{dec}}(y \mid s_t; M) = \frac{1}{|I_{\text{dec}}(y)|} \sum_{k \in I_{\text{dec}}(y)} \Big(\log \pi_M(y_k \mid s_t, y_{<k}) - \log \pi_{\text{bare}}(y_k \mid s_t, y_{<k})\Big)$$
* 定义带裸参考边界的对比目标：
  $$\mathcal{L}_{\text{margin}}(s_t, y^+, y^-; M) = -\log \sigma\!\Big(\beta\,\big[\Delta_{\text{dec}}(y^+ \mid s_t; M) - \Delta_{\text{dec}}(y^- \mid s_t; M)\big]\Big)$$
  * 默认 $\beta = 0.20$（对标 `2606.23112` 在 `τ²-Bench` 16 组 DPO Sweep 中的最优稳定配置 `R2#4`），$\lambda_{\text{margin}} = 0.5$；
  * **数值保护与健康约束（防 Likelihood Displacement）**：借鉴 `2606.23112` 中“一旦 chosen reward $< 0$ 即触发遗忘”的实证规律，训练日志必须按步记录平均正例对数概率偏移 $\bar{\Delta}_{\text{dec}}(y^+)$ 与 $\bar{\Delta}_{\text{dec}}(y^-)$，要求最终检查点满足 $\bar{\Delta}_{\text{dec}}(y^+) \ge 0$（由 $\mathcal{L}_{\text{pos}}$ 硬保底）；同时 $\Delta_{\text{dec}}$ 差值在输入 `logsigmoid` 前做安全钳制 `[-20.0, 20.0]`；
  * **长度归一化理由**：工具调用与用户澄清回复（尤其是 `Missing Functions/Parameters` 的澄清拒答 vs 幻觉长工具 JSON）的长度差异很大，逐 token 平均可防止单纯偏向短序列；
  * **数值边界**：$\Delta_{\text{dec}}$ 的前向计算只在 $I_{\text{dec}}$ 上切片求 `log_softmax` 的目标 token 概率（无需保存全词表梯度，显存极省），初始化时由于残差/LoRA 为 0，精确满足 $\Delta_{\text{dec}} = 0$、$\mathcal{L}_{\text{margin}} = \log 2$。

#### (3) 尺度严格对齐的轨内功能休眠损失 $\mathcal{L}_{\text{dorm}}(s', y^{\text{dorm}}; M)$
* 直接在同轨迹正常延续样本 $(s', y^{\text{dorm}}) \in \mathcal{N}^+$ 上计算全词表 Forward KL：
  $$\ell_{\text{dorm}}(k) = \mathrm{KL}\Big(\pi_{\text{bare}}(\cdot \mid s', y^{\text{dorm}}_{<k}) \;\Big\|\; \pi_M(\cdot \mid s', y^{\text{dorm}}_{<k})\Big)$$
* 采用**与 $\mathcal{L}_{\text{pos}}$ 完全对称的双段独立均值**（相同 $\alpha_{\text{think}} = 0.15$，决策段 $1.0$）：
  $$\mathcal{L}_{\text{dorm}}(s', y^{\text{dorm}}; M) = \alpha_{\text{think}}\,\frac{1}{|I_{\text{think}}(y^{\text{dorm}})|} \sum_{k \in I_{\text{think}}(y^{\text{dorm}})} \ell_{\text{dorm}}(k) \;+\; 1.0\,\frac{1}{|I_{\text{dec}}(y^{\text{dorm}})|} \sum_{k \in I_{\text{dec}}(y^{\text{dorm}})} \ell_{\text{dorm}}(k)$$
* **双收益**：
  1. `wake` 与 `dorm` 的有效梯度权重之和精确对齐为 **`1.15 : 1.15`（严格 1:1）**，彻底消除 1.0 版本里 `7–20×` 休眠压死唤醒的量纲扭曲；
  2. 训练循环不再需要在每步执行耗时极大的 1,024-token 自回归采样（`generate_with_cache`），单步耗时与显存峰值大幅下降（实测预计提速 **5–8×**），并保持确定性可复现。

#### (4) 2.0 统一训练总目标与零自由度超参表
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{pos}}(\mathcal{W}) + \lambda_{\text{margin}}\, m_i\, \mathcal{L}_{\text{margin}}(\mathcal{W}) + \lambda_{\text{dorm}}\, \mathcal{L}_{\text{dorm}}(\mathcal{N}^+) + \lambda_{\text{gate}}\, \mathcal{L}_{\text{gate}}(\mathcal{W}, \mathcal{N}^+)$$
* **默认固定超参（禁止按 dev 调参或挑选中间步，一律评测预设最终步）**：
  * 损失系数：$\eta = 0.5$，$\alpha_{\text{think}} = 0.15$，$\beta = 0.20$，$\lambda_{\text{margin}} = 0.5$，$\lambda_{\text{dorm}} = 1.0$（`G0` 无休眠对照置 `0.0`）；仅在 `G4 (2.0-Gated KV)` 下启用 $\lambda_{\text{gate}} = 0.1$；
  * 优化器与学习率：`AdamW(weight_decay=0.0)`，梯度裁剪 `1.0`，余弦退火 `min_lr_ratio = 0.1`；
    * `G1 (LoRA r=16, α=32)`：R1 固定 `lr = 5e-5`；
    * `G0 / G2 / G3 / G4 (KV)`：R1 固定 `lr_kv = 1e-3`（`G4` 门控网络 $\phi^{(1)}$ 同步取 `lr_gate = 1e-3`，因初始化 $\sigma(-1)\approx 0.269$ 缩放有效步幅）；R2 `M²` 固定 `lr_kv = lr_gate = 5e-4`；
  * **步数与逻辑批次（严格对齐 v1 冻结置换 `seed=17`）**：
    * **BFCL-V4**：R1 冻结 `91` 对，训练 `2 epochs / 46 updates`，`warmup = 4`（`4 wake + 4 dorm`，`G0` 仅取同顺序 `4 wake`）；R2 冻结 `25` 对，训练 `2 epochs / 25 updates`，`warmup = 3`（`2 wake_r2 + 2 wake_r1 + 4 dorm`）；
    * **τ²-Bench**：R1 冻结 `24` 对，训练 `3 epochs / 18 updates`，`warmup = 3`（`4 wake + 4 dorm`，`G0` 仅取同顺序 `4 wake`）；R2 冻结 `12` 对，训练 `3 epochs / 18 updates`，`warmup = 3`（`2 wake_r2 + 2 wake_r1 + 4 dorm`）。
* **多轮 R2 回放与休眠锚定**：R2 在冻结父体 `M¹` 上仅更新二轮增量，回放 R1 样本继续维持正负边界，`dorm` 锚定冻结父体 `M¹`（在正常延续步上防止 $\Delta M^2$ 破坏 `M¹` 已修复行为）。

---

### 3.3 模块二：递进双档 KV 载体 2.0

两档载体均严格继承 1.0 的核心物理契约：**冻结基座全部权重、固定 32 个前置位置（`Slot 0..31`）、`Init KV` 来自领域中性提示且初始残差严格为 0、支持原地叠加 $M^2$ 与逐比特零误差回滚**。

#### 第一档：`2.0-Base` —— 高层聚焦残差 KV（`TopLayerResidualKV`，零额外参数）
* **结构动机**：[alfworld_gate2_probe_2026-12-04.md](../reports/alfworld_gate2_probe_2026-12-04.md#L52-L64) 实测表明，任务可分性在解码器深层才显著涌现，而浅层主要处理词汇、RoPE 局部结构与语法约束；同时 τ² `Offline SFT KV` 出现语法率小幅下滑（`100% → 94.12%`）。
* **张量规格**（以 40 层 `Qwen3-14B` 为例，记总层数 $L=40$，分层边界 $L_{\text{split}} = L // 2 = 20$，KV 头数 $H_{\text{kv}}=8$，槽数 $S=32$，头维度 $D=128$）：
  * **底层 `0..19` 层**：恒等缓冲 `initial_keys[:20]`、`initial_values[:20]`，**无任何可训练参数**，残差严格恒为 `0`；
  * **高层 `20..39` 层**：仅分配可训练 FP32 残差 `delta_keys_top`、`delta_values_top`，形状为 `[20, 8, 32, 128]`（参数量减半至 `2 × 20 × 8 × 32 × 128 ≈ 1.31M` 标量）；
  * **物化与回滚**：`materialize()` 拼接 `base[:20]` 与 `_FrozenResidualSum(base[20:], delta_top)`，输出完全标准的 `[40, 8, 32, 128]` BF16 张量；推理侧与 R2 原地叠加快照**零改动复用现有管线**，底层差量恒 `0`，回滚例外元素精确为 `0`。

#### 第二档：`2.0-Gated` —— 状态条件软门控休眠残差 KV（`StateGatedResidualKV`）
* **结构动机**：在 `2.0-Base` 基础上引入**输入状态条件门控 $g(s_t) \in (0, 1)^{20 \times 8}$**，把“仅靠 KL 惩罚的软休眠”升级为**“正常步物理关断、关键决策步按需开启”的架构级条件休眠**，直接抑制长上下文中的背景常驻偏置（目标消除 BFCL `12W/10L`、τ² `3W/3L` 互抵）。

1. **核心数学不变量（底层无残差 $\Rightarrow$ 门控特征严格跨版本不变！）**：
   * 因为 `layers[0..19]` 在 `Bare`、`M¹`、`M²` 中**残差严格恒为 0**（KV 缓存逐比特完全等于 `Init KV[:20]`），所以任意输入状态 $s_t$ 经过第 `19` 层出口时的隐状态 $h^{(19)}(s_t)$ **在 Bare、M¹、M² 之间逐运算完全不变**！
   * 这意味着：二轮 `M²` 冻结 `M¹` 时，不仅能复现与 `M¹` 一模一样的底层隐状态，而且每回合只需在第 `19` 层出口**算一次**门控向量。

2. **轻量瓶颈门控网络 $\phi$ 与零初始化保证**：
   * 在每一决策回合，仅读取**提示结尾段（Prompt-Only，不含已生成回复 token）**的第 `19` 层出口隐状态 $h^{(19)}_{1:L_p} \in \mathbb{R}^{L_p \times d}$：
     $$u(s_t) = \Big[\mathrm{RMSNorm}\big(h^{(19)}_{L_p}\big)\;\Big\|\;\mathrm{RMSNorm}\big(\tfrac{1}{\min(L_p, 64)} \sum_{j=\max(1, L_p-63)}^{L_p} h^{(19)}_j\big)\Big] \in \mathbb{R}^{2d}$$
     $$g(s_t) = \sigma\!\Big(W_2\,\mathrm{SiLU}(W_1 u(s_t)) + b_2\Big) \in (0, 1)^{L_{\text{top}} \times H_{\text{kv}}}$$
     其中瓶颈隐维 $r_g = 32$（针对 `Qwen3-14B` 总参数量仅 $< 0.35\mathrm{M}$）。
   * **零残差等价性初始化**：初始化 $\Delta K_{\text{top}} = 0, \Delta V_{\text{top}} = 0$（FP32 全零），同时偏置 $b_2$ 初始化为 `-1.0`（初始 $\sigma(-1) \approx 0.269$，梯度畅通且偏向休眠）。在第 0 步时 $g(s_t) \odot 0 = 0$，经 `_FrozenResidualSum` 精确保持 `Init KV` 原始比特，与裸基座 **logit 差严格精确为 0**。

3. **训练-推理严格一致与“解码 0.0 ms 额外开销”机制**：
   * **训练前向（`use_cache=False`）**：`StateGatedResidualKV` 在 `layer 19` 出口提取 `h_{19}[:, :L_prompt]`（显式传入当前样本 `prompt_len = L_prompt`，**绝不偷看 `completion[:-1]`**）算出 $g(s_t)$（形状 `[1, 20, 8, 1, 1]`），并在注入 `layer 20..39` 注意力计算前即时物化该样本的条件 PREFIX：
     $$K_\ell(s_t) = \mathrm{where}\big(\Delta K_\ell = 0,\; K_\ell^{\text{base}},\; K_\ell^{\text{base}} + g_\ell(s_t)\odot \Delta K_\ell\big)$$
     （$V_\ell(s_t)$ 同理，使用 BF16 目标精度）。
   * **推理生成（`use_cache=True`，`generate_with_cache`）**：
     * **Prefill 步**（单次前向输入长度 $L_p$）：执行完 `layer 19` 后，由同一段提示隐状态算出完全等价的 $g(s_t)$，立刻将条件化后的 `K_\ell(s_t), V_\ell(s_t)` 原地写入 `past_key_values.layers[20..39]`（占前 32 槽），随后 `layer 20..39` 完成 Prefill 并将新生成的提示 KV 追加在 32 槽之后；
     * **全部 Decode 步（至多 1,024 tokens）**：逐 token 生成时直接从 `DynamicCache` 读取已经条件化好的 `layers[20..39]`，**门控网络 $\phi$ 不再执行，解码期额外计算开销 = 0.0 ms**！

4. **门控选择性损失 $\mathcal{L}_{\text{gate}}$**：
   $$\mathcal{L}_{\text{gate}}(\mathcal{W}, \mathcal{N}^+) = \mathbb{E}_{s_t \in \mathcal{W}}\big[(1 - \bar{g}(s_t))^2\big] + \mathbb{E}_{s' \in \mathcal{N}^+}\big[\bar{g}(s')^2\big]$$
   其中 $\bar{g}(s) = \frac{1}{L_{\text{top}} H_{\text{kv}}} \sum_{\ell, h} g_{\ell, h}(s)$。在休眠锚点 $\mathcal{N}^+$ 上直接将门控拉向 `0`，在唤醒触发步 $\mathcal{W}$ 上打开至 `1`。

5. **多轮原地叠加与逐比特回滚（$M^2 \to M^1$）**：
   * 进入 R2 时，冻结 R1 检查点参数（`delta_1` 与门控权重 $\phi^{(1)}$），新增一组同构 R2 增量 `delta_2`（FP32 全零初始化）与二轮门控 $\phi^{(2)}$。
   * 任意状态 $s_t$ 的高层物化缓存定义为叠加形式：
     $$M^2(s_t) = \mathrm{Base} + g^{(1)}(s_t) \odot \Delta M^{(1)} + g^{(2)}(s_t) \odot \Delta M^{(2)}$$
     （在 BF16 物化与增量检查中：分别保存冻结父体分量 `(base_state_1, phi_1, delta_1)` 与独立二轮组件 `(phi_2, delta_2)`）。
   * **结构级严格逐比特回滚**：因为 $\Delta M^{(2)}$ 与 $\phi^{(2)}$ 保存在完全独立的二轮补丁字段（`r2_patch.*`）中，且第 19 层特征与 `base_state_1, phi_1, delta_1` 均逐比特冻结未动，**卸载/置零二轮补丁即可在任意输入状态 $s_t$ 上 100% 逐比特精确恢复 $M^1(s_t)$（0 exception elements）**，推理槽数始终恒定为 32。

---

## 4. 代码模块落点与工程不变量（供 Codex 实现）

为保证与既有 1.0 资产完全物理隔离，所有 2.0 实现均以**新增独立模块与独立目录**落地，不覆盖 v1 脚本、不修改已冻结 manifest 或 Jindo v1 目录：

### 4.1 建议新增代码清单

| 文件路径 | 核心职责与关键接口 |
| :--- | :--- |
| `src/dormant_kv/divergence_pairs.py` | 零采集提取并校验 $(s_t, y^+, y^-, m_i)$；`split_think_decision(token_ids, close_id)`；对源父轨迹做 `prompt_sha256` 严格对齐、`SequenceMatcher <= 0.85` 去近冗余过滤与 $m_i \in \{0, 1\}$ 掩码生成；`sanitize_hindsight_prompt()`。 |
| `src/dormant_kv/verified_locality_loss.py` | `segment_mean_loss(...)`（`I_think` 与 `I_dec` 独立平均，`alpha_think=0.15`）；`verified_wake_loss(...)`（混合 CE + 干净前向 KL）；`bare_anchored_decision_margin_loss(...)`（裸参考对数概率差 $\mathcal{L}_{\text{margin}}$）；`balanced_dormancy_kl(...)`（等量纲休眠 KL）；`gate_selectivity_loss(...)`。 |
| `src/dormant_kv/gated_residual_kv.py` | `TopLayerResidualKV`（`2.0-Base`）与 `StateGatedResidualKV`（`2.0-Gated`）；实现第 `L//2 - 1` 层隐状态只读提取（支持显式 `prompt_len` 切片）、单次 Prefill 动态写入 `DynamicCache`、R2 冻结父体 + 独立 `r2_patch` 叠加与逐比特回滚校验。 |
| `scripts/modern_extract_divergence_pairs.py` | 离线在 Jindo/OSS 已归档的 `BFCL R1/R2` 与 `τ² R1/R2` 源轨迹上提取并冻结 `v2` 分叉对训练池，校验原池 SHA 与 `dev/test_tasks_read == 0`。 |
| `scripts/modern_train_v2.py` | 统一支持 `v2-Loss + LoRA`、`v2-Loss + FullLayer-KV`、`v2-Loss + TopLayer-KV`、`v2-Loss + StateGated-KV`（R1 与 R2）训练，输出写入独立 `v2` Jindo 命名空间并做 OSS 完整回读校验。 |
| `tests/test_locality_v2.py` | 纯 CPU 单元与数值契约测试（见 4.2）。 |

### 4.2 强制单元测试清单（`tests/test_locality_v2.py`）
1. **双段独立归一化不变性测试**：构造两组相同决策 token 损失、分别配 20 token 与 600 token 思考段的样本，断言决策段梯度大小**完全相等**（误差 `< 1e-6`），不受思考长度稀释。
2. **负例掩码 $m_i=0$ 安全退化与冗余过滤测试**：当 $y^-$ 未闭合、`I_dec(y^-) = ∅`、与 $y^+_{\text{dec}}$ 完全相同或 `SequenceMatcher` 相似度 `> 0.85`（且同类动作）时，断言 `m_i == 0`、无 NaN/除零、contrastive term 梯度精确为 `0`；而当 $y^+$ 为澄清拒答且 $y^-$ 为工具调用时断言 `m_i == 1` 正常放行。
3. **`StateGatedResidualKV` 零初始化与 Prefill/Decode 一致性测试**：
   * 断言第 0 步前向（`use_cache=False`）与逐步生成（`use_cache=True`）和裸骨干 logit **最大绝对差 == 0.0**；
   * 断言随机非零权重下，训练态传入 `cat(prompt, comp[:-1])`（指定 `prompt_len=len(prompt)`）与推理态 `Prefill(prompt)` 计算出的门控向量 $g(s_t)$ **逐元素一致**，且后续 Decode 步不再改动 `g(s_t)` 与 `prefix_cache`（解码无额外门控调用）。
4. **多轮 $M^2 \to M^1$ 逐比特回滚测试**：在多组随机提示下比较“直接加载 $M^1$”与“加载 $M^2$ 后卸载/置零 `r2_patch`”的缓存及输出 logits，断言不一致元素数 `== 0`。

### 4.3 灵境 H20 平台工程不变量（必须继承）
1. **磁盘容量边界**：容器根盘与 `/tmp` 仅约 `18.45 GiB` 可用，所有新提取分叉池、训练检查点与评测轨迹必须直接落在 `/project-storage/...` 独立 `v2` 命名空间，并通过 OSS 完整字节回读与 SHA-256 校验。
2. **PyTorch 2.6 GQA + 显式掩码内核路径**：在 H20（`torch 2.6.0+cu124`）上执行带 32 槽 KV 前缀的推理生成时，必须继续启用经 [main-v1-kv-mask-kernel-probe.json](../evidence/tau2_local_sim/main-v1-kv-mask-kernel-probe.json) 验证的无引用泄漏 `repeat_kv` + memory-efficient SDPA 临时上下文（无 KV 前缀组及 32B 用户模拟器保持原生 Flash 路径不变）。
3. **同卡物理配对**：`BFCL`（120 题 dev）与 `τ²-Bench`（30 题 dev）所有新增组评测必须严格按任务 ID 绑定各自 `Bare` 基线的同一物理 H20 卡槽与相同采样超参（`T=0.6, top_p=0.95, top_k=20, max_new_tokens=1024`）。

---

## 5. 分阶段验证路线图与预注册统计协议

### 5.1 Phase 1：零新增采集快速验证定型（仅用冻结 train 池 + dev）

利用已缓存的 `Bare`、`Text Playbook`、`Unanchored KV`、`1.0 DF-Dormant KV`、`Offline SFT KV/LoRA` 基线成绩，仅新提取 `v2` 分叉对并训练/评测以下 **5 个严格递进消融组（`G0–G4`）**（全部先在 **`BFCL-V4`（91 对 R1 + 25 对 R2 → 120 题 dev）** 与 **`τ²-Bench`（24 对 R1 + 12 对 R2 → 30 题 dev）** 并行验证）：

| 编号 | 实验组名称 | 监督损失 | 载体机制 | 核心验证问题 |
| :--- | :--- | :--- | :--- | :--- |
| **G0** | `v2-Unanchored-KV` | 2.0 无休眠（$\lambda_{\text{dorm}}=0$，同顺序 4 wake/步） | `2.0-Base`（高层 `20..39` 32 槽 KV） | **同代严格休眠消融**：剥离损失升级因素，单独检验 2.0 配方下移除 $\mathcal{L}_{\text{dorm}}$ 是否发生局部性破坏（直接补全主假设 `H2`）。 |
| **G1** | `v2-Loss + LoRA` | 2.0 完整（`L_pos + L_margin + L_dorm`） | LoRA (`r=16, α=32`) | 检验 2.0 损失在通用参数载体上的净上限（能否同时超越 `Offline SFT LoRA` 与 `1.0 Dormant LoRA`）。 |
| **G2** | `v2-Loss + FullLayer-KV` | 2.0 完整（`L_pos + L_margin + L_dorm`） | 40 层静态 32 槽 KV | **纯损失消融**：剥离载体改动，检验修复 CoT 陷阱 + 量纲均衡 + 负例对比给 KV 带来的净提升。 |
| **G3** | `v2-Loss + TopLayer-KV` | 2.0 完整（`L_pos + L_margin + L_dorm`） | `2.0-Base`（高层 `20..39` 32 槽 KV） | **分层局部性消融**：检验冻结底层残差能否消除工具语法微降并稳定决策表征。 |
| **G4** | `v2-Loss + StateGated-KV` | 2.0 完整（含 `L_gate`） | `2.0-Gated`（R1 `M¹` 与 R2 `M²`） | **完整 2.0 主方法**：两基准均跑通 `M¹ → M²` 原地叠加，检验条件门控能否拉开 $\bar{g}_{\text{wake}}$ vs $\bar{g}_{\text{dorm}}$、压低对 `Bare` 原本做对题目的回归破坏，并验证 `M² → M¹` 零例外逐比特回滚。 |

### 5.2 多维行为局部性验收指标（不只看总准确率）
在 `BFCL dev-120` 与 `τ² dev-30` 上同时汇报：
1. **严格通过率（Overall & 分域/分子类）**；
2. **局部性核心指标 —— Bare 已过题回归数（Regression Loss Count）与 `Win / Loss / Tie`**：区分“+2 题（`3W/1L`）”与“+2 题（`12W/10L`）”；
3. **推理与格式稳定性**：思考未闭合率、1,024-token 截断率、平均生成长度、工具语法合法率、执行器接受率；
4. **训练与门控健康诊断（G1–G4 / 仅 G4）**：训练过程强制输出正例对数概率偏移 $\bar{\Delta}_{\text{dec}}(y^+)$（校验 `chosen reward positivity >= 0`）；G4 额外汇报开发集中高需求翻盘类似步 vs 常规简单查询步的 $\bar{g}(s_t)$ 分布与均值比，以及 `M² → M¹` 逐比特回滚零例外确认。

### 5.3 预注册统计检验协议（替代 36 对全矩阵 Holm 自我稀释）

吸取 [tau2_local_sim_dev_results.md](../reports/tau2_local_sim_dev_results.md) 中 9 组全两两对比（36 对 Holm 校正把所有 $p$ 乘大至 `1.0`）的教训，2.0 正式采用顶会标准的**预注册主假设检验族**：
* **预注册 4 项核心主假设检验（仅对该 4 项做 Holm-4 多重比较校正）**，每项报告双侧精确 McNemar $p$、校正后 $p_{\text{Holm4}}$，以及按独立 `task_id` 20,000 次配对 Bootstrap 95% CI（`seed=17`）：
  1. **H1（整体自进化净收益）**：`2.0-Gated KV` vs `Bare`
  2. **H2（功能休眠局部性价值）**：`2.0-Gated KV (G4)` vs `v2-Unanchored-KV (G0)`（同时汇报与历史 `1.0 Unanchored KV` 对照）
  3. **H3（参数化 KV 编译 vs 提示工程）**：`2.0-Gated KV` vs `Text Playbook`
  4. **H4（2.0 重构相对 1.0 基线净收益）**：`2.0-Gated KV` vs `1.0 DF-Dormant KV`
* **其余消融与参照对比**（`G0/G1/G2/G3` 递进拆解、`Offline SFT LoRA`、`M² vs M¹`）作为机制剖析表，完整报告 `Win / Loss / Tie` 与 95% Bootstrap CI，不混入主假设 Holm 分母。

### 5.4 Phase 2 决策门（根据 dev 增幅决定最终现代主实验组合）
1. **门槛与选型**：
   * 若 `2.0-Gated KV` 在 `BFCL dev-120` 与 `τ² dev-30` 上同时稳步超过 `Bare` 与 `1.0 DF-Dormant KV`，且相比 `Unanchored / Offline SFT` 展现出更低的 `Bare` 回归失分与更稳健的格式/长度指标；
   * 则进入拍板：决定是以 **`τ²-Bench (test-60)` + `BFCL-V4 (test-200)`** 作为双现代主基准一次性解封盲测，还是进一步接入零 Docker 的 **`AppWorld`**（Python 3.11+ 本地离线执行环境）替代 `BFCL` 构成体量更大的双现代主基准。
2. **最终论文布局（不浪费已有高价值证据）**：
   * **Section 4（现代主实验）**：`τ²-Bench` + 第二现代主基准（`BFCL-V4` 或 `AppWorld`），用 2.0 架构正面展示在现代 Thinking 长上下文工具 Agent 上的收益与行为局部性优势；
   * **Section 3 & 5（机制解剖、扩展性与系统压测）**：保留已冻结封存的 `ALFWorld`（3 种子稳定性、支集消融证实轨内正常步不可替代、注意力汇点定量拍片、跨 `Qwen3-8B / Qwen2.5-7B` 架构、单卡 $K=32$ 并发延迟/显存压测）与 `WebShop test-500`（4,000 局盲测大样本统计显著性），共同构成严密的实证闭环。
