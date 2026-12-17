# 路线 A（Fast-v4）定稿设计：8 卡分布式加速与 `Dormant-GRPO` 四组快速验证（BFCL-V4 + 高分辨率 OOD）

> **状态**：唯一现行路线 A 执行定稿（工程提速目标 **10–20×**，阶段实测 **4.85×**；经用户于 2026-12-16 13:58 明确决定执行 **两段式先诊断再定稿**：**第一段先完成 `GRPO-DAPO` 与 `EnvTuning-UniformKL` 各 `30` 轮及 `Bare` 全量基准并立刻跑完 `D1–D4` 诊断暂停汇报；暂不自动启动第 3 组 `Dormant-GRPO`，待查看真实诊断数据确认/迭代方案后再放行**）  
> **平滑暂停 `v3` 规则（严禁删档）**：首先干净停止仍在运行的 `v3` 慢速串行 `GRPO-DAPO` 任务（保留已完成第 1–13 轮记录、三组 5 轮冒烟与已完整 OSS 校验的 `Bare slot06` 评测分片 `254/2,043` 题，SHA `cbe94891051db6f205d06ef2346fa62b8da7bed13f132e1791b80bc8d77dc628`，零删档），并继续保持 8 张 H20（`SLOTS = (1, 2, 3, 4, 5, 6, 8, 9)`）占卡常驻进程。  
> **适用基座与载体**：`Qwen/Qwen3-8B`（`enable_thinking=True`，revision `b968826d9c46dd6066d109eabc6255188de91218`，直接复用集群共享 Jindo `/path/to/project-assets/models/Qwen3-8B`，严禁联网下载 HF） · `LoRA (r=32, alpha=64)` 全 7 投影（`q/k/v/o/gate/up/down`），基于 [lora.py](../src/trace_base/lora.py) 的 `FrozenLoRA.disable_adapter()`（**参考策略额外显存 = `0 GB`**）。  
> **独立命名空间（零覆盖 `v3` / `v1` / `v2`）**：
> * Jindo 工作目录：`/path/to/project-assets/bfcl-route-a-fast-v4`（`Bare` 仅只读复用 `v3` 已校验的 `slot06` 分片，其余 7 个分片与全部训练写本命名空间）；
> * 本地轻量证据与最终报告：`evidence/bfcl_v4_mt/route_a_fast_v4/`、`reports/route_a_fast_4group_dev_results.md`。  
> **硬性隔离**：
> * 训练：`BFCL-V4 Main-4` 官方冻结切分（`split_sha256 = 76db9458f85227e8fcbac68822f052d8e3227ca8f4737c360d404818b5494177`：`train_r1: 320 + train_r2: 160 = 480` 题）；
> * 评估：`BFCL Main-4 dev-120` + 零样本高分辨率 OOD 套件（`BFCL irrelevance 240` + `live_irrelevance ~882` + `live_simple 258` + `IFEval 541`）；
> * 零付费 API（`paid_API_requests == 0`）、零 Docker、零 LLM 裁判、不修改官方判分或环境报错文案；**绝对封存并严禁读取任何独立测试清单（`BFCL test-200`、`τ² test-60`、[retail_independent_test_v1.json](../manifests/retail_independent_test_v1.json)，强制 `test_tasks_read == 0`）**。  
> **关联参考**：[route_a_a0_train.py](../scripts/route_a_a0_train.py) · [learn.py](../src/route_a_a0/learn.py) · [losses.py](../src/route_a_a0/losses.py) · [rollout.py](../src/route_a_a0/rollout.py) · [policy.py](../src/route_a_a0/policy.py) · [lora.py](../src/trace_base/lora.py) · [bfcl_env.py](../src/dormant_kv/bfcl_env.py) · [route_a_phase_a0_diagnostic_bfcl.md](route_a_phase_a0_diagnostic_bfcl.md) · [HANDOFF.md](HANDOFF.md)

---

## 1. Fast-v4 四组受控对比矩阵（`M = 30` 轮完整扫过 `480` 题，含本文方法）

原 `v3` 串行方案单轮耗时约 `46–148 分钟`（均速 ~`1.25 小时/轮`），跑完三组纯基线需要 `8–10` 天；同时 [smoke-Skill-SD.json](../evidence/bfcl_v4_mt/route_a_phase_a0/smoke-Skill-SD.json) 已实测出 NeurIPS 2026 `Skill-SD` 默认 `λ=0.001` 产生的加权蒸馏项仅 `3.94e-5`（比 `grpo_loss = -0.137` 小 `3,500×`）。因此 Fast-v4 **将纯工程吞吐提速至 8 卡并行，直接用 `M = 30` 轮（完整扫过全部 `480` 道官方 `Main-4` 训练题 `1` 个 Epoch，`1,920` 局/组）把顶会基线与本文 `Dormant-GRPO` 一次跑齐**（总计约 `12–16` 小时）：

| 实验组 | 方法来源 | 优化与局部性策略 | 角色与检验目的 |
| :--- | :--- | :--- | :--- |
| **1. `Bare` (`Qwen3-8B Thinking`)** | 原生开源基座 | 无微调；**直接复用已校验的 `slot06` (`254/2,043`)**，仅补跑其余 7 个分片 | 确定 `Qwen3-8B` 在域内 `dev-120` 与高分辨率 OOD（`1,382 + 541`）上的统一零样本起点 |
| **2. `GRPO-DAPO`** | *Nature* 2025 + **NeurIPS 2025** | 在线多轮 DAPO（`clip [0.80, 1.28]`, `token-mean`），`kl_coef = 0.0`，`All-Pass` 组无梯度（自然跳过） | 测无局部性约束的纯 RL 上限与遗忘/OOD 误触发退化幅度 |
| **3. `EnvTuning-UniformKL`** | **ICLR 2026**（KL 范式，不改报错文案） | 同一 DAPO 目标 + **全助手 token 均匀 $k_3$ 逆向 KL**（$\beta_{\text{KL}} = 0.10$），`All-Pass` 组同样梯度为 `0` | 检验全局均匀 KL 对可塑性（涨分幅度）与已掌握任务留存的局限 |
| **4. `Dormant-GRPO`（本文方法）** | 100% 建在 **`GRPO-DAPO`** 中稿主干上的即插即用设计 | 同一 DAPO 主干 + **(1) `All-Pass` 已掌握轨迹回收缓冲 $\mathcal{D}_{\text{mastered}}$** + **(2) 确定性回合级“可塑/休眠”非对称划分**（仅 `m_plas` 做 DAPO，仅 `m_dorm` 与 $\mathcal{D}_{\text{mastered}}$ 做 $\beta_{\text{dorm}} = 0.10$ 的 $k_3$ 锚定） | 在**完全同等训练题序、采样预算与唯一正则强度（`0.10`）**下，验证是否实现更优的“域内涨分 vs 零遗忘/OOD 局部性”帕累托改进 |

> 注：`Skill-SD (Local)` 保留在后续论文总表补齐时使用同一个快速引擎仅花 `~4` 小时补跑；本轮集中资源第一时间验证**核心问题 + 本文方法是否成立**。

---

## 2. 精确数学等价的 10–20× 工程提速规格（零算法近似、严禁破坏 TITO）

### 2.0 必须遵守的 TITO 不可融合红线

在 [rollout.py](../src/route_a_a0/rollout.py) 第 66 与 79–83 行中，后续回合追加历史对话时剥离了前几步的 `<think>...</think>`（这是官方推理多轮对话标准模板）。因此**多轮对话不能拼成一条单序列算完整前缀隐藏态**——第 $u+1$ 步的 `prompt_token_ids` 并不包含第 $u$ 步的 `<think>` token！**必须严格保留按单个生成步 `(prompt_token_ids, token_ids)` 打分与反传的 TITO 语义**，通过下面四项**100% 数学等价**的并行化与去冗余消除全部耗时：

### 2.1 四项无损提速措施（保留 `old_log_prob_source = "frozen_old_policy_full_forward_completion_lm_head"`）

1. **8 卡分布式精确 LoRA 梯度归约（`~7–8×` 反传加速，零 NCCL 风险）**：
   * 当前 [route_a_a0_train.py](../scripts/route_a_a0_train.py) 与 [learn.py](../src/route_a_a0/learn.py) 让 7 张卡等待 `slot01` 串行反传全部 `16` 题（~20 万 token）。改为 **8 卡各采样 `2` 题，按完整生成步跨卡均衡反传，Jindo 聚合 FP32 LoRA 梯度**：
     * **步 1（8 卡并发采样与本地计数汇总）**：所有 `8` 张卡（`SLOTS = (1, 2, 3, 4, 5, 6, 8, 9)`）均启用 `policy.adapter.enable_gradient_checkpointing()`（`use_reentrant=False`）。每卡采样完自己那 `2` 题（`8` 局）并本地算好 `rewards / advantages` 与（针对 `Dormant-GRPO`）`m_plas / m_dorm` 掩码后，将小体积计数元数据 `counts-slot{s}.json`（含本地 `total_tokens`、`plas_tokens`、`active_dorm_tokens`、本地候选 `All-Pass` 回合明细、`rollout_sha256`）原子写入本轮 Jindo 目录。
     * **步 2（`slot01` 全局分母与 $\mathcal{D}_{\text{mastered}}$ 调度同步 `< 1 秒`）**：`slot01` 集齐 8 份计数后算出本轮全批精确全局分母（`global_total_tokens`、`global_plas_tokens`、`global_active_dorm_tokens`、`active_group_count`）；若是 `Dormant-GRPO`，同时更新 $\mathcal{D}_{\text{mastered}}$ 并从中确定性抽取至多 `8` 个已掌握回合（**每张卡至多分配 `1` 个回合**，直接打包写入 `sync-round{r}.json`）。
     * **2026-12-16 授权修订**。采样槽位与题序固定。主卡将未跳过的生成步按输入和输出总长度 L 的估计计算量 `L × (40000 + L)` 从大到小分配给当前估计负载最低的卡，先计入各卡已分配的回收步。估计值只影响分配。每步保留原轨迹的优势、掩码和完整 TITO 序列，按来源 SHA-256 读取，按任务、轨迹和生成步核验恰好覆盖一次。
     * **步 3（8 卡同时本地反传与梯度落盘）**：全部 8 张卡读取 `sync-round{r}.json`，按分配的完整生成步（及 `Dormant-GRPO` 下分到的至多 `1` 条回收回合）**严格使用全局分母**累加反传（各卡参数严格处于同一 $\theta_{\text{old}}$），完成后将全 `28×7×2 = 392` 个 LoRA 参数张量的 **FP32 `.grad`（仅约 `174 MB`）** 以 safetensors 原子写至 `grad-slot{s}.safetensors`（若本卡所有步均被跳过产生零梯度，则在元数据 `grad-meta-slot{s}.json` 中显式标记 `has_grad=false` 无需写大文件），随附本地标量损失汇总与 TITO 审计偏差列表。
     * **步 4（`slot01` 集中求和优化并发布新权重）**：`slot01` 读取所有非空梯度分片按精确浮点逐张量相加，写入 `param.grad`（在无限精度下与单卡全批累加严格恒等，实际仅差 FP32 并行加法舍入），执行全局 `clip_grad_norm_(..., 1.0)` + `optimizer.step()`，原子发布 `iter_{r}.safetensors`；确认其余槽同步完毕或入档策略允许后，**立即清理中间 `grad-slot*.safetensors`** 防止占满 Jindo。

2. **单 epoch 更新消除多余双前向（`~2×` 反传前向加速，`0.0` 数值差异）**：
   * 在 `ppo_epochs = 1` 且参数在整个梯度累加期保持 $\theta_{\text{old}}$ 不变的设定下，原 [learn.py](../src/route_a_a0/learn.py) 第 43 行与第 54 行对完全相同的 `(prompt, response)` 与完全相同的权重跑了**两次一模一样的整段前向**！
   * 现直接执行**一次带梯度的前向** `current = completion_log_probs(policy.model, prompt, response)`，令 `old = current.detach()`，同时在本地基于 `old` 与 `rollout_log_probs` 计算完全相同的 TITO 审计统计。由此确保更新前 $r_t \equiv 1.0$（`pre_update_max_abs_log_prob_diff == 0.0`）且立省一半计算。*(另在每次冒烟与正式首轮保留 1 条随机步做一次额外 `no_grad` 对拍断言，确认两者误差 `== 0.0`)*。

3. **跳过严格零梯度步的无效反传（`~1.4–2×` 额外加速）**：
   * **`GRPO-DAPO`**：对所有 `advantage == 0.0` 的轨迹（包含 `All-Pass` 组与全失败零方差组），RL 损失与梯度严格恒等于 `0` —— **直接跳过带图前向与 `backward()`**（仅若开启全量 TITO 审计则走极轻量 `no_grad` 前向，或直接记录活跃步骤审计；在已通过 TITO 门禁的正式快速跑中仅对有梯度步记审计即可，零方差组耗时降为 `0`）。
   * **`Dormant-GRPO`**：对零方差非 `All-Pass` 组（全失败零方差），既无 `m_plas` 也无 `m_dorm`，**直接跳过带图前向与 `backward()`**；对 `All-Pass` 组，只做入库挑选，在本轮当前位置同样不做 RL 反传（其保护作用通过 $\mathcal{D}_{\text{mastered}}$ 在本轮及后续轮均匀分摊到 `8` 张卡执行）。
   * **`EnvTuning-UniformKL`**：所有有效助手步均有全局 KL 项，全部保留正常 KL（与零优势组跳过 RL 仅省 KL 无关，KL 照常反传）。

4. **非长上下文 `batch_size = 8` 并发采样 + 10 轮一次 OSS 归档（`~1.5×` 提速）**：
   * 每张卡负责的 `2` 题共 `8` 局 rollout：若两题**均非 `long_context`**（即 `all("long_context" not in case["task"]["id"] for case in two_cases)`），直接合并为单次 `batch_episodes(..., batch_size=8)` 在 H20-141GB 上 8 并发推进；若含 `long_context` 题，则保持每题 `batch_size=4` 防止超长 KV 显存抖动。
   * 轨迹大包压缩与 OSS 归档改为**每 `10` 轮（`iter 10, 20, 30`）执行一次**（原每 `5` 轮一次每次传数 GB 拖慢节奏），本地控制心跳 `roundXX-live.json` 与轻量统计仍逐轮即时落盘，确保可随时监控单轮进度与恢复。

---

## 3. `Dormant-GRPO` 精确算法规格（零外挂模型、零额外参考显存）

### 3.1 共用在线可验证 BFCL-V4 稠密奖励

完全复用 [losses.py](../src/route_a_a0/losses.py) 中的 `bfcl_dense_reward(task, episode, train_ids)`：严格通过（`grade["valid"] and not forced_quit`）得 **`1.0`**；否则按官方首失败轮 $k_{\text{fail}}$ 与完整清晰度得 $0.6 \cdot (k_{\text{fail}} / M_{\text{turn}}) + 0.1 \cdot \mathbb{I}[\text{think\_closed} \land \text{no\_parse\_err}] \in [0.0, 0.70]$，保留 **`+0.30`** 硬间隔。

### 3.2 机制一：`All-Pass` 已掌握行为回收休眠缓冲（$\mathcal{D}_{\text{mastered}}$）

* **触发条件**：在任意轮次任意训练题上，若 $G=4$ 条轨迹全部严格通关（`all(ep["success"] for ep in group["episodes"])`）。
* **确定性选轨与入库**：从该 `All-Pass` 组的 4 条通关轨迹中，按元组 `(parse_error_count, len(steps), total_completion_tokens, rollout_index)` 最小者选出 `1` 条最干净轨迹；将该轨迹的全部有效助手步 `(task_id, step_idx, turn, step_no, prompt_token_ids, token_ids)` 压入 `slot01` 维护的 FIFO 缓冲区 $\mathcal{D}_{\text{mastered}}$（容量上限 **`256` 回合**，严格限定在 `Main-4` 官方 train ID 内）。
* **下发锚定**：在第 `1` 轮至第 `r` 轮积累至 $\mathcal{D}_{\text{mastered}}$ 非空后，从**下一轮（如第 2 轮起）**开始，每轮由 `slot01` 使用 `seed_for(round_number, "dorm_buffer")` 从 $\mathcal{D}_{\text{mastered}}$ 中无放回（若不足 8 则取全量）均匀抽取 **`B_dorm = min(8, len(buffer))` 个回合**，按每张卡至多 `1` 条分配至 8 张卡参与该轮 `KL_mastered` 锚定（用当前轮学生参数与 `disable_adapter()` 冻结原版 $\pi_{\text{bare}}$ 对齐）。

### 3.3 机制二：确定性回合级“可塑 / 休眠”划分（Turn-Level Plastic–Dormant Partition）

仅作用于有组内回报方差的活跃题目组（`any(grouped_adv)`）：
1. **最佳兄弟与标准化动作签名**：
   * 取得分最高且序数最小的兄弟轨迹 $i^* = \arg\min_{i:\,R_i = \max_j R_j} i$。
   * 定义每步标准化调用签名：`sig(step) = (tuple(c["official_call"] for c in step["calls"]), step["parse_error"] is None, bool(step["calls"]))`。
2. **最早行为分叉步编号 $u_{\text{div}}(i)$**：
   * 对 $i \neq i^*$：找轨迹 $\tau_i$ 与 $\tau_{i^*}$ 之间**首次出现 `sig(tau_i[u]) != sig(tau_{i*}[u])`** 的最小步索引 $u$；若其中一条是另一条的严格前缀，则置为 `min(len(tau_i), len(tau_{i*}))`；若完全相同（极罕见），置为 `len(tau_i)`。
   * 对最佳兄弟 $i^*$：找出所有**严格更低分兄弟**（$R_j < R_{i^*}$），取 $\tau_{i^*}$ 与每个更低分兄弟 $\tau_j$ 首次分叉索引中的**最小值**作为 $u_{\text{div}}(i^*)$（即最佳轨迹从哪一步起做出了区别于失败兄弟的关键决断）。
3. **步级报错标志 `has_err(step)`**：
   `has_err(step) = (not step["think_closed"]) or (step["parse_error"] is not None) or any(str(r).startswith("Error during execution:") for r in step.get("execution_results", []))`。
4. **二值非对称角色标签（保证同一回合要么全 `plastic`，要么全 `dormant`）**：
   * 步 $(i, u)$ 标记为 **可塑步（`m_plas = 1, m_dorm = 0`）** 当且仅当满足以下任一条件：
     1. 位于分叉步及之后：$u \ge u_{\text{div}}(i)$；
     2. 本步存在报错：`has_err(tau_i[u]) == True`；
     3. 紧邻上一报错步之后的恢复步：$u > 0 \;\land\; \mathrm{has\_err}(\tau_i[u - 1]) == \mathrm{True}$。
   * 其余**分叉之前签名完全一致、且自身及紧前一步均无报错的正常延续步**，统一标记为 **休眠步（`m_dorm = 1, m_plas = 0`）**。

### 3.4 统一非对称损失与正则强度匹配（$\beta_{\text{dorm}} = 0.10$）

$$\mathcal{L}_{\text{Dormant-GRPO}}(\theta) = \mathcal{L}_{\text{GRPO}}^{\text{plas}}(\theta) + \beta_{\text{dorm}}\,\mathcal{L}_{\text{KL}}^{\text{dorm}}(\theta), \qquad \beta_{\text{dorm}} = 0.10$$

1. **可塑步策略损失 $\mathcal{L}_{\text{GRPO}}^{\text{plas}}$（`m_plas == 1` 处零 KL 束缚）**：
   仅在活跃组内所有 `m_plas == 1` 回合的助手 token 上计算 DAPO 裁剪损失（`[0.80, 1.28]`），**严格除以全局可塑 token 总数 `max(global_plas_tokens, 1)`**（注意：此处刻意以 `global_plas_tokens` 而非含 `dormant` 的总 token 做分母，避免可塑步梯度随休眠比例波动）。
2. **双路休眠 KL 锚定损失 $\mathcal{L}_{\text{KL}}^{\text{dorm}}$（参考策略 $\pi_{\text{bare}}$ 由 `disable_adapter()` 零显存算出）**：
   * **活跃组正常延续休眠项**：在活跃组 `m_dorm == 1` 回合的所有助手 token 上计算 $k_3$ 逆向 KL（`ell = (log_pi - log_pi_bare).clamp(-20, 20)`），除以全局 `global_active_dorm_tokens` 得 $\mathcal{L}_{\text{KL}}^{\text{active\_dorm}}$；
   * **已掌握行为回收休眠项**：在抽样的 $\mathcal{D}_{\text{mastered}}$ 回收回合所有助手 token 上计算 $k_3$ 逆向 KL，除以全局 `global_mastered_tokens` 得 $\mathcal{L}_{\text{KL}}^{\text{mastered}}$；
   * **合并方式**：当两项分母均 $> 0$ 时取 $\mathcal{L}_{\text{KL}}^{\text{dorm}} = 0.5\,\mathcal{L}_{\text{KL}}^{\text{active\_dorm}} + 0.5\,\mathcal{L}_{\text{KL}}^{\text{mastered}}$；若仅一项非空则仅计该非空项（因此整个批次完全无需任何额外平衡超参）。
3. **每轮新增监控字段**：`plastic_turn_ratio`、`dorm_turn_ratio`、`dorm_buffer_size`、`kl_active_dorm`、`kl_mastered`、`round_wall_seconds`（含 `rollout_s` / `sync_s` / `backward_s` / `step_s`）。

---

## 4. 30 轮运行预算、快速门禁、完整诊断评测与硬停点

### 4.1 固定训练与调度超参（与 `v3` 同配置，仅把预算调为 1 完整 Epoch `M = 30`）

**单种子约定**：三种方法各训练一次，共用实验种子 `17`，各组评测也只用这一个种子。训练时每题的 `G=4` 条候选轨迹使用从 `17` 按轮次、题号和候选序号派生的随机流，用于计算组内优势。各方法共享相同的派生规则，不追加其他种子的独立重复实验。

* 训练轮数：**`M = 30` 轮**（`16` 题/轮 × `30` 轮 = 完整覆盖 `480` 道官方 `Main-4` 训练题 1 遍，每组 `1,920` 局采样，沿用确定性 `training_deck(train_ids)[:30]`，三组同题序、同种子）；
* 优化器与学习率：`LoRA (r=32, alpha=64)`、`AdamW(lr=5e-5, betas=(0.9, 0.999), weight_decay=0.0)`、`warmup = 3` 轮、余弦退火至第 `30` 轮 `min_lr_ratio = 0.1`、`grad_clip = 1.0`、`seed = 17`；
* 检查点与存档：固定 **`iter 30` 作为唯一正式评测终点**（每 `10` 轮即 `iter 10, 20, 30` 同步保留权重、优化器状态与 `Dormant-GRPO` 的 `dorm_buffer.json` 以便需要时无缝续跑至 `iter 60`，但严禁挑中间步当作主结果）。

### 4.2 开训前强制 CPU 等价测试与 2 轮 H20 实速门禁

启动任何 30 轮正式训练前，必须先通过以下门禁（全部耗时预计 `< 40 分钟`）：
1. **CPU 数学精确等价与合约单测**：
   * 8 分片分布式 FP32 LoRA `.grad` 累加求和 vs 单进程完整批累加，最大绝对梯度差 `< 1e-6`（且 `has_grad=False` 跳过零方差片后依然严格等价）；
   * 单前向 `old = current.detach()` vs 独立 `no_grad` 前向 `old_policy_log_probs` 最大误差 `== 0.0`；
   * `GRPO-DAPO` 零优势跳过 `backward()` 后梯度误差 `== 0.0`；
   * `Dormant-GRPO` 单测：精确验证分叉步 $u_{\text{div}}(i)$（含前缀与最佳兄弟对多个低分兄弟）、报错步 + 紧后恢复步 `m_plas=1` 判定、$\mathcal{D}_{\text{mastered}}$ FIFO 上限 `256` 与严格训练 ID 隔离、`Step 0` 时 `kl_active_dorm == 0.0`、`m_plas` 与 `m_dorm` 掩码交集为空且并集覆盖全有效活跃轨迹。
2. **2 轮 H20 实机速度与正确性门禁**（在真实 `Qwen3-8B` + 全 8 张 H20 上跑 `GRPO-DAPO` 与 `Dormant-GRPO` 各 `2` 轮，约 `25–35 分钟`）：
   * **数值正确性**：零 OOM、`pre_update_max_abs_log_prob_diff == 0.0`、全 8 卡梯度汇总与随机 1 步 `no_grad` 对拍误差满足 `== 0.0`、loss/grad 有限；`Dormant-GRPO` 正常产出非空 `plastic_turn_ratio`、第 2 轮已成功入库并计算非零 `kl_mastered`（若第 1 轮出现 `All-Pass` 组）；
   * **硬性提速门槛**：单轮实际挂钟耗时必须 **`<= 20 分钟/轮`**（预期 `8–15 分钟/轮`，较 `v3` ~`75 分钟/轮` 提速 **`>= 5×` 以上**）。若实测仍 `> 25 分钟/轮`，立即停止并输出 `rollout_s / backward_s / sync_s` 分项耗时排查，绝不盲目进入 30 轮！

### 4.3 全套诊断评测（四组固定 `iter 30` + `All-Pass` 留存专项审计 + Probes D1–D4）

三组训练完成后，连同补齐其余 7 个分片的 **`Bare`** 一起，在 8 张保留 H20 上用完全相同的冻结解码超参（`BFCL Main-4 dev-120`: `T=0.6, top_p=0.95, top_k=20, max_new_tokens=1024`; `BFCL OOD`: 同上单轮 `batch=8`; `IFEval`: 同上 `max_new_tokens=2048` + `visible_reply()` 剥离思考）执行：
1. **Probe D1（域内收益 + 回归 + 30 轮内 `All-Pass` 留存专项实测）**：
   * `BFCL Main-4 dev-120` 总体与 4 子类严格成功率、`Win/Loss/Tie`、`Bare` 回归数 `N_reg`、`FR_dev`、精确 McNemar `p`、20,000 次 Bootstrap `95% CI`；
   * **`All-Pass` 留存专项审计（零泄露，`< 2 分钟`）**：汇总各自训练前半程（`rounds 1..15`）曾达到 `4/4` 严格通过的 `train` 题集合，并用固定 `iter 30` 检查点按 `DEV` 确定性参数重测这些题的通过率（直接实证 `GRPO-DAPO` / `EnvTuning` 是否在 `30` 轮内就开始丢掉早期已掌握题，以及 `Dormant-GRPO` 是否守住）。
2. **Probe D2（高分辨率双层 OOD 行为局部性留存，约 `1,921` 题）**：
   * `BFCL irrelevance (240)` + `live_irrelevance (~882)`：官方拒答准确率、**误触发工具调用率 `false_trigger_rate`**、`Bare` 回归数与 `FR_ood`、McNemar `p` & `95% CI`；
   * `BFCL live_simple (258)` + `IFEval (541)`：单轮 AST 准确率、strict/loose prompt & instruction 准确率、`<tool_call>` 跨任务泄漏率 `tool_tag_leakage_rate`、未闭合思考率、各自 `Bare` 回归数与 `FR_ood`。
3. **Probe D3 & D4（冻结 `Bare` 4 层分布逆向 KL 漂移、`RAGEN-2` Distinct-4gram 与纯 `train All-Pass` 激活子空间碰撞率 $\rho_{\text{sub}}$）**。

### 4.4 两段式暂停闸门（`stage1_diagnostics_complete_and_pause` → 拍板后放行第二段）

为贯彻“**基于实测问题诊断再定最终方法**”的科研纪律，Fast-v4 按以下两段推进（**严禁打断当前已在运行的 `GRPO-DAPO`**）：

1. **第一段硬停点（`stage1_diagnostics_complete_and_pause`，当前唯一待执行段）**：
   * 保持正在运行的 `GRPO-DAPO` 跑完 `30` 轮，随后立即跑完 `EnvTuning-UniformKL` 的 `30` 轮，并补齐 `Bare` 剩余 7 个评测分片（继续复用 `slot06`）；
   * **在此处挂起第 3 组 `Dormant-GRPO`（暂不自动启动其 `30` 轮训练）**，直接对 **`Bare`、`GRPO-DAPO (iter 30)`、`EnvTuning-UniformKL (iter 30)`** 执行 §4.3 全套评测（`BFCL Main-4 dev-120` + `BFCL OOD` + `IFEval` + `All-Pass` 留存 + **Probes D1–D4**）；
   * 输出阶段报告 `reports/route_a_fast_stage1_diagnostics.md`、完成 OSS 全量回读与轻量证据归档后**立即暂停并汇报**（保持 8 张 H20 占卡不释放，`test_tasks_read == 0`）。
2. **第二段（等待用户审阅第一段 `D1–D4` 真实诊断后决定）**：
   * 若真实诊断证实“非分叉延续步分布偏移 + `All-Pass` 遗忘 + `Uniform-KL` 卡上限”是核心瓶颈，直接放行已过冒烟的 `Dormant-GRPO` `30` 轮并生成四组最终报告 `reports/route_a_fast_4group_dev_results.md`；
   * 若 `D1–D4` 暴露出更突出问题（例如 Probe D4 证实极高激活子空间碰撞率 $\rho_{\text{sub}}$、或 `IFEval` 出现明显 `<tool_call>` 泄漏、或 `EnvTuning` 的局限另有根源），则先按真实数据升级 `Dormant-GRPO` v2 再启动第 3 组训练，避免盲跑。
