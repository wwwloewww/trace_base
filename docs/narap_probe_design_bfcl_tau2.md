# NARAP（零偏移空槽残差注意力补丁）3 小时极速止损探针设计文档

> **状态**：探针设计定稿（待 CPU/H20 契约验收与 2 模型 R1 快速实测）<br>
> **适用基座与基准**：`Qwen3-14B Thinking` · `BFCL-V4 dev-120` & `τ²-Bench dev-30`<br>
> **硬边界声明**：零新增训练环境采样（直接复用已冻结 `v2` 训练池）；零付费 API；严禁修改既有 `v1`/`v2` 代码、检查点、清单或 Jindo 命名空间；严格封存独立测试集（`BFCL test-200`、`τ² test-60`、`manifests/retail_independent_test_v1.json`），任何情况下禁止读取或触碰。<br>
> **关联基线与复盘**：[locality_v2_phase1_dev_results.md](../reports/locality_v2_phase1_dev_results.md) · [locality_v2_redesign_bfcl_tau2.md](locality_v2_redesign_bfcl_tau2.md)

---

## 1. 物理诊断：为什么前缀 KV（`G2`）与外部门控（`G3 / G4`）仍存在结构天花板

从 [Locality v2 Phase 1 报告](../reports/locality_v2_phase1_dev_results.md) 的受控消融（`G0–G4`）已明确分离出“损失函数成功”与“载体设计局限”：

* **已验证有效的部分（`v2-Loss`）**：[verified_locality_loss.py](../src/dormant_kv/verified_locality_loss.py) 的“双段独立均值验证正锚 + 裸模型锚定分叉对比边界 + 1:1 等量纲轨内休眠”在两项基准上均取得全场最高点估计（`BFCL G2`: `33/120 = 27.50%`，仅 `6` 题 Bare 回归；`τ² G1`: `8/30 = 26.67%`，`4W/1L` 仅 `1` 题 Bare 回归），且全 12 个模型 `chosen_reward_dec` 净增幅全部严格为正。
* **已证伪的载体改动（`G3 / G4`）**：
  1. 冻结底层 `0..19` 层（`G2 → G3`）在长上下文工具任务上造成致命坍塌，BFCL 从 `33/120` 跌至 `22/120`（`3W/14L`，`-9.17 pp`，95% CI `[-15.83, -2.50]`），`chosen_reward_dec` 净增幅腰斩；
  2. [gated_residual_kv.py](../src/dormant_kv/gated_residual_kv.py) 中的 `StateGatedResidualKV (G4)` 继承 `G3` 的底层冻结硬伤，又在 `10,240` 维提示末隐状态上外挂约 `33 万` 参数的 MLP 门控，在 `24–91` 条小样本上严重过拟合/欠更新（`τ² G4-M¹` 跌至 `2/30`），且无法在生成中途逐 token 开关。
* **传统前置 32 槽前缀 KV（`Cartridges` / `G2`）的三大物理死穴**：
  1. **伪零点与 RoPE 位置偏移**：硬拼 32 个中性槽会把真实上下文整体右移 `+32` 个 RoPE 位置并改变起始汇点，`Δ=0` 不等于无前缀真 `Bare`（`τ²` 上第 0 步 `chosen_reward_dec` 已出现 `-0.00324904` 偏移）。
  2. **$O(1/L)$ 长上下文稀释与相位失配**：在 `7K–77K` 上下文中，位置 `0..31` 的前缀键需与上万真实上下文键争夺同一 softmax 分母，并承受跨度高达 `77K` 的 RoPE 旋转相位差。
  3. **破坏 FlashAttention-2 与跨轮竞争**：显式前缀掩码迫使 H20 在推理时退出原生 FlashAttention-2，回退到 `EFFICIENT_ATTENTION` + 显式 `repeat_kv`；多轮拼接新槽还会与旧槽争夺 softmax 权重。

---

## 2. NARAP 数学规格与三大形式化性质

**NARAP（Null-Anchored Residual Attention Patching，零偏移空槽残差注意力补丁）** 不往上下文前面拼接任何 token，不改动任何 RoPE 位置，也不破坏原生 FlashAttention-2，而是在全部 $L$ 层（`0..39`）并行读取 **Pre-RoPE 归一化 Query**，通过可学习“空槽阈值 $\tau$”实现逐 token 条件激活与严格零偏移残差输出。

### 2.1 全层 Pre-RoPE Query-Key 匹配与空槽软门控（以 `Qwen3-14B` 为例）

记总层数 $L=40$，查询头数 $H_q=40$，KV 头数 $H_{\text{kv}}=8$（GQA 分组映射 $g(h) = \lfloor h / (H_q / H_{\text{kv}}) \rfloor = \lfloor h / 5 \rfloor$），头维度 $D=128$，补丁槽数 $S=32$。第 $r$ 轮补丁在每层 $\ell \in \{0,\dots,L-1\}$ 维护 3 组原生 FP32 参数：
* 无位置编码（NoPE）键库：$K^{(r)}_\ell \in \mathbb{R}^{H_{\text{kv}} \times S \times D}$
* 残差值库：$\Delta V^{(r)}_\ell \in \mathbb{R}^{H_{\text{kv}} \times S \times D}$
* 每组头独立“零值空槽”阈值标量：$\tau^{(r)}_\ell \in \mathbb{R}^{H_{\text{kv}}}$

在任意序列步 $t \in \{1,\dots,T\}$：

1. **提取 Pre-RoPE 归一化 Query**（避免任何 RoPE 位置相位衰减）：
   直接挂钩捕获每层 `self_attn.q_norm` 输出的 $q^{\text{pre}}_{\ell,h}(t) \in \mathbb{R}^D$（对于无 `q_norm` 的骨干网络，则对重塑为 `[B, T, H_q, D]` 的 `q_proj` 输出执行逐头 RMSNorm 作为统一后备）。在 FP32 下按 $D$ 维做 $L_2$ 单位化（$\epsilon = 10^{-6}$）：
   $$\bar{q}_{\ell,h}(t) = \frac{q^{\text{pre}}_{\ell,h}(t)}{\max(\|q^{\text{pre}}_{\ell,h}(t)\|_2,\; 10^{-6})}, \qquad \bar{k}^{(r)}_{\ell,g,j} = \frac{k^{(r)}_{\ell,g,j}}{\max(\|k^{(r)}_{\ell,g,j}\|_2,\; 10^{-6})}$$

2. **尺度固定余弦对数分数（严格长度无关，锐度 $\kappa = \sqrt{D}$）**：
   $$z^{(r)}_{\ell,h,j}(t) = \sqrt{D}\;\bar{q}_{\ell,h}(t)^\top \bar{k}^{(r)}_{\ell,g(h),j}, \qquad j \in \{1,\dots,S\}$$

3. **空槽锚定 Softmax（Null-Anchored Softmax）**：
   将 $\tau^{(r)}_{\ell,g(h)}$ 作为虚拟第 $(S+1)$ 个“零值空槽”对数分数拼接后在 FP32 执行数值稳定 `softmax`：
   $$w^{(r)}_{\ell,h,j}(t) = \frac{\exp\!\big(z^{(r)}_{\ell,h,j}(t)\big)}{\exp\!\big(\tau^{(r)}_{\ell,g(h)}\big) + \sum_{m=1}^{S}\exp\!\big(z^{(r)}_{\ell,h,m}(t)\big)}, \qquad p^{(r)}_{\text{null},\ell,h}(t) = \frac{\exp\!\big(\tau^{(r)}_{\ell,g(h)}\big)}{\exp\!\big(\tau^{(r)}_{\ell,g(h)}\big) + \sum_{m=1}^{S}\exp\!\big(z^{(r)}_{\ell,h,m}(t)\big)}$$
   定义激活质量 $p^{(r)}_{\text{active},\ell,h}(t) = 1 - p^{(r)}_{\text{null},\ell,h}(t) = \sum_{j=1}^{S} w^{(r)}_{\ell,h,j}(t) \in (0, 1)$。

4. **逐比特零保持残差输出注入（在 `self_attn.o_proj` 输入前相加）**：
   $$\Delta o^{(r)}_{\ell,h}(t) = \sum_{j=1}^{S} w^{(r)}_{\ell,h,j}(t)\,\Delta v^{(r)}_{\ell,g(h),j}, \qquad o^{\text{in}}_{\ell}(t) = \mathrm{ZeroPreservingAdd}\!\Big(o^{\text{attn}}_{\ell}(t),\; \sum_{r=1}^{R} \Delta o^{(r)}_{\ell}(t)\Big)$$
   其中 $o^{\text{attn}}_{\ell}$ 为原生 FlashAttention-2 未修改的输出，`_ZeroPreservingAdd` 继承自 `_FrozenResidualSum` 同等语义：前向通过 `torch.where(delta_o == 0, attn_output, (attn_output + delta_o.to(attn_output.dtype)))` 精确保留 IEEE 零比特（不把 `-0.0` 写成 `+0.0`），反向直接将梯度无损回传至 `delta_o.dtype`（FP32）。

* **单轮参数量**：在 `Qwen3-14B` 上为 $40 \times 8 \times 32 \times 128 \times 2 + 40 \times 8 = 2,621,760$ 个 FP32 标量，与全层 32 槽静态 KV 同量级，约为 LoRA（`r=16`）的 $1/24.5$；且完全不占用运行时 KV 显存。

### 2.2 三大形式化局部性性质

1. **严格无前缀真零点与上下文长度不变性**：当 $\Delta V = 0$ 时，`_ZeroPreservingAdd` 保证模型与**完全无前缀、无包装的真 `Bare`** 逐比特等价（`max_abs_logit_diff == 0.0`），`step0_chosen_reward_dec` 精确恒等于 `0.0`；同时 $w_{\ell,h,j}(t)$ 的分母仅含 $\exp(\tau)$ 与 $S=32$ 个 NoPE 槽，对 `1K` 与 `128K` 上下文严格同强度、零 $O(1/L)$ 稀释。
2. **指数级空槽局部性上界**：在任意正常非触发状态 $t$，只要各槽与当前 Query 的最大余弦打分低于空槽阈值 $\delta$ 裕度（即 $\max_{j} z_{\ell,h,j}(t) \le \tau_{\ell,g(h)} - \delta$），即可证明残差扰动范数满足严格指数上界：
   $$\|\Delta o_{\ell,h}(t)\|_2 \le S\,e^{-\delta}\,\max_{j}\|\Delta v_{\ell,g(h),j}\|_2$$
3. **跨轮线性无竞争组合与零误差逐比特回滚**：多轮迭代时冻结 `r1_patch`，挂载独立 `r2_patch`，各轮拥有独立 $\tau^{(r)}$ 与归一化分母，互不抢占 softmax 权重；卸载 `r2_patch` 即与独立 `M¹` **逐比特 0 例外一致**。

### 2.3 纯训练集 Query 锚定球面初始化（`seed=17`，零 dev/test 接触）

为避免高维随机键在 `24–91` 条小样本、18–46 步短预算下盲目冷启动搜索，初始化阶段对**冻结 R1 train 池**执行一次无梯度前向提取：
1. 对 `wake_r1` 每条样本，在每个 `(layer, kv_head)` 上提取 2 个经 GQA 组内平均后的单位化 Pre-RoPE Query 向量：
   * (a) 决策预测位置（`prompt_len - 1 + k`，对应 $k \in I_{\text{dec}}(y^+)$）的平均单位化 Query；
   * (b) `</think>` 收尾边界前最后 $\min(8, |I_{\text{think}}(y^+)|)$ 个位置（`prompt_len - 1 + k`）的平均单位化 Query。
   * 由此得到 `BFCL: 91 × 2 = 182` 个、`τ²: 24 × 2 = 48` 个唤醒锚点向量（均严格 $\ge S=32$）。
2. 对上述向量集运行确定性最远点采样 + 10 轮球面 K-Means（`seed=17`），初始化每层每头的 32 个单位键 $K^{(1)}_{\ell,g}$。
3. 残差值参数严格全零初始化：$\Delta V^{(1)} = 0$（FP32）。
4. 利用 `dorm_r1` 决策预测位置（$I_{\text{dec}}(y^{\text{dorm}})$）的归一化 Query 校准空槽初始阈值：计算各样本 $\mathrm{logsumexp}_j(\sqrt{D}\,\bar{q}_{\text{dorm}}^\top \bar{k}_j)$ 的中位数 $L_{\text{dorm}}(\ell, g)$，并设为：
   $$\tau^{(1)}_{\ell,g} = L_{\text{dorm}}(\ell, g) + \ln 3.0$$
   使初始正常步上的平均静默概率恰好满足 $p_{\text{null}} \approx 0.75$、$p_{\text{active}} \approx 0.25$ —— 既确立“默认偏向休眠”的先验，又保留约 $0.25$ 的非饱和梯度通路避免早期训练饿死。

---

## 3. 训练目标、Hook 契约与梯度检查点安全规范

### 3.1 探针损失函数（完全复用 `v2-Loss` + 单侧温和空槽静默正则）

直接复用 [verified_locality_loss.py](../src/dormant_kv/verified_locality_loss.py) 的三项核心损失，并仅增加一项**纯单侧**的正常步空槽静默正则：

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{pos}}(\mathcal{W}) + \lambda_{\text{margin}}\,m_i\,\mathcal{L}_{\text{margin}}(\mathcal{W}) + \lambda_{\text{dorm}}\,\mathcal{L}_{\text{dorm}}(\mathcal{N}^+) + \lambda_{\text{null}}\,\mathcal{L}_{\text{null}}(\mathcal{N}^+)$$

其中固定系数：$\eta = 0.5$，$\alpha_{\text{think}} = 0.15$，$\beta = 0.20$，$\lambda_{\text{margin}} = 0.5$，$\lambda_{\text{dorm}} = 1.0$，$\lambda_{\text{null}} = 0.05$；单侧空槽静默项**仅在 `dorm` 样本的决策预测位置**上计算：

$$\mathcal{L}_{\text{null}}(\mathcal{N}^+) = \frac{1}{L\,H_q\,|I_{\text{dec}}(y^{\text{dorm}})|}\sum_{\ell=0}^{L-1}\sum_{h=0}^{H_q-1}\sum_{t \in I_{\text{dec}}(y^{\text{dorm}})} \big(1 - p_{\text{null},\ell,h}(t)\big)^2$$

* **关键纪律**：**刻意取消任何强制 `wake` 门控必须打开的监督项**（不使用类似 `G4` 的 `(1 - p_active)^2`）。让任务损失（$\mathcal{L}_{\text{pos}} + 0.5\mathcal{L}_{\text{margin}}$）自主决定在唤醒状态打开哪些层和哪些头，而休眠侧同时通过输出分布锚定（$\mathcal{L}_{\text{dorm}}$）和权重阈值静默（$\mathcal{L}_{\text{null}}$）守住行为局部性。

### 3.2 梯度检查点安全的 Hook 实现契约（`src/dormant_kv/narap.py`）

结合本地 `.venv` 中 `Qwen3Attention.forward` 源码实测结构（`q_norm` 输出直接先于 `apply_rotary_pos_emb`，`o_proj` 直接接收 `[B, T, H_q * D]` 形状的 `attn_output`）：
1. **双钩子协同与异常安全清理**：
   * 在每层 `self_attn.q_norm` 注册 forward hook：保存当前层 Pre-RoPE Query `q_pre` 到临时字典 `self._layer_q[l]`；
   * 在每层 `self_attn.o_proj` 注册 forward pre-hook：取出并立即弹出 `self._layer_q.pop(l)`，计算当前层所有激活补丁之和 $\Delta o_\ell$，返回 `(_ZeroPreservingAdd.apply(attn_output, delta_o),)`；
   * 外层模型前向结束或异常时通过 `try/finally` 清空残余缓存，杜绝显存引用泄漏。
2. **Gradient Checkpointing（`use_reentrant=False`）下的 `L_null` 正确性**：
   * 在冻结骨干上启用 `backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})`（禁止 `use_reentrant=True`，因第 0 层输入来自无梯度的冻结嵌入层）。
   * 由于非重入检查点在常规前向阶段处于内部 `no_grad` 上下文，**绝对禁止在 Hook 内缓存带计算图的 `p_null` 张量直接求导**！
   * 正确契约：在 `dorm` 前向传参时设定 `adapter.capture_dorm_positions = dec_pred_indices`（仅决策预测位点，通常仅 `10–80` 个 token）。`q_norm` Hook 仅以 `q_pre[:, dec_pred_indices].detach()` 截取极轻量副本（即使在 `77K` 长上下文下总显存占用 `< 20 MB`）。待整模型 `completion_logits` 返回至检查点外正常 autograd 环境后，调用 `adapter.compute_null_quietness_loss()` 直接用缓存的 `q_pre_dec` 与当前可训练 `(keys, null_threshold)` 精确重算 $\mathcal{L}_{\text{null}}$ 并立即释放缓存，从而 100% 保证所有 `0..39` 层的 `keys` 与 `null_threshold` 都获得完整精确梯度。
3. **推理与评测路径**：
   * 设置 `carrier_type = 'attention_patch'`（绝不走 `kv_prefix` 分支）；
   * 生成端沿用标准无前缀 `model.generate(...)` 路径，**100% 保持原生 FlashAttention-2 启用**（无前缀槽、无 `EFFICIENT_ATTENTION` 回退、无 `repeat_kv` 覆盖、无 RoPE 位置偏移）。
   * 推理时对每步 `student` 回合顺便累计轻量在线诊断（零额外前向成本）：`prefill_active_mass`、`decode_active_mass`、`layer_active_mass_40`（40 个浮点均值）、`mean_delta_o_ratio`（$\|\Delta o\|_2 / (\|o^{\text{attn}}\|_2 + 10^{-6})$），并依据仅由冻结 R1 train 决策 Query 均值建立的余弦代理标签记录 `wake_like` 与 `dorm_like` 状态的活跃质量分离度。

### 3.3 探针固定超参（严格禁止 dev 调参）

* 优化器：`AdamW(weight_decay=0.0)`，梯度范数裁剪 `1.0`，余弦退火 `min_lr_ratio = 0.1`，随机种子 `seed = 17`；
* 分组学习率：`delta_values` 与 `keys` 使用 `lr = 1e-3`（与全层 KV `G2` 完全一致）；`null_threshold` 使用 `lr = 1e-2`（标量对数阈值放大 `10×` 以保证 18–46 步充分调校）；
* 严格对齐 [modern_train_v2.py](../scripts/modern_train_v2.py) 冻结 `v2` 数据池与调度：
  * **BFCL-V4**：池清单 SHA `7d2d2b8b1caf3bb5d6e588c9b72633ec8fe1d3481e04bb93f2ef042ee2d14c09`（`91W + 91D`），`2 epochs / 46 updates`，`warmup = 4`，逻辑批次 `4 wake + 4 dorm`；
  * **τ²-Bench**：池清单 SHA `6122c72f818a12b09c7a0930d60221b29c354a36fdd02cf8733035a9d522d7a9`（`24W + 24D`），`3 epochs / 18 updates`，`warmup = 3`，逻辑批次 `4 wake + 4 dorm`。

---

## 4. 新增模块清单、强制验收契约、运行范围与止损门槛

### 4.1 物理隔离的新增文件与存储命名空间

所有代码与产物严格新建，绝不改动或覆盖原有 `v1` / `v2` 资产：
* **源码与测试**：
  * `src/dormant_kv/narap.py`
  * `scripts/modern_train_narap_probe.py`
  * `scripts/modern_eval_narap_probe_bfcl.py`（按原 BFCL task→slot 配对跑 `dev-120`，结构参考 [modern_eval_locality_v2_bfcl.py](../scripts/modern_eval_locality_v2_bfcl.py)）
  * `scripts/modern_eval_narap_probe_tau2.py`（复用固定 `v1` 独立子进程 CUDA worker 包装方式跑 `dev-30`，参考 [modern_locality_v2_tau2_worker.py](../scripts/modern_locality_v2_tau2_worker.py)）
  * `scripts/modern_report_narap_probe.py`
  * `tests/test_narap.py`
* **Jindo / OSS 与轻量证据目录**：
  * `/project-storage/bfcl-narap-probe`
  * `/project-storage/tau2-narap-probe`
  * `evidence/bfcl_v4_mt/narap_probe/`、`evidence/tau2_local_sim/narap_probe/`、`reports/narap_probe_dev_results.md`

### 4.2 开训前强制 CPU + H20 14B 双重契约验收

在启动正式 R1 训练前，必须全部通过以下 **5 项自动化检查**（任何 1 项失败直接中止排查）：
1. **严格无前缀零初始化逐比特等价**：$\Delta V = 0$ 时，`use_cache=False` 与 `use_cache=True`（Prefill + 多步 Decode）相对**完全无挂载原版 `Bare`**，最大绝对 logit 差 `== 0.0`；
2. **随机非零补丁下的训练-推理数值一致**：随机非零 `(K, ΔV, τ)` 下，`use_cache=False` 全序列前向与 `Prefill + 逐 token Decode` 对应位置 logits 在 BF16 容差内一致；
3. **Gradient Checkpointing 全层梯度通畅（含第 0 层）**：在 `use_reentrant=False` 下，第 1 步仅更新 $\Delta V$ 即全部 40 层均获有限非零梯度；第 2 步更新后所有 40 层（含 `layer 0`）的 `keys`、`delta_values` 与 `null_threshold` 均获有限非零梯度，且钩子临时字典在前向后精确清空为 `0`；
4. **二轮补丁卸载逐比特回滚**：构造 `M¹ + r2_patch`，卸载 `r2_patch` 后缓存与输出相对独立 `M¹` 差异元素数 `== 0`；
5. **H20 14B 实机原生 FlashAttention-2 核验**：实机确认 `Qwen3-14B Thinking` 在开启 FlashAttention-2、零前缀、零 `EFFICIENT_ATTENTION` 回退下完成 Step 0 零差核验（`max_abs_logit_diff == 0.0`）与 1 步反向无报错。

### 4.3 3 小时运行范围与硬止损门控（Dev Complete & Pause）

* **本轮执行范围（极简快筛）**：只训练 **`2` 个 R1 模型**（`bfcl-NARAP-r1` 与 `tau2-NARAP-r1`，2 卡并行训练；完成后调用全 8 张保留 H20 跑齐 `BFCL dev-120` + `τ² dev-30`）；**暂不跑** R2、`NARAP-Unanchored` 或任何新基准；全部历史基线（`Bare / Playbook / Offline SFT / 1.0 DF-KV / G1 / G2 / G4`）直接只读复用已归档成绩，严禁重新采样。
* **预注册探针判定门槛（停在 dev 汇报，严禁越权继续）**：
  * **晋升为主架构条件（PASS）**：`NARAP` 作为单一统一载体在 **两项基准上同时严格超越 `Bare`**（`BFCL > 27/120` 且 `τ² > 5/30`），其中至少一项追平或刷新历史最优（`BFCL >= 33/120` 或 `τ² >= 8/30`）、另一项保持稳健正收益（`BFCL >= 30/120` 或 `τ² >= 7/30`），对 `Bare` 已过题回归数控制在低位（`BFCL <= 8`、`τ² <= 2`），且训练满足 `step0_chosen_reward_dec == 0.0` 与 `final chosen_reward_dec > 0`。
  * **未达标或分化处理**：同样在 dev 节点整齐收口、保持 8 张 H20 占用与全部分封测试集绝不触碰，完整出具含 `chosen_reward_dec`、`layer_active_mass_40`、`mean_delta_o_ratio`、与 `Bare / G2 / G1` 逐题配对 `W/L/T` 的诊断报告（`reports/narap_probe_dev_results.md`），交由用户拍板后续是“推广 `NARAP` 全消融+盲测”还是“切向 `v2-Loss + AppWorld` 机制路线”。
