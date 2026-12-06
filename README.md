# TRACE Base · Agent 能力缺失诊断与自迭代

## 公共底座升级：Qwen3 / Llama-3.1 / Qwen2.5

原生KV、Residual KV与LoRA已支持三种模型家族，四领域中性chat及在线生成修复统一到公共接口。指定工作区测试95项、独立提交快照93项、兼容测试21项全部通过；未启动新训练或评测，历史实验结果不改写。

[接口、使用示例与验收记录](docs/multimodel_kv_base.md) · [接手文档](docs/HANDOFF.md)

## 最新结果：WebShop W2-b 完成并暂停（2026-12-06）

**完整假说未获支持：在线组恢复了部分购买和均分，三组均分仍低于Bare；本轮预设8项比较经Holm校正均未显著。**

GapDormant KV：成功9/100、均分0.203467，购买27局（W2为12），精准率33.33%。未达到严格成功与均分同时超过Bare及对应W2的全部点估计目标。未达到两项指标对两类对照均显著的完整要求。

GapDormant LoRA：成功14/100、均分0.245095，购买34局（W2为24），精准率41.18%。未达到严格成功与均分同时超过Bare及对应W2的全部点估计目标。未达到两项指标对两类对照均显著的完整要求。

GapOffline SFT LoRA：成功10/100、均分0.161324，购买20局（W2为23），精准率50.00%。未达到严格成功与均分同时超过Bare及对应W2的全部点估计目标。未达到两项指标对两类对照均显著的完整要求。

| 组别 | 严格成功 /100 | 成功率95%CI（%） | 平均score | 平均score 95%CI | 购买局数 | 下单精准率 |
| --- | --- | --- | --- | --- | --- | --- |
| Bare（W1） | 5 | [1.00, 10.00] | 0.250726 | [0.1829, 0.3204] | 45 | 11.11% |
| W2 Dormant KV | 7 | [2.00, 12.00] | 0.103000 | [0.0483, 0.1647] | 12 | 58.33% |
| GapDormant KV | 9 | [4.00, 15.00] | 0.203467 | [0.1333, 0.2775] | 27 | 33.33% |
| W2 Dormant LoRA | 13 | [7.00, 20.00] | 0.205524 | [0.1339, 0.2831] | 24 | 54.17% |
| GapDormant LoRA | 14 | [7.00, 21.00] | 0.245095 | [0.1695, 0.3251] | 34 | 41.18% |
| W2 Offline SFT LoRA | 16 | [9.00, 23.00] | 0.213000 | [0.1383, 0.2927] | 23 | 69.57% |
| GapOffline SFT LoRA | 10 | [5.00, 16.00] | 0.161324 | [0.0958, 0.2326] | 20 | 50.00% |

零新增采集，只替换188条dorm配比；固定Step47完成300条dev，Bare/W2零重跑。完整8项配对统计与行为分析见[报告](reports/webshop_stage2b_results.md)和[接手文档](docs/HANDOFF.md)。测试继续封存，不启动下一阶段。

## 已归档：WebShop W2 完成并暂停（2026-12-06）

五组47步训练与固定Step47的500条dev评测全部完成，原100题逐任务配对；Bare 5/100直接复用W1。

| 组别 | 严格成功 | 成功率95%CI | 平均score | 均分95%CI |
| --- | --- | --- | --- | --- |
| Bare（W1复用） | 5/100（5.00%） | [1.00, 10.00] | 0.250726 | [0.1829, 0.3204] |
| Dormant KV | 7/100（7.00%） | [2.00, 12.00] | 0.103000 | [0.0483, 0.1647] |
| Unanchored KV | 0/100（0.00%） | [0.00, 0.00] | 0.000000 | [0.0000, 0.0000] |
| Dormant LoRA | 13/100（13.00%） | [7.00, 20.00] | 0.205524 | [0.1339, 0.2831] |
| Unanchored LoRA | 0/100（0.00%） | [0.00, 0.00] | 0.000000 | [0.0000, 0.0000] |
| Offline SFT LoRA | 16/100（16.00%） | [9.00, 23.00] | 0.213000 | [0.1383, 0.2927] |

两组无锚点均为0/100；Dormant LoRA相对无锚点的成功率收益经Holm10校正显著（p=0.00244）。Offline SFT严格成功最高16/100，但在线方法未显著优于该对照，所有训练组平均score均低于Bare。评测申请500卡，观测同时RUNNING峰值364卡，所有作业已结束。

完整报告含10项预设配对检验、95%CI、训练验收及购买/搜索/导航行为。W2已暂停，不启动W3或测试；ALFWorld封口，Retail暂停。

[W2报告](reports/webshop_stage2_results.md) · [配对结果](evidence/webshop/stage2/paired-summary.json) · [接手文档](docs/HANDOFF.md)

## 已归档：WebShop W1-ext（2026-12-06）

**零训练，dev 未重跑，封存测试未触碰。** 新扩采 1,200 个 train 任务，累计 1,400 题；280 张 MI308X 常驻并行，全部作业已结束。

- train 裸根成功 **60/1,400（4.29%）**，平均 score **0.205190**；138 个任务严格翻盘。
- 合并冻结 **wake / dorm = 188 / 188**，严格入池、分层锚定和零泄漏检查通过。
- wake 中 search 占 **40.96%**，Buy Now 修正 **0 条**；完整分布已记录。
- **W2 数据门槛通过，按要求暂停，未启动 W2 训练。** dev 基线仍为 W1 归档的 **5/100**。
- ALFWorld 阶段保持正式封口，Retail 保持暂停。

[W1-ext 报告](reports/webshop_stage1_ext_results.md) · [门控](evidence/webshop/stage1_ext/gates.json) · [接手文档](docs/HANDOFF.md)

本项目研究如何让冻结的 Agent 基座从失败交互中学习局部修正，并通过函数级休眠锚定保留正常状态下的原有行为。ALFWorld 正式封口，Retail 暂停；WebShop W2-b三组训练与300条dev评测已完成，完整双指标假说未获支持，当前暂停；封存测试不开放。

## 已归档：WebShop W1 初始阶段（2026-12-06）

**ALFWorld 阶段正式封口；Retail Stage 4-a 保持暂停。** WebShop W1 完成纯本地确定性环境、100 局 dev 裸基线与 200 个 train 任务的回滚采集，全程零训练、零百炼 API 调用。

- Qwen3-8B no-think：dev 严格成功 **5/100**，平均 score **0.251**，平均 **17.33 秒/局**。
- train 根成功 **8/200**；14 个任务严格翻盘，去重冻结 **wake / dorm = 19 / 19**。
- 实测主任务并发达到 **284 张 MI308X**，全部结果已回收，任务已结束。
- 确定性与基线完整性通过；**严格 wake 未达 100 条，W2 不放行，归档后暂停**。WebShop test 与 Retail 独立测试继续封存。

[W1 完整报告](reports/webshop_stage1_baseline_and_pools.md) · [数值结果](evidence/webshop/stage1/cohort-results.json) · [W2 门控](evidence/webshop/stage1/gates.json) · [接手文档](docs/HANDOFF.md)

## 已归档：Retail Stage 4-a（2026-12-05）

**ALFWorld 阶段正式封口，Stage 3-d-4 为该阶段最终实验。** Retail Stage 4-a 已完成 Qwen3-32B 同源裸基线和数据池采集，本轮零训练。

- 开发验证 60/60 有效评分，成功 **24/60（40.00%）**；相对历史 MI308X 8B 的 19/60 为 +8.33 pp，McNemar p=0.424，任务 Cluster-Bootstrap 95% CI [−6.67, +23.33] pp，未显著；历史时限差异需保留。
- train_demo 54 题 × 2 seeds 共 108/108 有效评分，成功 **48/108**；全部 168 局完成技能标注。
- 严格主 wake / dorm 为 **10 / 10**。单步辅助 wake / dorm 为 **48 / 48**，其中包含主池 10 条；43 条完整续跑仅 10 条翻盘、33 条仍失败，5 条未测终局。
- 单步修正后由裸 32B 续跑，未持续注入特权规则。严格 40 条终局翻盘门槛未通过，**不启动 Stage 4-b 或其他下一轮实验**。Retail 独立测试继续封存。
- 百炼 qwen4-max 开启思考和 xhigh，用于评分、标注、hindsight 与纠错验收，本轮成功响应 388 次；学生及修正动作由本地 Qwen3-32B 生成。

[Stage 4-a 报告](reports/retail_stage4a_32b_baseline_and_pools.md) · [最终汇总](evidence/retail/stage4a/summary.json) · [数值结果](evidence/retail/stage4a/cohort-results.json) · [接手说明](docs/HANDOFF.md)

## 已正式封口的 ALFWorld 阶段

**截至 2026-12-05，Stage 3-d-4 已完成，ALFWorld 实验阶段正式封口。** 固定冻结裸教师并逐条匹配触发暴露后，无锚点 LoRA 在 valid_seen 和 valid_unseen 均为 **0/92**，锚定 LoRA 分别为 **41/92、50/92**。两集的锚定提升分别为 +44.57 pp（p=9.09×10⁻¹³）和 +54.35 pp（p=1.78×10⁻¹⁵），配对检验按预设单项报告。[ALFWorld 封口报告](reports/alfworld_stage3d4_lora_anchor_ablation_results.md)

| 数据集 | KV 无／有锚点 | LoRA 无／有锚点 |
| --- | --- | --- |
| valid_seen | 15/92 → 40/92 | 0/92 → 41/92 |
| valid_unseen | 14/92 → 35/92 | 0/92 → 50/92 |

本轮隔离了固定教师下的锚定效应。历史 EMA 组仍有暴露与调度差异，教师切换的独立贡献尚未完全隔离。Retail 独立测试继续封存；最新 Stage 4-a 结果见上节，下一轮训练未启动。

**此前六组一次性盲测结果。** 在官方有效四族全量 92 局上，Bare、无锚点 KV、M¹、Dormant-LoRA、Pooled-280、M²-54step 依次成功 **15、14、35、50、39、46** 局。M¹ 相对无锚点组提升 22.83 pp，七项总体 Holm 校正 p=0.000117。M² 相对 M¹ 和 Pooled-280 的优势校正后均未达到显著性，M¹ 显著低于 LoRA。M¹、M² 相对裸学生分别出现 6 局、5 局配对退化。[完整盲测报告](reports/alfworld_valid_unseen_blind_results.md)

四族归档原始条目为 110 个，按官方 TextWorld 资格规则得到 92 个有效任务，资格审计和全归档分区 ID 检查已记录。本轮冻结模型和推理配置，零新增训练。Retail 独立测试继续封存。

**Stage 3-d-3 的开发结果。** M²-54step 自动通过五项门槛，开发成功 **49/92（53.26%）**，Step 49 和 Step 54 均逐位恢复到 M¹。相对 M¹ 为 +9.78 pp，95% CI [+2.17, +17.39] pp，p=0.02246。相对 Pooled-280 为 +15.22 pp，95% CI [+6.52, +25.00] pp，p=0.00258。两轮累计 100 步，Pooled-280 为 82 步，比较包含预算差异。单项 p 值未作多重比较校正。[Stage 3-d-3 报告](reports/alfworld_stage3d3_results.md)

**Stage 3-d-2 的历史结果。** M² 峰值学习率降至 5e-4 后，合法率为 90.28%，末四步唤醒 KL 为 0.28492，仍未通过自动门槛，因此停止该组开发评测。Step 18 和 Step 36 均可逐位恢复 M¹，例外修补元素为 0。Pooled-280 单轮训练通过全部门槛，Step 82 开发成功 **35/92**，相对 M¹ 的 40/92 差值 −5.43 pp，95% CI [−14.13, +3.26] pp，p=0.3323。本轮尚无法裁决合格 M² 相对单轮合并数据的增量优势。[Stage 3-d-2 报告](reports/alfworld_stage3d2_results.md)

**Stage 3-d-1 的匹配消融结果。** 匹配 184 次触发暴露、逐条采样种子和 46 步调度后，带休眠锚点的模型在同批开发任务上成功 **40/92**，无锚点组成功 **15/92**。配对 28 胜、3 负、61 平，差值 **+27.17 pp**，95% CI [+16.30, +38.04] pp，双侧精确 McNemar p=4.65×10⁻⁶。无锚点组的 `go` 占比达 94.74%，达到预设导航偏斜判定线。 [Stage 3-d-1 报告](reports/alfworld_stage3d_anchor_ablation_results.md)

**Stage 3-c 的迭代结果。** 92 局 ALFWorld `valid_seen` 开发评测中，裸学生为 **13/92**，带函数级休眠锚点的第一轮 KV 为 **40/92**，LoRA 为 **41/92**，第二轮 KV **M² Step 36 为 47/92**。M² 相对第一轮 KV 配对 10 胜 3 负，差值 +7.61 pp，精确 McNemar p=0.0923。该检查点未通过自动训练门槛，经人工批准进入这次开发评测。

## 阅读顺序

1. [接手文档](docs/HANDOFF.md) 汇总方法、实验账本、目前可下的结论和代码入口。
2. [Retail Stage 4-a 报告](reports/retail_stage4a_32b_baseline_and_pools.md) 与 [最终数值汇总](evidence/retail/stage4a/summary.json) 区分严格终局主池和单步辅助池，附 [168 局数值结果](evidence/retail/stage4a/cohort-results.json)。
3. [Stage 3-d-4 封口报告](reports/alfworld_stage3d4_lora_anchor_ablation_results.md) 汇总 LoRA 匹配消融和 KV × LoRA 锚定总表，附 [训练与配对证据](evidence/alfworld/stage3d4_lora_anchor_ablation/)。
4. [valid_unseen 盲测](reports/alfworld_valid_unseen_blind_results.md) 汇报总体、四族、行为指标及七项预设比较，附 [队列与配对汇总](evidence/alfworld/valid_unseen_blind_eval/)。
5. [Stage 3-d-3](reports/alfworld_stage3d3_results.md) 记录自动放行、逐位回退和五组配对结果，附 [机器可读汇总](evidence/alfworld/stage3d3_m2_54step/)。
6. [Stage 3-d-2](reports/alfworld_stage3d2_results.md) 记录自动门控结果及 Pooled-280 对照，附 [训练和配对汇总](evidence/alfworld/stage3d2_m2_gated_and_pooled/)。
7. [Stage 3-d-1 消融](reports/alfworld_stage3d_anchor_ablation_results.md) 检验休眠锚点的独立贡献，包含 [训练摘要](evidence/alfworld/stage3d_anchor_ablation/training-summary.json) 和 [配对统计](evidence/alfworld/stage3d_anchor_ablation/paired-summary.json)。
8. [Stage 3-a](reports/alfworld_stage3a_results.md)、[Stage 3-b](reports/alfworld_stage3b_results.md)、[Stage 3-c](reports/alfworld_stage3c_results.md) 保留实验配方、配对统计和行为变化。机器可读汇总在 [evidence/alfworld](evidence/alfworld/)。
9. [ALFWorld 执行方案](新主线执行方案_顶会锚点复现与休眠KV门控验证_2026-12-04.md) 和 [论文证据草稿](论文核心进展与证据源汇编_ICML2027_2026-12-04.md) 记录设计演变。阶段报告和接手文档反映较新的实际进度。
10. [Retail 历史入口](README.retail-history.md) 串联 TRACE 风格的能力诊断、知识包、示范及软提示实验。[D2](reports/diag_d2_summary_2026-12-03.md) 和 [D5-v2 收口](reports/diag_d5_v2_first_checkpoint_results_2026-12-04.md) 记录转向 ALFWorld 前的主要证据。


## 本地入口

使用项目独立的 Python 3.12 / uv 环境。以下命令读取配置并跑离线模拟。

```sh
uv sync --frozen
uv run --frozen trace-base validate
uv run --frozen trace-base mock --run-dir runs/offline-smoke
```

公开快照包含源码、脚本、测试、配置、研究文档和数值汇总。GPU 复算需要另行取得权重、ALFWorld 数据和经授权的运行资产，并配置自己的平台与存储。内部平台地址、租户及存储标识已替换为示例值。原始运行证据路径可以在报告中查到。ALFWorld `valid_unseen` 已按本轮授权完成盲测，Retail 独立测试继续封存。
