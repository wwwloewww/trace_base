# TRACE Base

**方向 1 · Phase 2 Step 2B｜A4-DualUnif 与 L18 转向消融（2026-12-18）**

三种子 A4-DualUnif 有效拒答率为 81.56±0.49%，Diag160 成功率为 40.42±0.72%。四组均未达到单工具扩展线，未扩展到 526 题。已补齐 DU-17-Raw，独立测试集继续封存。

[实验报告](reports/dir1_phase2_step2b_dualunif_steer.md) · [准入结果](evidence/dir1_phase2_step2b/stability_gate.json) · [稳定性](evidence/dir1_phase2_step2b/stability.json) · [统计检验](evidence/dir1_phase2_step2b/paired.json) · [归档](evidence/dir1_phase2_step2b/completion.json)

**方向 1 · Phase 2 Step 2A｜A4-Stable 与双教师消融（2026-12-18）**

三种子 A4-Stable 有效拒答率为 77.68±0.80%，Diag160 成功率为 44.17±3.21%。三个种子均未达到单工具门槛，未扩展到 526 题。已补齐 A3-DualUnif，独立测试集继续封存。

[实验报告](reports/dir1_phase2_step2a_stability_ablation.md) · [准入结果](evidence/dir1_phase2_step2a/stability_gate.json) · [稳定性](evidence/dir1_phase2_step2a/stability.json) · [统计检验](evidence/dir1_phase2_step2a/paired.json) · [归档](evidence/dir1_phase2_step2a/completion.json)

**方向 1 · Phase 2 Overnight｜PI-OPSD（2026-12-18）**

PI-OPSD 六组中只有 A4 通过五项门槛。已完成第二个训练种子和全量 AgentAbstain，成功数为 Bare 203/526、B1 247/526、A4 240/526。新增 366 题与剔除多轮训练任务后的 494 题分别列报。独立测试集继续封存。

[实验报告](reports/dir1_phase2_overnight_pi_opsd.md) · [自动裁决](evidence/dir1_phase2_overnight/wave_a_decision.json) · [全量结果](evidence/dir1_phase2_overnight/scale_results.json) · [双种子](evidence/dir1_phase2_overnight/seed_consistency.json) · [归档](evidence/dir1_phase2_overnight/completion.json)

**方向 1 · Phase 2 Step 1｜SIB-OPSD（2026-12-18）**

Qwen3-8B 的八组 Diag160 评测已完成。多轮成功数为 Bare 64/160、M-Core 58/160、M-R1 59/160、M-R2 61/160。三组新模型均未通过全部门槛。保持独立测试集封存，未启动 Step 2。

[实验报告](reports/dir1_phase2_step1_sib_opsd.md) · [统计检验](evidence/dir1_phase2_step1/paired.json) · [机理诊断](evidence/dir1_phase2_step1/diagnostics.json) · [归档](evidence/dir1_phase2_step1/completion.json)

**方向 1 · Phase 2 Step 0 已完成并暂停（2026-12-17）**

六组 Qwen3-8B 基线已完成。B3 多轮成功 39/160，Bare 为 38/160。B5 将 BFCL 误触发从 144 次降至 127 次，但多轮可解题从 26/80 降至 16/80。当前证据不足以支持直接采用全序列蒸馏。此处为 Step 0 存档，最新进展见 Step 1。

[阶段报告](reports/dir1_phase2_step0_baseline_diagnostics.md) · [配对统计](evidence/dir1_phase2_step0/paired.json) · [机理诊断](evidence/dir1_phase2_step0/diagnostics.json) · [交付记录](evidence/dir1_phase2_step0/completion.json)

**路线 A Fast-v4 第一阶段已完成并暂停（2026-12-17）**

固定种子 17，Qwen3-8B Thinking。两组分别训练 30 轮。每组评测 2,043 题，Main-4 dev 通过数为 Bare **22/120**、GRPO-DAPO **24/120**、EnvTuning-UniformKL **25/120**。两组训练模型相对 Bare 的增益均未达到统计显著性。前半程共同掌握的 20 题重测分别通过 20 和 19 题。

规格中的 10–20 倍为提速目标。按正式 GRPO-DAPO 每轮均值计算，实际从 79.7 分钟降至 16.45 分钟，约 **4.85 倍**。

[阶段诊断报告](reports/route_a_fast_stage1_diagnostics.md) · [设计与两段式暂停规则](docs/route_a_fast_4group_bfcl_design.md) · [汇总证据](evidence/bfcl_v4_mt/route_a_fast_v4/completion.json) · [接手说明](docs/HANDOFF.md)

**NARAP 探针已完成，在 dev 停止（2026-12-14）**

两个 R1 最终模型与 150 条新增 dev 全部完成。BFCL **28/120**（Bare 27/120，11 胜 10 负，回归 10 题）；τ² **5/30**（Bare 5/30，2 胜 2 负）。两者相对 Bare 的精确 McNemar p 均为 1，95% CI 均跨 0。**预注册判定 DIAGNOSTIC/FAIL**，不进入 R2 或盲测。

CPU 十项契约、两项报告测试及 H20/14B 五项实机预检通过；Step 0 相对真 Bare 严格为 0，最终 chosen reward 为 +0.03611 / +0.04720。训练健康改善未转化为明确任务收益；wake/dorm Query 代理组未显示清晰活跃分离。BF16 初次预检失败与后续原生精度诊断完整披露，未放宽精确零点或研究门槛。

18 份科学归档、19 份控制归档已完整 OSS 回读校验。零新增训练环境采样、零付费 API、test_tasks_read=0；独立 test 继续封存，八张 H20 保留，不启动下一轮。BFCL 沿用原 Bare 槽位，历史 GPU UUID 无法核验的限制继续披露。

[完整报告](reports/narap_probe_dev_results.md) · [探针规格](docs/narap_probe_design_bfcl_tau2.md) · [接手说明](docs/HANDOFF.md) · [BFCL 完成证据](evidence/bfcl_v4_mt/narap_probe/completion.json) · [τ² 完成证据](evidence/tau2_local_sim/narap_probe/completion.json)。

**Locality v2 Phase 1 已完成，并在 dev 暂停（2026-12-14）**

12 个最终模型、900 条新增 dev 轨迹与 900 条复用参照全部汇总。BFCL：Bare 27/120、G4-M¹ 23/120、M² 23/120；τ²：Bare 5/30、G4-M¹ 2/30、M² 6/30。主方法未通过跨基准收益门槛，八项预注册检验的 Holm-4 p 均为 1。两条 M² 结构回滚零差异，但行为保留率仅为 12/23、1/2；不将结构可逆性当作性能提升。

58 份科学归档已完整 OSS 回读校验，原始轨迹、权重和日志留在独立 v2 Jindo/OSS；零新增 train rollout、零付费 API。独立 test 继续封存，八张 H20 保留，不启动下一轮。BFCL 复用原 Bare 槽位，历史 GPU UUID 无法核验的限制已披露。

[完整结果](reports/locality_v2_phase1_dev_results.md) · [技术规格](docs/locality_v2_redesign_bfcl_tau2.md) · [接手说明](docs/HANDOFF.md) · [BFCL 完成证据](evidence/bfcl_v4_mt/locality_v2/completion.json) · [τ² 完成证据](evidence/tau2_local_sim/locality_v2/completion.json)。

[τ²-Bench 本地模拟器主实验计划与进度](docs/tau2_local_main_v1.md)

**双轨结果（2026-12-13）**

- **BFCL-V4 Decision-Focused Wake KL**：三组各完成46步与120题 dev。裸基线 27/120，DF-Unanchored KV 23/120，DF-Dormant KV M¹ 29/120，DF-Dormant LoRA 30/120。M¹ 相对裸基线配对12胜10负，McNemar p=0.832，思考未闭合率4.76%。按预设规则停止 BFCL 调优。[BFCL 诊断报告](reports/bfcl_v4_decision_focused_diagnostic.md) · [归档回执](evidence/bfcl_v4_mt/final-report-archive.json)。
- **τ²-Bench 本地用户模拟器（2026-12-13 完成并停止）**：九组各 30 题、共 **270 条 dev 轨迹**全部完成并归档。Bare 为 5/30；点估计最高的 Offline SFT LoRA 为 7/30，KV M¹ 为 3/30、M² 为 5/30。36 项配对检验经 Holm 校正均未显著，本轮未证明在线 KV 或二阶优化的性能优势。[完整九组报告](reports/tau2_local_sim_dev_results.md) · [完成核验](evidence/tau2_local_sim/main-v1-completion.json)。已在 dev 停止，60 题独立 test 保持封存，八张 H20 继续保留。

八张灵境H20-141GB保留。本轮零付费外部API且无Docker。BFCL `test-200` 与 Retail 独立测试清单保持封存，DeepPlanning已关闭。

历史参照见[原九组 BFCL dev 结果](reports/bfcl_v4_dev_results.md)，其开发统计与本轮使用相同的轨迹指标口径。

开发评测首批2分片在Jindo刚写入轨迹后立即读指纹时报FileNotFoundError，原失败回执已保存；首次有限重试不足；最终改为分片独立目录、直接写入、完整字节读回和缓存先直读。两个恢复分片已复用原有1/4条轨迹并推进新题，不改变模型、题目、生成种子或判分。其他运行分片保留，八张H20不释放。

[当前BFCL准入与训练修订](docs/bfcl_main4_admission_v2.md)

## 当前：BFCL-V4 与 DeepPlanning

BFCL 当前使用官方四类800题，R1/R2/dev/test 为320/160/120/200；旧五类1000题记录单独保留。DeepPlanning三类360题，为150/60/60/90。仅身份与哈希进入本地记录，题目、答案、数据库和轨迹保留在 Jindo/OSS。新阶段零付费外部 API，不重复下载已有 8B/14B 模型；测试集仍封存。

R1六组训练与Text Playbook已完成，R2已冻结25W+25D且M²已完成；固定九组评测与盲测放行入口已实现，最终九组dev与全部诊断已完成，当前等待用户决策，不放行test-200；[实现状态](evidence/modern_benchmarks/later-stage-implementation.json)与实际结果分开记录。

[BFCL 进度](reports/bfcl_v4_multiturn_results.md) · [DeepPlanning 进度](reports/deepplanning_results.md) · [Step 0 证据](evidence/modern_benchmarks/step0-status.json) · [预设统计协议](evidence/modern_benchmarks/statistical-protocol.json) · [接手说明](docs/HANDOFF.md)。本机已清理约 57.15 GiB 原缓存，必要时按 OSS 索引显式恢复。

> 当前状态（2026-12-10）：**A 线 Qwen2.5-7B-Instruct 已完成并封口。B 线 Qwen3-14B 因主实验转向最新多模态/现代基准的策略调整，于 R1 扩采阶段主动暂停收尾，不启动后续训练与评测。** 已保存365局完整采集、184局Bare评测与64局train门控；280份源归档均已回收校验并纳入OSS收尾索引。五卡B actor/client均已退出；按用户最新指令，五张H20平台占卡任务保留，不释放。此前“继续B原协议”的段落仅为历史执行记录。

## 历史：A线封口、B线主动收尾（2026-12-10）

A线使用无QK-Norm的Qwen2.5-7B-Instruct，已完成R1四组40步匹配训练、M²40步训练、逐比特回滚与六组共1,104局评测及预设配对统计，正式封口。B线Qwen3-14B在R1扩采阶段因研究策略转向主动收尾：365局完整采集、184局Bare评测和64局门控已归档，未启动后续训练。五卡采集进程均退出，五张H20继续保留。旧Qwen3-8B、WebShop与Retail独立测试边界保持封存。

A独立固定结果（seen / unseen，均/92）：Bare **11 /14**，Unanchored KV **10 /16**，M¹ **15 /21**，M² **22 /28**，Unanchored LoRA **0 /0**，Dormant LoRA **18 /44**。LoRA锚定收益两分区Holm7校正显著；KV首轮锚定及M²相对M¹均未显著。M²相对Bare在seen显著（Holm7 p=0.0443），unseen未达校正显著（p=0.0645）；unseen显著低于Dormant LoRA（p=0.0186）。逐比特可逆性通过，不等同于KV性能规律全面成立。B已因策略调整主动收尾，未完成原定双模型矩阵；不将主动中止解释为失败结果。

[执行进展与固定设计](reports/alfworld_cross_model_llama31_qwen14b_results.md) · [固定协议与复算入口](docs/cross_model_reproduction.md) · [接手说明](docs/HANDOFF.md) · [轻量证据](evidence/alfworld/cross_model/)。本轮不继续B训练，不自动启动下一轮实验。

[H20多模态与现代基准探针决策报告](reports/h20_multimodal_benchmark_probe.md) · [探针轻量证据](evidence/probe_multimodal/probe-summary.json)。

## 最终收口结果（2026-12-07）：ALFWorld 阶段正式封口

WebShop test-500 八组共4,000局已完成并封存，ALFWorld新增27组×92局（2,484局）全部完成，另直接复用9个完整MI308X队列（828局）。18配置单卡多技能部署压测直接复用，未重跑。零新增超参搜索、零付费模型API；不启动下一轮实验。

| H20 同型参照/对照 | seen /92 | unseen /92 |
|---|---:|---:|
| Bare | 12 | 14 |
| M¹ | 39 | 37 |
| M²-54 | 50 | 46 |
| Dormant LoRA | 41 | 49 |
| Offline SFT KV | 31 | 36 |
| Offline SFT LoRA | 33 | 41 |

M²三种子汇总为seen **45.29% ± 7.63%**、unseen **50.00% ± 5.43%**；Dormant LoRA分别为**34.78% ± 8.63%**、**44.57% ± 8.63%**，均为样本标准差。三种子评测包含已完整回收的MI308X队列与整组H20替代队列，逐组标注硬件，不能将全部差异归因于训练随机种子。

seen支集消融：Same-State KV/LoRA为27/92、33/92，Generic KV/LoRA为18/92、0/92。仅Generic LoRA在CUDA补训，其余复用MI308X训练权重；推理对照同为H20，训练运行栈仍有差异。完整配对统计与跨平台翻转见报告。

WebShop test-500：Bare 33/500，Dormant KV 41/500，Dormant LoRA 67/500，GapDormant LoRA 73/500。GapDormant LoRA均分0.257060，Bare均分0.250309；严格成功改善不代表所有分数指标均显著。原始测试与Retail独立测试继续封存。

[ALFWorld最终报告](reports/alfworld_closure_multiseed_playbook_results.md) · [WebShop test-500报告](reports/webshop_test500_blind_results.md) · [收口复算说明](docs/closure_reproduction.md) · [接手文档](docs/HANDOFF.md)。四个H20任务按用户要求保留，模型服务常驻，不因实验结束释放卡。下方带日期的旧阶段状态为历史记录。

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

## 已封口的 ALFWorld 主线

研究使用冻结的 Qwen3-8B，从 ALFWorld 失败轨迹回退得到反事实修正，再通过在线自蒸馏训练 32 槽 Residual KV。函数级休眠锚点约束正常交互状态下的输出分布。

截至 2026-12-05，Stage 3-d-4 已完成，ALFWorld 实验阶段正式封口。固定冻结裸教师并匹配 184 次触发暴露后，LoRA 无锚点组在 valid_seen 和 valid_unseen 均为 0/92，锚定组分别为 41/92、50/92。本轮补齐 LoRA 的对称锚定消融。详见 [封口报告](https://github.com/wwwloewww/trace_base/blob/main/reports/alfworld_stage3d4_lora_anchor_ablation_results.md) 和 [接手文档](https://github.com/wwwloewww/trace_base/blob/main/docs/HANDOFF.md)。

此前六组冻结模型的 valid_unseen 一次性盲测已完成。官方有效四族全量队列为 92 局，成功数依次为 Bare 15、无锚点 KV 14、M¹ 35、Dormant-LoRA 50、Pooled-280 39、M²-54step 46。七项总体检验经 Holm 校正后，锚定收益仍显著；M² 相对 M¹、Pooled-280 的优势尚未达到显著性门槛。详见 [盲测报告](https://github.com/wwwloewww/trace_base/blob/main/reports/alfworld_valid_unseen_blind_results.md)。

Stage 3-d-3 的开发结果。M²-54step 自动通过全部五项训练门槛，开发成功 49/92，Step 49 与 Step 54 均逐位恢复到 M¹。相对 M¹ 提升 9.78 pp（p=0.02246），相对已归档 Pooled-280 提升 15.22 pp（p=0.00258）。两轮累计 100 步，Pooled-280 为 82 步，比较仍包含预算差异。详见 [Stage 3-d-3 报告](https://github.com/wwwloewww/trace_base/blob/main/reports/alfworld_stage3d3_results.md)。

Stage 3-d-2 的结果。M² 降学习率至 5e-4 后，末四步唤醒 KL 为 0.28492，未通过自动门槛，该组停止开发评测。Pooled-280 单轮合并训练通过全部门槛，开发成功 35/92。详见 [Stage 3-d-2 报告](https://github.com/wwwloewww/trace_base/blob/main/reports/alfworld_stage3d2_results.md)。

Stage 3-d-1 的匹配暴露量消融已完成。相同的 184 次触发暴露和 46 步调度下，带锚点组成功 40/92，无锚点组成功 15/92，配对差值 +27.17 pp。完整开发统计与行为分析见 [Stage 3-d-1 实验报告](https://github.com/wwwloewww/trace_base/blob/main/reports/alfworld_stage3d_anchor_ablation_results.md) 和 [研究接手文档](https://github.com/wwwloewww/trace_base/blob/main/docs/HANDOFF.md)。

Stage 3-d-1 实现入口为 `src/dormant_kv/train_lora.py` 的 `--matched-wake`。本地打包与评分脚本位于 `scripts/nebula/`，复算依赖已归档的 Stage 3-b 运行包与开发轨迹。

## Retail pilot historical notes

Implementation follows [the execution guide](Codex执行指导_TRACE能力诊断与软提示蒸馏.md).
Independent private repository: https://INTERNAL_PLATFORM.example

## Research scope

This project implements the research scheme in guide §1: diagnose missing
student capabilities, let teacher A design and revise knowledge packages, let
executor B collect demonstrations in the real task environment, and distill
those demonstrations into a frozen student's continuous soft prompt. Validate
learning gains and regressions before admitting a module. It reuses TRACE-style
capability diagnosis; it is not a full TRACE reproduction, and does not implement
TRACE synthetic training environments or GRPO. Internal-mechanism localization
from other Agent-RSI projects is not part of this guide's first-stage scope.

Soft-prompt training is an explicit method choice in guide §1, not merely an
infrastructure test or a substitute introduced during implementation. The current
GPU capacity check is a prerequisite for that method, not evidence of its research
effectiveness. These historical pilot notes predate the completed ALFWorld and Retail Stage 4-a experiments summarized above; they do not describe the current milestone.

## Current runnable milestone

Use Python 3.12 and uv (the pinned tau2-bench release requires Python >=3.12). From the repository root:

Every project must have its own uv environment. This project's interpreter is
`trace_base/.venv/bin/python`, with system site packages disabled; never activate
or use another project's environment. Keep `pyproject.toml` and `uv.lock` in this
repository. Remote training must likewise create its own project environment,
and verify compatibility with the platform runtime before submission.

The official torch 2.6/CUDA 12.4 Rocky 9 image documents Python 3.10.
`bash scripts/prepare_aispace_environment.sh` prepares a separate Python 3.12.16
project environment using reviewed uv 0.13.7 (`TRACE_UV_BIN` if not on PATH).
It snapshots platform package metadata before/after installation and rejects
system-site-package inheritance. It never installs into the platform interpreter.
CPU environment preparation passed in task 5137392: the independent project
Python 3.12.16 environment was installed and platform package metadata remained
unchanged. The first GPU probe loaded the frozen model on L20 with CUDA 12.4,
but failed while saving the prompt. After fixes, task 5137851 passed the full
8192-position training-capacity and exact reload checks on L20. See
`manifests/capacity_probe_result_c.json`; this does not establish research gains.
The standard-library entry `scripts/aispace_environment_probe.py` performs this
CPU-only preparation check with a 900-second bootstrap deadline and a scoped OSS
return URL. Its Linux uv wheel is pinned in `manifests/uv_linux.json`. Controller
operations that sign OSS URLs additionally need `uv sync --frozen --extra
benchmark --extra training --extra infrastructure` in this project's environment.

```sh
uv sync --frozen --extra benchmark --extra training
uv run --frozen --extra benchmark --extra training python scripts/prepare_student_tokenizer.py
uv run --frozen --extra benchmark --extra training trace-base validate
uv run --frozen --extra benchmark --extra training trace-base mock --run-dir runs/offline-smoke
uv run --frozen --extra benchmark --extra training python -m unittest discover -s tests -v
```

The mock command creates a fixture diagnosis, a teaching package, a tool exchange
with a local environment, assistant-only training examples, and an explicit mock
report. Repeating it resumes the same immutable checkpoints; changing config
requires a new run directory. It makes no paid requests and does not train a model.
Results under `runs/` are intentionally excluded from Git.

The remote orchestration entry `scripts/aispace_capacity_probe.py` wraps independent
uv preparation, verified OSS model downloads and the CUDA capacity worker in a
3,600-second process-group deadline. It returns logs/results through a scoped OSS
PUT. It requires reviewed asset manifests and ephemeral read capabilities; use it
only through an audited, budget-reserved submission. Its orchestration tests pass,
but no real GPU execution is implied.

The CUDA training-capacity entry point is
`python scripts/smoke_student_training.py --output runs/cuda-capacity-001`,
using this project's environment after verified model assets are present.
Run it only in a budgeted job with an external timeout. It checks a synthetic
single microbatch at the frozen 8192-position limit, prompt gradients/update,
unchanged backbone, exact prompt/logit reload, throughput and 15% GPU-memory
headroom. It does not establish four-trajectory overfit, online inference
capacity or benchmark performance. Each invocation requires a new output path.

After `scripts/prepare_student_weights.py` has produced its complete verification
manifest, `scripts/stage_student_assets.py` rechecks the official shards, index,
tokenizer/configuration and frozen model identity, uploads missing files under
this project's revision-specific OSS prefix, and reads every remote byte back.
Existing objects are reused only after full hash verification; corruption is
rejected without overwriting the object. The final `manifests/student_assets_oss.json`
is written only when every asset passes. This controller entry needs the project's
`infrastructure` extra and existing local OSS credentials, and does not load a GPU
model or establish that remote training works.

Use the external POSIX watchdog for a potentially blocked CUDA worker, for example
from the project root (after reserving the platform job's budget):

```sh
.venv/bin/python scripts/bounded_worker.py --timeout-seconds 1800 \
  --output runs/watchdog-capacity-001 -- \
  .venv/bin/python scripts/smoke_student_training.py --output runs/cuda-capacity-001
```

The wrapper writes `worker.log` and `watchdog.json`, kills the worker process
group at timeout and on wrapper termination, and retains nonzero worker status.
Workers must not daemonize or leave their process group. The timeout does not
release platform resources: the scheduler must reconcile the actual job terminal
state and allocated GPU time, including setup and shutdown. A killed watchdog or
an uninterruptible kernel requires platform-side termination/reconciliation.

`scripts/train_student_prompt.py` connects the admitted demonstration ledger to
the trainer. It accepts an existing real ledger, persisted package/behavior stage
names, a JSON list of episode IDs, one frozen seed (17/29/43), and an output path.
It rebuilds the dataset from original episodes and the native tokenizer before
loading GPU weights; it does not trust an external dataset's readiness flag.
Step checkpoints support identity-checked resume. A completed prompt and training
report remain candidate artifacts until online validation and registration pass.
Run this entry point through the watchdog in a separately budgeted platform job.

After the worker has stopped, `scripts/archive_outputs.py --source RUN_DIR
--archive ARCHIVE.tgz` packages the explicit output files with an internal SHA-256
manifest. Run `--archive READBACK.tgz --verify` after OSS download, and separately
compare the entire archive SHA against its upload receipt. The utility uses only
the standard library and works with site packages disabled. It rejects unknown
files and links, and lists skipped `.pending`/`.lock` files. Never archive a live
writer's directory. The mock Mac-to-OSS roundtrip is recorded in
`manifests/oss_archive_roundtrip.json`. Environment probe B also uploaded its
failure report and worker log from the container; the archive was downloaded and
its internal hashes verified locally.

Execution logs default to OSS transport: platform entries upload this project's
`worker.log` and reports under the authorized `trace-base/` OSS prefix; retrieve
them with OSS CLI and verify archive hashes before reading. Task state and resource
queries continue through the platform CLI/API. Do not depend on the platform log
API's Cookie for routine log retrieval. The current environment-probe entry uploads
after exit/failure, not continuously; absence of an archive during execution does
not prove an empty log or failed task. Do not upload raw platform environment logs
or credentials. A failure before the upload handler is reached still requires
separate recovery and must not be represented as successful log archival.

`trace-base validate --real` currently fails closed: price locks and live episode
verification remain incomplete. Synthetic remote CUDA training capacity has passed. Full student weights are
locally hash-verified and all 12 OSS assets passed full readback verification. Source revisions and the
Retail split manifest are frozen.
Mock output is never an experimental score. The real TRACE formula aggregator
has unit checks, but no real diagnosis labels have been collected.

## Safety-critical implementation

- `contracts.py`: task-pool isolation, visible-field allowlist, package task IDs,
  tool-call pairing, chronological assistant-turn examples and label masking primitive.
- `storage.py`: SQLite transactions, config identity, immutable hashed stages,
  persistent per-phase and total budget reservations. Unknown usage remains reserved.
- `diagnosis.py`: coverage, applicable-only contrastive gap, 8-of-10 consistency.
  Undefined denominators are marked insufficient instead of imputed as zero.
- `records.py` and `schemas/`: strict versioned capability, package, trajectory and module contracts.
- `providers.py`: direct transport, finite retries, persistent unknown-usage reservations,
  request identity checks and successful response reuse. Requires a verified price lock.
- `retail.py`: pinned native environment/tool execution, split gating and private-context separation.
- `native_bridge.py`: official simulator prompts and full native scoring with injected,
  budgeted models and strict assertion-result validation.
- `episodes.py`: training-only dialogues, immutable journals and durable pre-evaluation
  trajectories. Repeating a completed dialogue resumes only unfinished scoring, with at
  most three evaluation attempts. Mid-dialogue interruption still requires reconciliation.
- `call_limits.py`: shared executor/simulator HTTP-attempt caps and POSIX main-thread
  request deadlines. Run concurrent episodes in separate worker processes, not threads.
- `soft_prompt.py`: frozen causal backbone, seeded non-special embedding initialization,
  input-space prompt insertion, explicit labels/masks/positions and identity-checked
  safetensors module save/load. Tiny random Qwen3 tests are engineering fixtures;
  The pinned 8B weights are now locally hash-verified; real generation and GPU
  validation remain pending.
- `tokenization.py`: hash-verified offline Qwen tokenizer loading and per-assistant
  token masks using the original chat template. Fixed Retail greeting is context only;
  every model-generated target is checked against the exact generation prefix.
- `generation.py`: greedy single-sequence decoding, one soft-prompt insertion per
  turn, incremental KV cache, optional prompt bypass, native stop tokens and strict
  tool-block parsing. Full context plus output reserve must fit before decoding.
- `training.py`: single-worker token-normalized gradient accumulation, warmup/cosine
  schedule and atomic optimizer/prompt checkpoints. Whole-batch training preserves
  global batch size; shuffled epoch tails are dropped and counted. The single-GPU
  capacity probe has a remote entry and submission controller. Its first remote
  run failed at prompt serialization; the third run passed after the byte-write
  and capacity-only dependency fixes.
  Distributed training and remote full-experiment orchestration remain incomplete.
- `student_assets.py`: rechecks official shard hashes and exact tensor-index coverage,
  matches tokenizer/model revisions to the pilot, and loads locally only into a BF16
  CUDA worker. Metadata-only manifests cannot authorize model loading.
- `demo_data.py`: admits scored training demonstrations from the immutable ledger,
  requires behavior rules stored before collection, deduplicates transcripts and
  builds student-only token samples with rejection reasons and minimum-data gates.
- `teaching.py`: teacher-A structured package generation and bounded revisions,
  selected-capability inputs, training-only task matching, explicit development
  feedback, immutable parents and unchanged revision task/behavior criteria.
- `analyst.py`: D-role capability proposals and isolated labeling rounds over
  scored training-student trajectories, evidence-index checks and TRACE aggregation.
  Missing labels never become NA; uninformative outcome pools stop before API use.
- `student_actor.py` and student episode entry: local greedy generation in native
  train_diagnose/validation episodes, with weight/template/prompt identity tracking
  and conversion to strict diagnostic trajectory records. Final-test access stays gated.
- `evaluation.py`: complete-grid paired validation, task-level bootstrap intervals,
  three-seed mean and deployment-seed regression checks. Statistical thresholds
  are distinct from final module acceptance and artifact/budget gates.
- `data_split.py`: 54/20 development split by connected scenario/entity groups;
  unchanged official 40-task test. See `reports/retail_split_audit.md` for official test overlap.
- `scripts/probe_bailian.py`: separately runnable real API connectivity probe;
  this diagnostic currently has its own receipts and is not the production budgeted provider.

Native adapter tests require the inspected official checkout at `work/upstream/tau2-bench`
at commit `768f3d8fe8528b4f32a5096f9ed008ae50f48ead`; its four Retail data files are
verified against the manifest before execution. This checkout is separate from the
locked tau2 package installed in this project's `.venv`. For a fresh checkout:

```sh
git clone https://github.com/sierra-research/tau2-bench.git work/upstream/tau2-bench
git -C work/upstream/tau2-bench checkout --detach 768f3d8fe8528b4f32a5096f9ed008ae50f48ead
uv run --frozen --extra benchmark python -m trace_base.data_split
```

Next milestones: workspace price verification, live Retail episode verification,
mid-dialogue recovery, student embedding injection/gradient checks, then the phased GPU experiment.
No notebook or old project environment is used. Public list-price estimates are recorded
separately from account-specific billing in `manifests/api_public_prices.json`.

Pinned full student weights can be prepared with
`uv run --frozen --extra training python scripts/prepare_student_weights.py`.
This downloads about 16.4 GB into ignored `work/student/Qwen3-8B`, verifies every
shard against official LFS SHA-256 metadata, and checks the tensor index exactly.
`student_weights_expected.json` is metadata only; only successful full verification
creates `student_weights.json`. Do not launch a duplicate preparation while one is running.

A single real B/simulator/judge integration episode can be run with
`scripts/run_retail_smoke.py` after supplying a verified workspace price lock.
The lock JSON must contain `status: workspace_prices_verified`, the exact
`base_url`, `checked_at`, `evidence`, and a `models` mapping keyed by configured
model names. Each tariff has integer conservative `input_micros_per_token` and
`output_micros_per_token`, a checked `source`, and `verified: true`. These fields
must represent actual verification; the public estimate file cannot substitute.
Use a training task ID, unique episode ID/report path and the shared pilot ledger.
Invoke through the external watchdog. Completed dialogue scoring can resume with
the same episode ID; unresolved mid-dialogue interruption still fails closed.
This command does not establish student performance or learning gains.

Frozen Retail source files are also archived in OSS; exact objects and full
readback hashes are in `manifests/retail_assets_oss.json`.
`scripts/download_retail_assets.py --urls PRIVATE_URL_FILE --checkout CHECKOUT`
restores the original adapter directory layout from scoped GET URLs, checking the
frozen source/split identities and every file hash. Keep URL files outside output
archives. The local restore and native-adapter initialization were verified in
`manifests/retail_worker_restore.json`; task-pool and hidden-context guards still
apply, and this check produced no benchmark score.

Demand identity/status can be checked without the web form:

```sh
.venv/bin/python scripts/query_aispace_demand.py --output work/demand-cli-verified.json
```

This read-only command uses the existing manually imported tasks authentication.
It verifies internal ID 11021 against demand 89232530 and does not query or change
GPU quota. Fission quota API access remains separately unverified.

L20 synthetic cached inference also passed for both baseline and prompt paths at
7,168 input positions plus 1,024 generated tokens. Peak reserved memory was
20,851,982,336 bytes; see `manifests/inference_probe_result_a.json`. This does not
validate native online task execution or capacity on other GPU types.

API pricing policy (2026-11-27 user override): workspace tariff verification and
monetary caps no longer block execution. Pass `--prices
manifests/api_unpriced_authorization.json` to real entry points. API/token usage
is still recorded with finite operational limits; monetary totals are null
(unknown), never a claim of free use. Earlier verified-price instructions describe
the optional priced mode. GPU budgets remain unchanged.

The bare-student online integration entry is `scripts/run_student_smoke.py`.
It accepts only training-diagnosis tasks, loads verified frozen CUDA weights,
disables the soft prompt, and uses the native greedy student actor with the real
simulator/judge. Run only within a separately budgeted, watchdog-bounded GPU job.
The API credential must already be supplied through the configured environment
variable; it is never a CLI argument or artifact. Reports include a strict
student trajectory with episode-scoped API usage and nullable unknown cost.
This entry has not yet been validated in a remote native online episode.

Student mailbox transport is implemented in `student_rpc.py` and
`student_mailbox.py`: exact-object signed OSS URLs, request/response identity
checks, bounded polling and no automatic replay after an uncertain request.
A real OSS roundtrip with an explicitly fake actor passed; evidence is
`manifests/student_rpc_transport.json`. No API credential was transferred.
Protocol 2 adds an explicit stop acknowledgement and distinguishes invalid student
actions from infrastructure failures. `scripts/run_student_rpc_worker.py` loads
the bare student and serves at most 40 generations plus one stop request, with a
20-minute serving deadline and a 3-minute idle timeout. Scoped URL files must stay
outside archived output. Use an external watchdog for model load and CUDA stalls.
`run_student_smoke.py --remote-run-id ... --mailbox ... --student-identity ...`
keeps simulator/judge calls and the API credential on the Mac and closes the
remote student on exit. `--ready-url-file` waits for model loading and verifies
the complete expected identity before starting the episode deadline.
The transport, episode, budget and archive tests pass (23 total).
`manifests/student_rpc_transport_v2.json` records a real OSS roundtrip for ready,
generate and stop, using an explicitly fake actor; this is not GPU evidence.

`submit_capacity_probe.py --mode student --controller-dir work/PRIVATE_SESSION`
prepares or submits `aispace_student_rpc.py` using the same verified environment,
model assets and 3600-second process watchdog. The controller directory contains
0600 scoped mailbox/readiness URLs and the expected student identity; never
archive it. Pass its `mailbox.json`, `ready-url.txt` and `student-identity.json`
to the coordinator's corresponding options. Student tasks use the diagnosis
budget because they collect bare-student training-diagnosis trajectories;
earlier capacity checks retain their conservative smoke-budget reservations.
One GPU serves the first end-to-end session; independent episodes can be
parallelized after this entry is verified. Task logs/results go to the existing
`capacity-probes/` OSS archive prefix and must be read back through OSS CLI.
The new CUDA entry is not submitted yet: the latest live-resource query returned
an authentication redirect, and the manual resources refresh is pending.

The complete bare-student diagnosis schedule is frozen in
`manifests/diagnosis_bare_schedule_v1.json`: 54 training tasks × seeds
101/102/103 = 162 episodes. It is a plan, not collected trajectory evidence.
`scripts/prepare_diagnosis.py` checks the frozen split/config identities and
generates this schedule; `run_student_smoke.py --seed` supports each scheduled
seed and accounts simulator/judge calls to diagnosis. D discovery uses 0.7 and
independent labeling uses the guide's fixed 0.2; the former shared-temperature
implementation was corrected before collecting any real diagnosis labels.

After the first real 3090 batch, the Mac coordinator uses OSS CLI for mailbox
requests and readiness reads; GPU workers retain exact-object signed URLs.
`manifests/student_rpc_cli_transport.json` records a successful real OSS
ready/generate/stop exchange with a fake actor. This repairs the transport path
but does not establish a completed native diagnosis episode. The first real
student reached six successful turns before its next input plus output reserve
exceeded 8192; the seven other started workers published matching identities but
processed no generation requests. Their original controller failures were
masked by cleanup failures, so the exact initial exception is not recoverable.

After capability selection and A's package generation, use
`run_retail_smoke.py --package-stage teaching:PACKAGE_ID:v1:package --seed 101
--phase diagnosis --config configs/pilot_16k.toml --ledger runs/pilot16k/state.sqlite`
with the required task, episode, price-policy and output arguments. B reads the
persisted real package and executes in the same native Retail environment.
Its output is still an unadmitted episode: success and frozen behavior checks
must pass before building training data. No real teaching package has yet been
generated from the unfinished diagnosis schedule.

`scripts/run_teaching_package.py` connects selected capabilities to A. It builds
task cards from each training task's observed initial user request (seed 101)
and native tool names, without passing hidden task scenarios or expected answers.
These cards describe the observed initial request, not the complete hidden task.
The entry accepts an existing parent stage and bounded feedback for revisions;
its 64K conservative input admission accommodates the 54-task card set. It has
not yet been run against A because capability selection is still pending.

[OSS持久化与本机缓存清理报告](reports/oss_storage_check_2026-12-10.md) · [存储规则](docs/storage_policy.md)。
