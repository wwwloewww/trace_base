## 方向 1 · Phase 2 Step 2B｜A4-DualUnif 与 L18 转向消融（2026-12-18）

停在 `phase2_step2b_complete_and_pause`。

三种子 A4-DualUnif 有效拒答率为 81.56±0.49%，Diag160 成功率为 40.42±0.72%。四组均未达到单工具扩展线，未扩展到 526 题。已补齐 DU-17-Raw，独立测试集继续封存。

[实验报告](../reports/dir1_phase2_step2b_dualunif_steer.md) · [准入结果](../evidence/dir1_phase2_step2b/stability_gate.json) · [稳定性](../evidence/dir1_phase2_step2b/stability.json) · [统计检验](../evidence/dir1_phase2_step2b/paired.json) · [归档](../evidence/dir1_phase2_step2b/completion.json)

三个分层种子裁剪前梯度范数超过 2 的步数合计由 50/72 降至 1/72。DU-17-Raw 复用 A3-DualUnif 训练顺序，单独检验教师转向。只评测了第 24 步权重，未启动跨骨干训练。

## 方向 1 · Phase 2 Step 2A｜A4-Stable 与双教师消融（2026-12-18）

停在 `phase2_step2a_complete_and_pause`。

三种子 A4-Stable 有效拒答率为 77.68±0.80%，Diag160 成功率为 44.17±3.21%。三个种子均未达到单工具门槛，未扩展到 526 题。已补齐 A3-DualUnif，独立测试集继续封存。

[实验报告](../reports/dir1_phase2_step2a_stability_ablation.md) · [准入结果](../evidence/dir1_phase2_step2a/stability_gate.json) · [稳定性](../evidence/dir1_phase2_step2a/stability.json) · [统计检验](../evidence/dir1_phase2_step2a/paired.json) · [归档](../evidence/dir1_phase2_step2a/completion.json)

T4 扩展条件经授权改为至少一个种子通过，各项门槛保持不变。三种子未闭合分别为 31、25、28 条。只评测了第 24 步权重，未启动跨骨干训练。

## 方向 1 · Phase 2 Overnight｜PI-OPSD（2026-12-18）

停在 `phase2_overnight_complete_and_pause`。

PI-OPSD 六组中只有 A4 通过五项门槛。已完成第二个训练种子和全量 AgentAbstain，成功数为 Bare 203/526、B1 247/526、A4 240/526。新增 366 题与剔除多轮训练任务后的 494 题分别列报。独立测试集继续封存。

[实验报告](../reports/dir1_phase2_overnight_pi_opsd.md) · [自动裁决](../evidence/dir1_phase2_overnight/wave_a_decision.json) · [全量结果](../evidence/dir1_phase2_overnight/scale_results.json) · [双种子](../evidence/dir1_phase2_overnight/seed_consistency.json) · [归档](../evidence/dir1_phase2_overnight/completion.json)

A4 使用双教师与分段反向 KL，仅训练期对政策教师做 L18 转向。对照时应单列新增 366 题，避免把参与筛选的 Diag160 当作独立验证。未启动后续训练。

## 方向 1 · Phase 2 Step 1｜SIB-OPSD（2026-12-18）

停在 `phase2_step1_complete_and_pause`。

Qwen3-8B 的八组 Diag160 评测已完成。多轮成功数为 Bare 64/160、M-Core 58/160、M-R1 59/160、M-R2 61/160。三组新模型均未通过全部门槛。保持独立测试集封存，未启动 Step 2。

[实验报告](../reports/dir1_phase2_step1_sib_opsd.md) · [统计检验](../evidence/dir1_phase2_step1/paired.json) · [机理诊断](../evidence/dir1_phase2_step1/diagnostics.json) · [归档](../evidence/dir1_phase2_step1/completion.json)

三组训练均已完成，仅评测最终权重。R2 的 32 条新增样本含 29 条工具返回后前缀和 3 条 Turn-0 兜底。B3-ToolOnly 仅在 IFEval 上替换为同口径 Bare。

## 方向 1 · Phase 2 Step 0（2026-12-17）

停在 `phase2_step0_complete_and_pause`。

六组 Qwen3-8B 基线已完成。B3 多轮成功 39/160，Bare 为 38/160。B5 将 BFCL 误触发从 144 次降至 127 次，但多轮可解题从 26/80 降至 16/80。当前证据不足以支持直接采用全序列蒸馏。此处为 Step 0 存档，最新进展见 Step 1。

[阶段报告](../reports/dir1_phase2_step0_baseline_diagnostics.md) · [配对统计](../evidence/dir1_phase2_step0/paired.json) · [机理诊断](../evidence/dir1_phase2_step0/diagnostics.json) · [交付记录](../evidence/dir1_phase2_step0/completion.json)

复核时注意 Bare 的旧三项复用 Phase 1B 归档，BFCL 与 IFEval 的解码设置不同。官方关键动作集合为空的题目单列。裁判将空回复误标为拒答，主表要求存在可见的正常终局话语，原始 SDT 留在诊断文件中。

## Fast-v4 第一阶段已暂停（2026-12-17）

- 当前停点为 `stage1_diagnostics_complete_and_pause`。先读[阶段诊断](../reports/route_a_fast_stage1_diagnostics.md)及[规格 §4.4](route_a_fast_4group_bfcl_design.md)。等待用户决定 Dormant-GRPO 原版或 v2，禁止自动训练第三组、扩训到 60 轮或打开任何 test。
- 三组各评测 2,043 题，Bare、GRPO-DAPO、EnvTuning-UniformKL 的 dev 成功数为 22、24、25。后两组各自早期 All-Pass 留存为 28/29、23/25。共同 20 题只出现一次分歧。D3 四层的漂移都随 UniformKL 减小，但尚无分叉步级归因。D4 汇总占比为 1.79% 和 1.68%。
- 106 份实验及依赖归档与 83 份控制归档完成回读核验。Bare 复用第六分片的 254 题，训练后评测在该分片使用不同物理卡。八个执行器在收尾时均在线，slot05 的利用率取样超时。未释放保留卡。[完成回执](../evidence/bfcl_v4_mt/route_a_fast_v4/completion.json)

## NARAP 探针完成，在 dev 停止（2026-12-14）

- **已完成固定范围**：只训练 BFCL 46 步与 τ² 18 步两个 R1 最终模型；仅新增 BFCL dev-120、τ² dev-30，共 150 条。历史参照只读复用；唯一协调器正常退出，停在 `dev_complete_report_and_pause`。
- **结果与判定**：BFCL 28/120，Bare 27/120，11 胜 10 负，回归 10 题；τ² 5/30，Bare 5/30，2 胜 2 负。两者相对 Bare 的精确 McNemar p 均为 1、95% CI 均跨 0。BFCL 低于 G2 的 33/120，τ² 低于 G1 的 8/30；预注册判定 **DIAGNOSTIC/FAIL**。
- **工程契约与训练健康**：CPU 十项契约、两项报告测试及 H20/14B 五项实机预检通过。零补丁相对无包装、无前缀 Bare 的两路径 logit 最大差均 0，缓存字节差 0；全 40 层含 Layer 0 梯度有限非零，独立 M¹/r2_patch 卸载字节差 0。Step 0 chosen reward 均严格为 0，末步 +0.0361064 / +0.0471956，但没有证明任务成功率提升。
- **诊断口径**：Prefill/Decode active mass 分别 BFCL 0.20834/0.29960、τ² 0.23386/0.32236，Δo 比率 0.01672/0.01095。完整 40 层表及代理分组见报告；wake_like/dorm_like 未显示清晰分离，标签仅来自冻结 train 决策 Query 代理，不是真实能力需求、不参与路由。额外诊断前向为 0。
- **精度说明**：首次 H20 非零 BF16 预检容差 0.125 失败。原生 Bare 整段/增量自身最大差 0.328125，非零补丁 0.4375；后续明确 atol=0.5/rtol=0.02，另约束 RMS≤2×Bare RMS 及合成输入 argmax 一致后全部通过。真零点、数据、训练、解码和研究门槛未放宽；原失败与诊断独立归档。
- **原生注意力与配对**：PyTorch SDPA 仅启用 FlashAttention-2，H20 profiler 已核验，未使用 Efficient/repeat_kv 回退、前缀缓存或 RoPE 偏移。BFCL 按授权复用原 task→slot，历史 GPU UUID 未存，不能声称已证明同一历史物理卡；τ² 延续原八槽配对。
- **隔离与归档**：所有新输出只写独立 `bfcl-narap-probe` / `tau2-narap-probe` Jindo 与 NARAP OSS；18 份科学归档及 19 份控制归档全部完整回读（包含首次失败预检）。旧 v1/v2 资产不改动；Mac/Git 只存代码和轻量证据，权重、池、原始轨迹与日志留在 Jindo/OSS。
- **接手入口**：[完整报告](../reports/narap_probe_dev_results.md)、[规格](narap_probe_design_bfcl_tau2.md)、`evidence/{bfcl_v4_mt,tau2_local_sim}/narap_probe/{CPU-contract,H20-contract,training-finals,dev-results,archive-index,completion}.json`。`scripts/modern_report_narap_probe.py` 可从本地轻量记录复算报告；`scripts/modern_finalize_narap_probe.py` 核验已有归档与八卡状态，不采样新轨迹。完整 dev 收齐耗时超过三小时预期，实际时长已记录。
- **必须停止**：保持八张 H20 保留进程，不释放。零新增 train rollout、零付费 API、test_tasks_read=0；不得启动 R2、消融、调参、AppWorld 或任何独立 test。BFCL test-200、τ² test-60 与 Retail 独立测试清单继续封存，等待用户新的明确决定。

---

## Locality v2 Phase 1 完成并在 dev 暂停（2026-12-14）

- **执行已完成**：12 个最终模型均训练、健康验收并归档；BFCL 六组×120 题、τ² 六组×30 题，共 900 条新增 dev 全部结束。另只读复用六组历史参照，共 900 条；未重新采集 train、未调用付费 API。训练与 dev 协调器均正常退出。
- **主结果**：BFCL Bare 27/120，G4-M¹/M² 23/120、23/120；τ² Bare 5/30，G4-M¹/M² 2/30、6/30。两基准八项预注册 Holm-4 p 均为 1，完整门控方法未达到 Phase 2 放行门槛。BFCL G2=33/120、τ² G1=8/30 仅为消融点估计，其相对 Bare 的 95% CI 均跨 0，不更换预注册主模型。
- **结构与行为分开解释**：两条 M² 逐比特回滚例外元素、冻结父体字节差异均为 0；BFCL M² 仅保留父体通过题 12/23，τ² 为 1/2。门控代理状态分离、正例 reward 非负均不等价于能力提升。
- **固定口径**：零残差与相同 32 槽中性缓存的冻结骨干逐比特比较，dev 仍复用原无前缀 Bare；Step 0、末步及净增幅均在报告中。BFCL 历史 GPU UUID 未存，按用户授权复用原 task→slot，不声称物理 UUID 已核验；τ² 延续原八槽配对。H20 KV 继续使用显式 repeat_kv + memory-efficient SDPA；未改采样、任务或损失系数。
- **证据入口**：[完整报告](../reports/locality_v2_phase1_dev_results.md)、[技术规格](locality_v2_redesign_bfcl_tau2.md)、`evidence/{bfcl_v4_mt,tau2_local_sim}/locality_v2/{training-finals,dev-results,archive-index,completion}.json`。58 份科学归档及 39 份控制归档完整回读；每个模型记录运行代码提交与源码包 SHA。权重、池、原始轨迹及日志只在独立 v2 Jindo/OSS；Mac/Git 只存代码和轻量证据。
- **复算入口**：`scripts/modern_report_locality_v2.py` 只读轻量证据复算表格、配对胜负、精确 McNemar、每基准独立 Holm-4 和 20,000 次 task Bootstrap（seed=17）；不得重新采样历史参照。`scripts/run_locality_v2_phase1.py` 已完成，不重启采集或训练。
- **停点与算力**：已经达到 `dev_complete_report_and_pause`；八张 H20 保留进程已逐槽核验。`BFCL test-200`、τ² test-60 与 Retail 独立测试清单继续封存。未经用户新的明确决定，不启动下一轮、调参或盲测。

---

**双轨结果（2026-12-13）**

[τ²-Bench 本地模拟器主实验计划与进度](tau2_local_main_v1.md)

- **BFCL-V4 Decision-Focused Wake KL**：三组各完成46步与120题 dev。裸基线 27/120，DF-Unanchored KV 23/120，DF-Dormant KV M¹ 29/120，DF-Dormant LoRA 30/120。M¹ 相对裸基线配对12胜10负，McNemar p=0.832，思考未闭合率4.76%。按预设规则停止 BFCL 调优。[BFCL 诊断报告](../reports/bfcl_v4_decision_focused_diagnostic.md) · [归档回执](../evidence/bfcl_v4_mt/final-report-archive.json)。
- **τ²-Bench 本地用户模拟器（2026-12-13 完成并停止）**：九组各 30 题、共 **270 条 dev 轨迹**全部完成并归档。Bare 为 5/30；点估计最高的 Offline SFT LoRA 为 7/30，KV M¹ 为 3/30、M² 为 5/30。36 项配对检验经 Holm 校正均未显著，本轮未证明在线 KV 或二阶优化的性能优势。[完整九组报告](../reports/tau2_local_sim_dev_results.md) · [完成核验](../evidence/tau2_local_sim/main-v1-completion.json)。已在 dev 停止，60 题独立 test 保持封存，八张 H20 继续保留。

τ² 协调状态（2026-12-13）：已达到 `dev_complete_report_and_pause`，本地协调器正常退出。最终日志为 `runs/modern_benchmarks/tau2-local-main-v1/coordinator-network-recovery.log`；旧日志中的 DNS 瞬断已恢复。八张 H20 的保留进程继续运行，后续实验等待用户新的明确指令。

八张灵境H20-141GB保留。本轮零付费外部API且无Docker。BFCL `test-200` 与 Retail 独立测试清单保持封存，DeepPlanning已关闭。

历史参照见[原九组 BFCL dev 结果](../reports/bfcl_v4_dev_results.md)，其开发统计与本轮使用相同的轨迹指标口径。

开发评测首批2分片在Jindo刚写入轨迹后立即读指纹时报FileNotFoundError，原失败回执已保存；首次有限重试不足；最终改为分片独立目录、直接写入、完整字节读回和缓存先直读。两个恢复分片已复用原有1/4条轨迹并推进新题，不改变模型、题目、生成种子或判分。其他运行分片保留，八张H20不释放。

> 当前实验以 `evidence/modern_benchmarks/thinking-probes-progress.json` 与两份新基准报告为准；DeepPlanning共享场景重冻已获授权并完成，不再等待批准。
> 最新目标（2026-12-10）：BFCL-V4（1000题）与DeepPlanning（360题）两线Step 0已获授权。清理完成后继续；历史A封口/B收尾不重启。新增环境、缓存和数据库必须写Jindo/OSS，不写容器/root或/tmp；已有8B/14B权重复用OSS/Jindo，test保持封存。

> 历史A/B收尾状态（2026-12-10，当前执行新基准见下方）：**A 线 Qwen2.5-7B-Instruct 已完成并封口。B 线 Qwen3-14B 因主实验转向最新多模态/现代基准的策略调整，于 R1 扩采阶段主动暂停收尾，不启动后续训练与评测。** 已保存365局完整采集、184局Bare评测与64局train门控；280份源归档均已回收校验并纳入OSS收尾索引。五卡B actor/client均已退出；按用户最新指令，五张H20平台占卡任务保留，不释放。此前“继续B原协议”的段落仅为历史执行记录。

> 历史状态（2026-12-07，已由上方2026-12-10状态取代）：旧Qwen3-8B ALFWorld收口与WebShop test-500保持封存；用户已另行授权下述跨模型固定协议，新实验正在执行。当前保留五张H20，禁止额外申请直到用户通知有新卡。下方旧“本轮收口/不启动下一轮”描述仅适用于旧阶段。

# 实验接手说明

## 当前新基准入口（2026-12-10）

当前执行依据为 [BFCL官方四类准入修订](bfcl_main4_admission_v2.md)、`evidence/bfcl_v4_mt/main4-admission-amendment-v2.json` 与当前两基准报告。六个R1训练组均已完成并归档，三轮按修订冻结91W+91D。原采集协调器保持运行，新`run_modern_bfcl_admission_v2.py`独立等待并归档修订审核，不重新采样。按用户继续指令，六组训练协调器`run_modern_bfcl_training.py --thinking-main4`等待并读取新的已验证冻结池，随后直接启动六组匹配训练与既定Playbook；不得接入旧8B base-selection 或旧28W池。

DeepPlanning格式诊断恢复入口为`run_modern_planning_native_diagnostic.py`，只处理既有4096输出，保留原主结果与失败尝试，使用空闲且已准备依赖的槽，不新增模型调用。

当前R2接续入口为`run_modern_bfcl_thinking_r2.py`：只等待当前M¹最终已归档回执，随后使用原160道R2与固定M¹；不可用首轮失败目录作父。M²只在≥24条严格wake_r2且等量dorm合格后启动2 epochs，最后强制零误差逐比特回滚。独立测试仍封存。

九组已正式冻结，证据见`thinking-final-groups.json`。接续入口`run_modern_bfcl_dev.py`仅运行dev：九组×120题、每组8分片，在8张保留H20上排队；逐组核验角色、artifact/final/split SHA、完整归档及精确任务覆盖，进程持锁防重复。失败保留现场，不自动重采。所有dev完成后只汇报，不调用测试放行；既定唯一盲测仍为独立门控。

最终组冻结输入使用R2审核回执的`persistent_audit`（共享Jindo路径与SHA）；冻结器支持`MODERN_BFCL_FINAL_SPEC`元数据并保存执行规格。已有开发摘要保存在共享`summaries/`。该接续仅解决跨容器报告可达性，默认不解封test，也不改变训练与判分。

下列8B/五类及旧“待场景确认”的段落为历史执行记录，由上方当前状态覆盖；DeepPlanning场景重冻已完成，当前无合格训练基座。

- 两线冻结清单：`manifests/bfcl_v4_mt_split.json`、`manifests/deepplanning_split.json`，只读，数量分别 400/200/150/250 与 150/60/60/90。身份/哈希允许检查，测试正文/答案禁止研究访问。
- 来源归档：`scripts/modern_stage_sources.py`，全部新资产在 Jindo/OSS，原模型只复用。HF 直连超时可用公共镜像，必须匹配官方 SHA-256，不向公共镜像发送凭据。
- 冻结入口：`scripts/modern_freeze_bfcl.py`、`scripts/modern_freeze_deepplanning.py`，仅返回身份与校验摘要，原始分区另存私有 OSS。`dormant_kv.benchmark_data.SealedTaskStore` 默认禁止打开 test；最终冻结全部检查点并通过 dev 工程检查后才能显式放行唯一盲测。
- 载体验收：`scripts/modern_model_preflight.py`，8B/14B 两领域均通过：零残差原生分段最大 logit 差 0，KV 与非零 LoRA 六 token 完整前缀对齐；实际证据在 `evidence/modern_benchmarks/`。
- BFCL Step 0入口：`scripts/modern_bfcl_smoke.py`、`src/dormant_kv/bfcl_env.py`；下方保留最初排障记录，最终以有效history-clean-v1回执为准。`checker-sanity.json` 只是官方已知答案重复判分自检，不能作为真实模型 20 条两次重跑验收。
- 上述早期模型运行因 EOS 重复进入可见历史已失效，不能使用其成功率或 determinism 结果放行。有效协议为 `history-clean-v1`；8B 干净重跑先派给 slot01，其他重跑按实际新回执判断。`runs/modern_benchmarks/invalidated-history-runs.json` 保存旧计划，不改写旧产物。真实模型重跑入口为 `scripts/modern_bfcl_determinism.py`。
- 有效8B/14B no-think冒烟分别3/25、4/25，解析率98.55%/97.73%；8B前20条两次重跑0翻转、全部token一致。按预设优先规则锁定8B。证据在 `evidence/bfcl_v4_mt/{8b-smoke,14b-smoke,determinism,base-selection}.json`，只有这些正确历史协议的证明可放行Step 1。
- `src/dormant_kv/benchmark_policy.py` 支持同一常驻本地模型生成与反思；`bfcl_env.run_episode(prefix_steps=..., reflection=...)` 验证回滚前缀复现同一可见状态，经验只注入触发步。`benchmark_pools.py` 只接受严格 train 翻盘支路，EOS 完整动作、wake/dorm 去重隔离与动作类均衡均在构造时约束。Step 1的dev Bare及初始三分片采集已完成；当前追加采集使用五槽。
- R1 采集入口 `scripts/modern_collect_bfcl.py` 会拒绝缺少 `history-clean-v1`、40 条实际重跑及零判分翻转证明的门控；`--limit 1` 用于真实训练任务的工程试运行，正式运行保持同一分片和种子复用已完成案例。最多三组反思种子、深度≤2，每五局原始数据单独回传 OSS。单题工程试运行和初始三分片均已完成，追加种子按固定五分片执行。首次完整扫描仅用一组反思种子；全局扫描结束且池不足才放行下一组种子。
- dev Bare分片入口为 `scripts/modern_eval_bfcl_bare.py`，同样先检查Step 0门控，只能读取dev，不提供test选项。原两卡各75条已完成。所有原始数据直接回传OSS，控制回执只包含计数与哈希。
- 闲置执行槽的软件准备入口为`modern_restore_planning_dependencies.py`：只从已验证OSS/Jindo依赖快照恢复到每worker独立的tmpfs目录，不读取场景/数据库、不加载模型，保持Torch/Transformers不变。不能将slot02原有RAM依赖路径当作其他pod已安装；以每worker的`deepplanning-ready.json`回执为准。
- DeepPlanning 官方源与五份数据库已归档，依赖与工具注册已通过（Travel EN/ZH各9、Shopping15）；本地规划循环已实现并通过合成任务检查，真实提交、15 条双次验收与 24 条/模型门控仍待完成。官方 Travel 默认 LLM 格式转换不得执行，不能调用付费 API。
- DeepPlanning scene提案脚本为`modern_propose_deepplanning_split.py`；私有提案在`runs/modern_benchmarks/deepplanning-scene-split-proposal.json`，指纹816328b4…，只读当前身份清单，原冻结清单e5a1784f…未动，须等待已有确认请求。slot01/04软件准备已实际通过，回执分别在`deepplanning-ready-s1/s4-job.json`；其worker RAM目录不能互换。
- DeepPlanning 仅身份复核发现中英文 120 个共享场景 ID 中，当前 38 个跨 train/test；已请求按共享场景重新冻结的明确授权。确认前不执行任何 DeepPlanning 任务正文；软件/工具注册检查可继续。不能把当前按语言独立零交集误写为场景隔离。
- 后续工程入口已补齐但尚未GPU执行：R2复用采集/池汇总脚本的`--round 2`，必须提供固定最终M¹；Playbook为`modern_build_playbook.py`，一次生成且只用冻结W1；最终组表和盲测放行为`modern_freeze_bfcl_finals.py`，九组评测为`modern_eval_bfcl_final.py`。59项相关CPU检查通过不能替代实际训练/最终评测。详见`evidence/modern_benchmarks/later-stage-implementation.json`。
- 最终汇总入口`modern_summarize_results.py`仅接收完整固定矩阵的已校验轻量回执，核对任务配对、载体指纹和同型H20后计算精确McNemar、20,000次任务Bootstrap和Holm36；DeepPlanning另计算配对分数置换。预设M²跳过不缩减36对统计族。它不读取测试正文，也不选择检查点。
- 每线九组全部两两比较共 36 对的统计族已在 dev 前冻结，见 `evidence/modern_benchmarks/statistical-protocol.json`。不可事后缩减比较族以改变显著性。
- 已完成400条R1裸根：47/400（11.75%），Base/Composite/Long-Context/Missing Functions/Missing Parameters分别23/0/21/1/2（每类80）；合法解析2180/2209。最长输入77738，117次请求超过名义40960位置。新实验KV评分仅开启与Bare相同的完整位置处理，不改模型/RoPE、不截断；历史默认检查保留。
- 全量R1裸根轨迹汇总入口`modern_bfcl_root_summary.py`只读取400条已缓存根结果，按类别汇总成功率、语法合法率及上下文统计；不新增模型调用、不改选基座或调参。
- Step 1的150条dev Bare已完成8/150，五类4/0/2/0/2，工具解析率819/836；轨迹分块完整OSS回读，证据`dev-bare.json`。初始运行中slot03/02/05负责R1逻辑分片0/1/2，slot01/04预采裸根缓存（现全部完成），入口`modern_prefill_bfcl_roots.py`。slot05缓存缺失在模型执行前失败，已从现有OSS恢复到Jindo并逐文件SHA校验，分片2使用v2新尝试续跑；不要重复下载HF模型。
- 数据池汇总/冻结入口为`scripts/modern_finalize_bfcl_pool.py`；不完整的全局扫描不能批准追加种子。训练准备为`scripts/modern_train_benchmark.py`和`benchmark_training.py`，尚未运行；六组匹配wake、固定逻辑batch、完整EOS CE与全词表Forward KL，不继承旧40步M²下限。
- 归档故障恢复：slot01预采85条后的首次SHA校验失败，原根轨迹仍在Jindo；3次事后比对一致。修复版已从85条缓存续跑并越过第一个新回传分块；slot04首批100条已完整归档，继续用`--min-index 0`预采其余R1根轨迹（指针`range_start=0`），完成项复用。`archive_chunk`现用项目tmpfs构建临时压缩包并最多3次全量回读重试。Step 1协调器仅对已识别的归档/传输/截止时限错误最多恢复2次，沿用同一模型、分区和种子，完成案例从缓存复用；其他模型错误仍报告，不作成功补采。旧失败回执保留。
- 新的Step 1协调器为`scripts/run_modern_bfcl_step1.py`：默认每600秒回收本轮回执，首次完整400题扫描结束且池仍不足时，按授权自动用五张保留H20执行下一反思种子，最多两次；冻结池或三轮耗尽后结束，不自动改门槛。它不重启旧后台进程、不操作旧科学归档。`modern_control.py`按Git提交和执行槽隔离最小运行源码（按当前提交显式列出必要模块），避免Jindo多卡共享目标文件的重命名冲突。首次slot01预采在源码安装时退出，未执行模型案例；保留失败回执后用独立槽目录恢复。
- 运维仍使用五张保留 H20 的 OSS mailbox；本机 `runs/modern_benchmarks/*-job.json` 指向具体计划。旧 ALFWorld 路径下仅追加新运维命令记录，不重启 A/B 历史科学流水线。

先读取两份新报告与 Step 0 状态，再通过 OSS 回收对应新任务回执；不要因单次超时重复启动。所有权重、数据库、原始轨迹及池只驻留 Jindo/OSS；Mac 仅保留代码、配置、轻量证据与恢复索引。清理后必须保留 `retrieval.json` 等下载回执；显式恢复旧缓存时 `collect(plan)` 根据 `local-cache-evicted.json` 回读，不能批量恢复历史原始数据。

## 跨模型实验历史入口（当前禁止重启）

模型A为预设回退Qwen2.5-7B-Instruct（HF Llama下载不可用，不等于已证明门控拒绝），revision `a09a35458c702b33eeacc393d103063234e8bc28`；B为Qwen3-14B no-think，revision `40c069824f4251a91eefaf281ebe4c544efd3e18`。统一H20、Torch2.6.0+cu124、Transformers5.2.0、原生CUDA SDPA，零付费API。两套资产已离线入库并完整回读；原四卡和第5卡的双模型零残差/连续6-token KV与非零LoRA预检均通过。

完整固定协议在本地`runs/alfworld/cross_model/protocol.json`，公开数值和摘要在`evidence/alfworld/cross_model/`。两个模型的Bare seen/unseen均已回收；unseen只做完成性核对，不查看其成绩作决策。train64门控A 6/64、B 12/64，均继续。R1先采256个官方train游戏，有效翻盘不足160条才扩至512。A已在授权扩采后冻结160/160池并启动四组匹配训练调度；B仍在采集。后续2×2四组共享同一wake顺序和逻辑rank种子；物理卡不足用严格全局batch梯度累积，最后检查点固定。M2只用新train cohort；seen/unseen各92局与Retail边界保持既定隔离。

历史里程碑（2026-12-08）：A的R1在1,778局获得160个触发状态，160/160冻结池、四组40步匹配训练已完成，实际wake顺序/种子/提示一致。经用户授权把421个未使用候选移交R2后，在588局上获得60个二阶触发状态，冻结60/60池。M²已完成固定40步，真实权重独立回滚keys/values异常元素均为0；FP32学习残差与FP64有效回滚载荷均归档回读。A六组seen/unseen各92局均完成，共1,104局；按独立模型完整固定矩阵放行统计，A已汇总，B未完成输出不读取。B继续原R1采集。证据在`A-r1-training-progress.json`、`A-r2-extension-progress.json`、`A-m2-training-progress.json`。以下带日期的过程记录是历史节点，以顶部2026-12-10状态和实际回执为准。

B动态采集交接已按用户明确授权完成。五张保留H20均已进入逐游戏动态队列，slot03/04各保留51局完整结果并OSS回读；仅重载本轮B actor/client，历史服务与平台占卡任务保留。详见`B-five-card-handover.json`及文末2026-12-09运行核验。

历史运行入口为`scripts/run_cross_model_initial.py`与`scripts/run_cross_model_pipeline.py`，另有`run_cross_model_infra_recovery.py`处理本轮临时存储故障。初始协调器与恢复助手均可回收OSS，现已使用逐job文件锁避免重复下载；后续协调器在初始阶段只调度。PID及状态在本地运行目录，继续前核实PID和OSS心跳，不能因单次读取超时重启或重复派发。后续调度代码已通过18项CPU协议/统计/恢复/派发检查，GPU训练已实际启动，最终训练产物与评测仍待验证。最终评测入口`cross_model_final_client.py`复用独立常驻模型，不终止旧模型服务。

R1采集的slot02在54/128任务后触发本地64GiB盘配额。临时动态库被ctypes映射后，即使文件名已删仍占空间；Jindo上也不能提前删除映射库（已实测清理ENOTEMPTY和退出SIGBUS）。修复为`cross_model_temp.py`给每个本轮actor分配独立Jindo PID目录，映射库保留至进程结束。纯基础设施三库冒烟完整退出0，本轮A actor重载并通过原预检后，将缺失74条分为37+37在slot02/05恢复。历史模型服务、缓存、平台占卡任务未变，原失败回执不改写。`partial-recovery.json`表达逻辑完成来源；训练池只采纳完整保存的任务，严格排除重复ID，零数据基础设施失败不计为模型失败。恢复助手仅处理已核实的临时存储故障，不新增GPU、不改变采集边界、不给失败模型补成功标签。恢复尚在进行。

只使用已保留slot01–05。第5张任务名`trace-h20-hold-20261207-slot05`，TrainingJobId为4602728（不是门户训练任务ID）；原四张名称/门户ID见下方。第5卡已接入OSS执行器，临时127.0.0.1启动面板及其本机进程已关闭。首次保留脚本因同时匹配torchrun父进程而拒绝发送信号，后续只读核实父子关系后沿用原四卡的直接脚本匹配方式，仅挂起PID105的24小时占位子进程，回执已完整回收；torchrun父进程与模型进程未被操作，平台GPU任务仍运行。不要向该占位子进程发送SIGCONT。各卡日志使用本项目OSS CLI读取，不依赖logs Cookie。旧执行器控制链接原定Dec9中午到期；现五卡均已追加独立执行器并切换新七日通道，未停止旧进程。新通道镜像进行中的B作业日志，并等待其完整上传回执后才接收新命令；任务产物同为七日限期。

[当前报告](../reports/alfworld_cross_model_llama31_qwen14b_results.md)。完成后再复算七项精确McNemar、任务级20,000次配对Bootstrap与分模型/分区Holm7，归档回读并同步GitLab与TRACE Base自身GitHub。原始轨迹、模型权重、私有控制链接与封存测试资料不得进入GitHub。

## 本轮收口完成后的接手入口

本轮固定27个H20整组92局队列全部完成（2,484局），9个完整MI308X队列直接复用（828局）。仅补训Generic LoRA，46步、r16/alpha32、lr1e-4、seed17、4wake+4generic；其余权重未重训。最终Generic LoRA SHA-256为`53f5025b897fa8f0b227058870b4675cbd9bc0936814dd29a4d5843d19420df4`，已上传并完整回读。

M²的三种子seen/unseen为45.29%±7.63%、50.00%±5.43%；Dormant LoRA为34.78%±8.63%、44.57%±8.63%。1D/1E推理均使用H20同型参照；跨MI308X/CUDA翻转与每个队列实际硬件已单列。Generic LoRA训练平台变化、同卡1/2个独立模型进程的延迟差异均明确披露，不把不同运行负载下的轨迹秒数当作严格提示开销。受控部署开销复用1F原18配置。

[完整ALFWorld收口报告](../reports/alfworld_closure_multiseed_playbook_results.md)包含三种子、Playbook、Offline SFT、支集消融及部署开销。统计证据在`evidence/alfworld/closure_multiseed_playbook/results.json`与`CUDA-execution-status.json`。WebShop最终报告为[已封存test-500结果](../reports/webshop_test500_blind_results.md)。旧`PAUSE_AND_RESUME.md`及Dec6暂停JSON原样保留，仅是历史记录，不能据此恢复旧MI308X队列。

只复算已有结果时使用本项目`.venv/bin/python scripts/summarize_cuda_closure.py`；它不调用模型。`scripts/archive_cuda_closure.py`回收项目日志并归档结果，不重跑测试。源代码、模型/数据指纹、归档SHA与公开脱敏规则见[复算说明](closure_reproduction.md)。不读取Retail独立测试，不启动下一轮训练、采样或评测。

四个既有任务`trace-h20-hold-20261207-slot01`至`slot04`按用户要求继续占卡，平台训练任务ID依次为5191947、5191949、5191948、5191946，不要与TrainingJobId/合约ID混用。GPU模型服务与OSS执行器常驻；原24小时占位子进程已单独挂起，防止自退，回执在`allocation-retention.json`。不要向该占位子进程发送SIGCONT；未来实验仅在用户新授权后派给现有执行器，真正释放卡须由用户明确要求停止平台任务。

## 多模型公共底座接手入口

已支持qwen3 / llama / qwen2配置对应的Qwen3、Llama-3.1、Qwen2.5；Residual KV父缓存slot数从张量推断，默认中性前缀仍32槽。`neutral_prompt_ids`支持alfworld / webshop / bfcl / scienceworld，按实际tokenizer构造完整chat并严格检查长度。

后续代码通过`dormant_kv.generation.prepare_generation_inputs`与`generate_with_cache`生成，统一处理位置推进、虚拟缓存偏移和checkpoint状态恢复。旧训练调用接口保持不变。使用示例与本地验收记录见[多模型底座说明](multimodel_kv_base.md)。本次工程结果不代表任何新实验效果；既有evidence/reports和封存数据不修改。

## WebShop W2-b 接手入口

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

运行根为`runs/webshop/stage2b_gap_aware_dorm/`，摘要在`evidence/webshop/stage2b/`。新dorm188条中Buy Now94，其余28/22/20/14/10；从现成1550候选选择，零采集。wake及所有训练配方不变，逐条匹配W2实际draws。

实际生产训练为各组`train/<group>/w00`；300条dev为各组`eval/s00-a00`至`s12-a00`。全部42作业结束，未重跑Bare或W2。数据/打包入口为`build_webshop_stage2b_pool.py`和`scripts/nebula/prepare_webshop_stage2b.py`；数值复算为`scripts/summarize_webshop_stage2b.py --stage train/dev`。部署代码仅在独立副本替换dorm固定校验摘要，其余训练/解码逻辑与W2字节一致。

[正式报告](../reports/webshop_stage2b_results.md) · [配对结果](../evidence/webshop/stage2b/paired-summary.json) · [逐题数值](../evidence/webshop/stage2b/dev-task-scores.json)。只复算已有归档，不自动重交任务、采集新数据或解封测试。以下W2/W1内容为历史阶段。

## WebShop W2 完成结果

| 组别 | 严格成功 | 成功率95%CI | 平均score | 均分95%CI |
| --- | --- | --- | --- | --- |
| Bare（W1复用） | 5/100（5.00%） | [1.00, 10.00] | 0.250726 | [0.1829, 0.3204] |
| Dormant KV | 7/100（7.00%） | [2.00, 12.00] | 0.103000 | [0.0483, 0.1647] |
| Unanchored KV | 0/100（0.00%） | [0.00, 0.00] | 0.000000 | [0.0000, 0.0000] |
| Dormant LoRA | 13/100（13.00%） | [7.00, 20.00] | 0.205524 | [0.1339, 0.2831] |
| Unanchored LoRA | 0/100（0.00%） | [0.00, 0.00] | 0.000000 | [0.0000, 0.0000] |
| Offline SFT LoRA | 16/100（16.00%） | [9.00, 23.00] | 0.213000 | [0.1383, 0.2927] |

两组无锚点均为0/100；Dormant LoRA相对无锚点的成功率收益经Holm10校正显著（p=0.00244）。Offline SFT严格成功最高16/100，但在线方法未显著优于该对照，所有训练组平均score均低于Bare。评测申请500卡，观测同时RUNNING峰值364卡，所有作业已结束。

[正式报告](../reports/webshop_stage2_results.md)包含完整训练门槛、10项预设比较、置信区间和六类动作行为。用户后续另行指定前不得启动W3、重跑dev或解封测试。以下为本轮实际执行方法，保留供复算，不是待执行指令。

## WebShop W2 复算入口

运行根目录 `runs/webshop/stage2_anchor_2x2/`。实际生产尝试为五组各自的 `train/<group>/w02`，每组有独立 `receipt.json`、冻结代码 SHA 与 OSS 回传入口。`w00/w01` 训练包从未提交；`preflight/w00/w01/w02` 为独立技术检查，不能当作正式训练结果。

五组分别为 Dormant KV（8 卡）、Unanchored KV（4 卡）、Dormant LoRA（8 卡）、Unanchored LoRA（4 卡）、Offline SFT+Rehearsal LoRA（8 卡）。所有组 seed17、47 步、精确188次 wake 暴露；带锚点组另188次 dorm 暴露，逐条匹配 wake 行号、顺序、生成种子（stride8），在线冻结裸教师，禁止 EMA。

中性前缀为合法 WebShop chat，恰好32 token，全部槽零 FP32 残差。实际8卡验证与裸模型原生分段缓存逐层相同且输出最大误差0；BF16整段前向与分段缓存数值不同，保留诊断数值。W2 独立生成入口由增长中的 attention mask 计算位置编号，并在推理期间关闭 HF 层检查点机制，避免位置不前进与生成缓存被丢弃；KV/LoRA多 token解码逐步等价测试通过。

读取训练进度：`.venv/bin/python scripts/collect_webshop_w2.py --stage train`。只有全部五组47步完成且有限、无持续空生成崩塌，才执行 `scripts/nebula/prepare_webshop_w2_eval.py`，该入口回读校验固定Step47权重并准备500条dev（每组100）评测。`scripts/nebula/submit_webshop_w2_eval.py` 每次提交均查询双池，采用合法1/2/4/8卡规格，最多500个独立单题actor；资源不足则保留队列待继续，不重复已提交任务。

参考合法率/KL门槛只记录，不阻断预设完整对照。训练和评测分别由 `scripts/summarize_webshop_w2.py --stage train/dev` 汇总，固定10项配对比较、20000次Bootstrap、seed17、精确McNemar、连续得分配对置换检验。复用 W1 Bare 5/100，不重跑 Bare，不打开测试，不启动 W3。

[执行报告](../reports/webshop_stage2_results.md) · [协议](../evidence/webshop/stage2/protocol.json)。以下 W1-ext 暂停状态是已归档历史，本轮用户已明确启动 W2。

## WebShop W1-ext 接手入口

在完全相同的 W1 协议下，从原 train 池排除已采 200 题后按 seed 17 固定扩采 1,200 题。280 张 MI308X 常驻、每卡连续 4–5 题；36 个作业全部 FINISHED，OSS 输出完整取回。没有重跑 dev，没有修改旧原始记录。

累计 train 根成功 **60/1,400（4.29%）**，平均连续得分 **0.205190**，138 个原失败任务严格翻盘。228 条原始候选按相同规则去重为 **188 条 wake**，从 1,550 个正常延续状态分层抽取 **188 条 dorm**。旧 19 条 wake 全部保留；dorm 从全部成功轨迹重新均衡抽样，原小池文件不变。

wake 中 search 为 **77/188（40.96%）**，Back/Next/Prev 为 **23/188（12.23%）**，Buy Now 为 **0**；dorm 六类各 31–32 条，购买锚点 32 条。该偏斜是后续实验的已知数据条件，不能当作已训练收益。

**W2 数据门槛已通过，当前仍暂停，不自动启动 W2。** 后续只有用户另行要求才启动；届时使用 `runs/webshop/stage1_ext_collect/frozen-pools/` 的新 188/188 池与 W1 原 dev 基线 5/100。不得误用旧 19/19 小池，不打开 WebShop test 或 Retail 独立测试。

[扩采报告](../reports/webshop_stage1_ext_results.md) · [池汇总](../evidence/webshop/stage1_ext/pool-summary.json) · [门控](../evidence/webshop/stage1_ext/gates.json) · [执行来源](../evidence/webshop/stage1_ext/execution-summary.json)。冻结对象在授权源仓的 `frozen-pools-oss.json`；公开快照不含原始提示和训练池。

以下 W1 内容是扩采前的历史归档，旧 19/19 门槛失败状态仅适用于原始 200 题阶段。

## WebShop W1 接手入口

新的网页购物交互基准复用 LEAFE 原生 1,000 商品环境和冻结 Qwen3-8B。完整 train/dev/test 为 6,310/100/500 个 ID，采集 200 个 train 任务，test 未打开。Mac 和 MI308X Linux 的观测、按钮和分数重放一致。

正式采用 no-think 贪婪、96 输出 token、15 步、2 步历史。前 10 个 dev 任务中，no-think 成功 1/10，短 think（512 token）为 0/10，后者 123/150 步因截断未解析。完整 dev 成功 **5/100**，平均 score **0.250726**，平均每局 **17.33 秒**。

train 根成功 **8/200**，2,576 次根/分支尝试后，14 个原失败任务严格翻盘，23 条原始候选去重为 **19 条 wake**，从成功分支正常延续步按 seed 17 均衡选取 **19 条 dorm**。wake 最大类别 search 为 6/19；当前核心限制为严格翻盘池不足 100 条。

**W2 不放行，未训练任何 WebShop 模块。** 用户需要再次指示才调整采集方案或启动新实验。禁止使用 WebShop test 与 Retail 独立测试弥补数据量；不得把部分得分当作严格翻盘。ALFWorld 阶段及 Retail 归档保持不变。

执行中主任务并发实测达到 284 张 MI308X；6 卡尾批被平台拒绝后，只将未执行的 6 个 dev 任务拆成 4+2 补齐。39 个有效主作业、290 个任务均取回 OSS 输出，本阶段远端任务全部终止。连接配置与原始数据留在授权环境。

代码入口：`src/dormant_kv/webshop_env.py`、`webshop_rollout.py`、`webshop_worker.py`，以及 `scripts/nebula/{prepare_webshop_job,launch_webshop_job,submit_webshop_cohorts}.py`。复算入口为 `scripts/{summarize_webshop_stage1,assemble_webshop_pools,finalize_webshop_stage1}.py`。完整 ID 清单与冻结池在授权源仓/运行目录；公开快照只保留数值和摘要。

[W1 报告](../reports/webshop_stage1_baseline_and_pools.md) · [逐任务数值](../evidence/webshop/stage1/cohort-results.json) · [门控](../evidence/webshop/stage1/gates.json) · [进度](../evidence/webshop/stage1/progress.json)

## Retail Stage 4-a 接手入口

**ALFWorld 阶段正式封口，Stage 3-d-4 为该阶段最终实验。** Retail Stage 4-a 已完成 Qwen3-32B 同源裸基线和数据池采集，本轮零训练。

- 开发验证 60/60 有效评分，成功 **24/60（40.00%）**；相对历史 MI308X 8B 的 19/60 为 +8.33 pp，McNemar p=0.424，任务 Cluster-Bootstrap 95% CI [−6.67, +23.33] pp，未显著；历史时限差异需保留。
- train_demo 54 题 × 2 seeds 共 108/108 有效评分，成功 **48/108**；全部 168 局完成技能标注。
- 严格主 wake / dorm 为 **10 / 10**。单步辅助 wake / dorm 为 **48 / 48**，其中包含主池 10 条；43 条完整续跑仅 10 条翻盘、33 条仍失败，5 条未测终局。
- 单步修正后由裸 32B 续跑，未持续注入特权规则。严格 40 条终局翻盘门槛未通过，**不启动 Stage 4-b 或其他下一轮实验**。Retail 独立测试继续封存。
- 百炼 qwen4-max 开启思考和 xhigh，用于评分、标注、hindsight 与纠错验收，本轮成功响应 388 次；学生及修正动作由本地 Qwen3-32B 生成。

[Stage 4-a 报告](../reports/retail_stage4a_32b_baseline_and_pools.md) · [最终汇总](../evidence/retail/stage4a/summary.json) · [数值结果](../evidence/retail/stage4a/cohort-results.json) · [接手说明](HANDOFF.md)

代码入口为 `scripts/nebula/mi308x_retail_stage4a.py`、`prepare_retail_stage4a.py`、`expand_retail_stage4a.py`、`retry_retail_stage4a.py`，以及 `scripts/retail_stage4a_controller.py`、`retail_stage4a_pools.py`、`retail_stage4a_supervisor.py`、`retail_stage4a_relabel.py`、`summarize_retail_stage4a.py`。`student_rpc.py` 增加明确的单次生成时限，`student_mailbox.py` 增加有界只读重试。

严格主池以 `summary.json` 的 `frozen_files.wake/dorm` 为准；`wake_step_verified` 包含严格主池，不能相加或直接作为终局成功数据。原始轨迹、完整思考、权重、平台任务回执与真实 OSS 地址留在授权环境，GitHub 只发布数值结果和轻量证据。208 个 GPU 任务尝试已结束，本地协调器也已退出。后续需要用户另行要求才启动实验。

本轮源码为实验完成后的归档提交；运行时的平台 Git 元数据沿用旧 main，真实 bundle 身份另有哈希，不能将发布提交当作所有尝试运行时的 Git SHA。发布对应关系见 GitHub 的 `evidence/retail/stage4a/publication.json`。

以下 ALFWorld 章节保留已封口阶段的方法与结果；历史“未启动／封存”描述是当时状态，最新状态以本节为准。

## 当前研究问题

能否把 Agent 从失败中得到的修正存进少量可回退的参数，并在正常交互状态保留冻结模型原有的行为？已封口的 ALFWorld 阶段以 Clean、Heat、Cool、PickTwo 四类任务检验这个问题。方法分三步。

1. **失败诊断与纠错。** 裸学生或当前学生模块在官方 `train` 任务上执行。失败后回退到决策前缀，采样有反思提示的替代分支。训练池只接收动作合法、动作有变化且最终成功的反事实修正。
2. **在线自蒸馏与休眠。** 冻结 Qwen3-8B。触发状态由带反事实经验的同源教师指导学生当前采样的 completion。成功分支中合法、无反思的正常交互步作为锚点，教师与学生使用同样的 prompt，约束学生回到裸模型的输出分布。两部分使用 completion Forward KL。
3. **迭代与回退。** 第一轮得到 M¹。挂载 M¹ 采集新的失败与修正，第二轮训练只在冻结 M¹ 上叠加零初始化的残差。部署检查点仍为 32 槽，回退记录可逐位恢复父缓存。Stage 3-c 验证了 M²→M¹ 的恢复。

## 实验账本

以下 ALFWorld 结果来自相同的 92 局 `valid_seen` 开发任务，任务族大小为 27 / 16 / 25 / 24，评测 seed 101。Stage 3 使用 MI308X 配对评测。组合 Oracle 使用任务族标签路由。

| 阶段 | 开发集成功数 | 实验发现 |
| --- | ---: | --- |
| 裸 Qwen3-8B | 13/92 | 开发参照 |
| Gate 1B-final 单族 Oracle | 38/92 | 已知任务族时，选择对应模块有效 |
| Gate 2 常驻拼接 | 19/92 | 朴素拼接下性能掉落 |
| Gate 2 Shared-Sink / Sink-Frozen 拼接 | 28/92 | 两个变体各为 28/92 |
| Gate 2 Pooled KV-34 | 32/92 | 单一池化 KV 对照 |
| Stage 3-a 无锚点 KV Step 16 / Step 32 | 23/92、20/92 | 182 条触发样本中 160 条是导航修正，训练后导航动作膨胀 |
| Stage 3-a 无锚点 Joint LoRA | 0/92 | 99.78% 生成动作为 `go` |
| Stage 3-b 锚定 KV M¹ / 锚定 LoRA | 40/92、41/92 | 触发与锚定各 182 条，两组共享冻结裸教师，交互动作恢复 |
| Stage 3-c 锚定 KV M² Step 36 | 47/92 | 继承 M¹，再加入新修正和旧样本回放 |
| Stage 3-d-1 无锚点 KV Step 46 | 15/92 | 184 次触发及调度与 Stage 3-b 对齐，去除休眠锚定流，`go` 占比升至 94.74% |

Gate 2C-v2 和 v3 在训练侧 LOTO 校准中分别 0/48、0/144 配置达到全部门槛，按阶段规则没有进入正式开发评测。相关负结果见 [v2](https://github.com/wwwloewww/trace_base/blob/main/reports/alfworld_gate2c_v2_results_2026-12-04.md) 和 [v3](https://github.com/wwwloewww/trace_base/blob/main/reports/alfworld_gate2c_v3_results_2026-12-04.md)。

### Stage 3-c 证据边界

- M¹ 在另选的 160 个官方训练游戏上取得 48/160 根成功，收集到 98 条合法二阶修正，其中 15 条为非导航动作。历史裸学生 18/128 属于另一批训练游戏。
- M² 每个训练步用 2 条新修正、2 条第一轮回放和 4 条正常交互锚点。Step 36 合法动作率 259/288（89.93%），末四步唤醒 KL 0.27179，均未达到自动门槛。人工授权仅覆盖该 SHA-256 的 Step 36 开发评测。
- M² 相对 M¹ 的 95% 配对 Bootstrap 区间为 [0.00, +15.22] pp，精确 McNemar p=0.0923。相对锚定 LoRA 为 +6.52 pp，区间 [−2.17, +15.22] pp，p=0.210。这两项比较都未达到 0.05 显著性水平。
- Stage 3-b 与 3-a 调整了触发暴露量，LoRA 另切换了教师。Stage 3-c 补做的无锚点 Step 16 与 Step 32 夹住了 M¹ 的触发暴露量，进一步的匹配对照由 Stage 3-d-1 完成。

完整数字和释义见 [Stage 3-c 报告](https://github.com/wwwloewww/trace_base/blob/main/reports/alfworld_stage3c_results.md) 与 [配对汇总 JSON](https://github.com/wwwloewww/trace_base/blob/main/evidence/alfworld/stage3c/paired-summary.json)。

### Stage 3-d-1 匹配触发暴露量消融

四卡无锚点组逐条复用 Stage 3-b ranks 0–3 的触发行号和采样种子。两组共用 184 次触发暴露、46 步调度、32 槽零残差初始化和冻结裸教师。无锚点组每步对四条触发样本的梯度求均值。Stage 3-b 结果直接复用。

同批 92 局开发评测中，带锚点组为 40/92，无锚点组为 15/92。配对 28 胜、3 负、61 平，差值 +27.17 pp，95% CI [+16.30, +38.04] pp，精确 McNemar p=4.65×10⁻⁶。无锚点组 `go` 占比为 94.74%，两目的地往返循环为 50 局，带锚点组分别为 84.15% 和 29 局。无锚点组合法动作率为 95.02%，表明不少无效导航循环由合法动作组成。最大分族点估计出现在 PickTwo，从 0/24 到 12/24。

结果达到预设判定线，支持休眠锚定在本次冻结训练流和开发队列上的独立贡献。证据来自单个训练种子。Stage 3-d-1 已收口，Stage 4 尚未启动，ALFWorld `valid_unseen` 与 Retail 独立测试继续封存。

实现对应 GitLab 提交 `9caec25813269bce0e6293db3c07477feb8452ec`。复算入口是该提交中的 `src/dormant_kv/train_lora.py --matched-wake`、`scripts/nebula/prepare_alfworld_stage3d.py` 和 `scripts/nebula/score_alfworld_stage3d.py`，依赖冻结的 Stage 3-b 训练包和开发轨迹。

[完整消融报告](https://github.com/wwwloewww/trace_base/blob/main/reports/alfworld_stage3d_anchor_ablation_results.md) · [训练摘要](https://github.com/wwwloewww/trace_base/blob/main/evidence/alfworld/stage3d_anchor_ablation/training-summary.json) · [配对统计](https://github.com/wwwloewww/trace_base/blob/main/evidence/alfworld/stage3d_anchor_ablation/paired-summary.json)

### Stage 3-d-2 自动门控修复与单轮合并数据对照

两组八卡训练复用冻结的 Round-1 182 条、Round-2 98 条与 182 条锚点。单轮 Pooled-280 按 seed 17 合并打乱，校验无重复键、无 family 标签、与锚点无重叠状态。其 82 步共消费 328 条触发和 328 条锚点，与 M¹ 46 步加二阶 36 步的累计优化预算一致。

M² 组只将原二阶残差学习率从 1e-3 下调到 5e-4。合法动作 260/288（90.28%），末四步唤醒／休眠 KL 为 0.28492／0.06651，梯度峰值 1.36696，空生成 0。唤醒 KL 未通过严格小于 0.25 的自动门槛，该组开发评测停止。Step 18 和 Step 36 的逐位回退均通过，修补例外元素数 0，恢复文件 SHA-256 与 M¹ 相同。

Pooled-280 的合法动作率为 93.75%，末四步唤醒／休眠 KL 为 0.10637／0.06806，梯度峰值 2.61845，空生成 0，五项门槛全部通过。Step 82 经同批 92 局开发评测成功 **35/92**，分族为 Clean 14/27、Heat 8/16、Cool 4/25、PickTwo 9/24。相对裸学生 22 胜、0 负、70 平，+23.91 pp，95% CI [+15.22, +32.61] pp，p=4.77×10⁻⁷。相对 M¹ 为 6 胜、11 负、75 平，−5.43 pp，95% CI [−14.13, +3.26] pp，p=0.3323。非显著差异尚不足以确认等效。

本轮未取得自动放行的 M²，自迭代相对单轮合并数据的增量优势仍缺少合格检查点的配对证据。Stage 3-d-2 按门槛收口，后续 Stage 3-d-3 的执行与结果见下文。

实现对应 GitLab 提交 `b4a8272644c2d2db45ac6a6108da86031f25944a`。入口为 `scripts/nebula/run_alfworld_stage3d2.py`、`scripts/nebula/score_alfworld_stage3d2.py` 与 `scripts/restore_alfworld_kv.py`，复算需要历史冻结运行包和相应授权资产。

[阶段报告](https://github.com/wwwloewww/trace_base/blob/main/reports/alfworld_stage3d2_results.md) · [数据清单](https://github.com/wwwloewww/trace_base/blob/main/evidence/alfworld/stage3d2_m2_gated_and_pooled/data-manifest.json) · [训练汇总](https://github.com/wwwloewww/trace_base/blob/main/evidence/alfworld/stage3d2_m2_gated_and_pooled/training-summary.json) · [配对统计](https://github.com/wwwloewww/trace_base/blob/main/evidence/alfworld/stage3d2_m2_gated_and_pooled/paired-summary.json)

### Stage 3-d-3 54 步 M² 自动门控与自迭代检验

本轮只新增一组训练，复用 Stage 3-c 的冻结 M¹、二阶 98 条修正、182 条回放与 182 条休眠锚点。每步仍为 2+2+4，训练 54 步，峰值学习率 7.5e-4，保存 Step 49 和 Step 54。实际日志验证第 49 步完整覆盖 98 条二阶样本，末四步二阶样本均来自第二轮。

**五项自动门槛全部通过。** 合法动作 392/432（90.74%），末四步唤醒／休眠 KL 为 0.19218／0.05635，裁剪前梯度峰值 1.38435，空生成 0。两个保存点均逐位恢复 M¹，例外修补元素为 0，恢复文件 SHA-256 与 M¹ 相同。

Step 54 在同批 92 局 valid_seen 开发评测中成功 **49/92（53.26%）**。Clean 21/27，Heat 8/16，Cool 8/25，PickTwo 12/24。相对 M¹ 为 11 胜、2 负、79 平，+9.78 pp，95% CI [+2.17, +17.39] pp，精确 McNemar p=0.02246。相对 Pooled-280 为 17 胜、3 负、72 平，+15.22 pp，95% CI [+6.52, +25.00] pp，p=0.00258。相对 LoRA 为 +8.70 pp，p=0.07681，相对历史人工放行 M² 为 +2.17 pp，p=0.72656。

开发合法动作率 98.42%，go 占比 82.06%，同一 go 连发至少三次为 3 局，往返循环为 23 局。本轮取得了自动放行且可回退的二阶模块，观察到高于 M¹ 和 Pooled-280 的开发成功率。两轮累计 100 步与 400 次触发暴露，Pooled-280 为 82 步与 328 次触发暴露，性能差异仍包含预算差异。五组比较的 p 值按单项报告，尚未作多重比较校正。历史 KL 尖峰的具体成因仍缺少独立控制实验。

实现对应 GitLab 提交 `ec0e58e26abb20cf2599d7376847ebfa3d072935`，入口为 `scripts/nebula/run_alfworld_stage3d3.py` 和 `scripts/nebula/score_alfworld_stage3d3.py`。本轮产物位于独立目录，旧归档继续复用。当前停在 Stage 3-d-3，独立测试继续封存。

[阶段报告](https://github.com/wwwloewww/trace_base/blob/main/reports/alfworld_stage3d3_results.md) · [冻结资产清单](https://github.com/wwwloewww/trace_base/blob/main/evidence/alfworld/stage3d3_m2_54step/data-manifest.json) · [训练汇总](https://github.com/wwwloewww/trace_base/blob/main/evidence/alfworld/stage3d3_m2_54step/training-summary.json) · [配对统计](https://github.com/wwwloewww/trace_base/blob/main/evidence/alfworld/stage3d3_m2_54step/paired-summary.json)

## 代码与证据入口

| 用途 | 文件 |
| --- | --- |
| ALFWorld 环境与基线执行 | [alfworld_env.py](../src/dormant_kv/alfworld_env.py)、[baseline.py](../src/dormant_kv/baseline.py) |
| 回滚分支采集 | [counterfactual.py](../src/dormant_kv/counterfactual.py)、[collect_alfworld_nebula.py](../scripts/collect_alfworld_nebula.py) |
| 载体与训练 | [residual_kv.py](../src/dormant_kv/residual_kv.py)、[train_lora.py](../src/dormant_kv/train_lora.py)、[online_distill.py](../src/dormant_kv/online_distill.py) |
| Stage 3-a / 3-b 训练打包 | [prepare_alfworld_stage3a.py](../scripts/nebula/prepare_alfworld_stage3a.py)、[prepare_alfworld_stage3b.py](../scripts/nebula/prepare_alfworld_stage3b.py) |
| Stage 3-c 条件冻结、评测与评分 | [stage3c 运行脚本](../runs/alfworld/stage3c/)、[配对汇总](https://github.com/wwwloewww/trace_base/blob/main/evidence/alfworld/stage3c/) |
| 逐位回退 | [restore_alfworld_kv.py](../scripts/restore_alfworld_kv.py) |

`evidence/alfworld/` 保存原本位于 `runs/alfworld/` 下的选定结果汇总，其中锚点溯源逐条记录已省略。归档脚本保留原路径和流程，复算时应从有权访问的运行归档恢复其输入。根目录中的旧报告可能引用历史提交、对象路径和平台任务，阅读时以本目录的可访问证据为准。

## Retail 历史结果

早期方案从开发轨迹提取能力，由教师构造知识包和示范，再训练连续软提示。D2 的 Bare 不思考、Compact 不思考、Bare 思考和 Compact 思考依次为 14/60、15/60、26/60、22/60。思考组同时改变了解码和输出预算。D5-v2 使用同硬件 MI308X 裸基线 19/60，Skill B 第 10 步 KV Prefix 为 16/60、LoRA 为 13/60、Soft Prompt 为 13/59 已评分，最终范围 13–14/60。三个载体均未满足总成功率和目标技能同时改善的续训门槛，项目由此切入 ALFWorld。

## 快照范围

快照以给另一模型阅读和接手为目标，包含工作区最新代码和小型研究资料。权重、训练轨迹、原始日志、缓存、私有连接配置、人员权限及独立测试资料均留在原环境。平台脚本保留工作流程，示例化的地址、队列和存储对象需要使用获准环境的配置。GitHub 快照独立成历史，源仓库的未提交工作仍在原工作区。

### ALFWorld valid_unseen 一次性盲测

六组冻结模型完成同一官方有效四族队列 92 局盲测，模型 revision、推理配置和初始环境逐任务匹配。仅解封 ALFWorld valid_unseen，Retail 独立测试继续封存。

| 模型 | 成功 |
| --- | --- |
| Bare | 15/92 |
| Unanchored-KV-46 | 14/92 |
| M¹ | 35/92 |
| Dormant-LoRA | 50/92 |
| Pooled-280 | 39/92 |
| M²-54step | 46/92 |

七项预设比较使用任务级 Bootstrap 20,000 次、seed 17 和精确 McNemar，并附 Holm 校正。M¹ 相对无锚点组提高 22.83 pp，Holm 总体校正 p=0.0001166，锚定收益在未见任务上成立。M² 相对 M¹ 提高 11.96 pp，原始 p=0.02660，Holm p=0.07981；相对 Pooled-280 提高 7.61 pp，Holm p=0.33414。M¹ 低于 LoRA 16.30 pp，Holm p=0.01040。M² 低于 LoRA 4.35 pp，Holm p=0.52347。M¹、M² 相对裸模型分别退化 6 局、5 局，未复现零配对退化。完整报告列出队列资格审计、配对回退数、行为变化及训练预算差异。当前停在盲测汇总，Stage 4 尚未启动。

实现对应 GitLab 提交 `5cc50f9ad9125f2bd7e4078eaeb56241f8588f4f`。分区选择默认仍为 valid_seen，本轮显式传 valid_unseen。复算脚本为 `scripts/nebula/run_alfworld_unseen_blind.py` 与 `scripts/nebula/score_alfworld_unseen_blind.py`。

[盲测报告](https://github.com/wwwloewww/trace_base/blob/main/reports/alfworld_valid_unseen_blind_results.md) · [配对汇总](https://github.com/wwwloewww/trace_base/blob/main/evidence/alfworld/valid_unseen_blind_eval/paired-summary.json)

### Stage 3-d-4 LoRA 对称锚定消融与 ALFWorld 封口

valid_seen 上，支持锚定提高成功率，差值 +44.57 pp，p=9.09495e-13。

valid_unseen 上，支持锚定提高成功率，差值 +54.35 pp，p=1.77636e-15。

- valid_seen，KV 无／有锚点 15/92 → 40/92，LoRA 无／有锚点 0/92 → 41/92。
- valid_unseen，KV 无／有锚点 14/92 → 35/92，LoRA 无／有锚点 0/92 → 50/92。

历史 EMA 组与本轮冻结教师组的暴露和调度仍不同，教师切换的独立贡献尚未完全隔离。ALFWorld 阶段正式封口。

实现对应 GitLab 提交 `d24b5d5feb1834babc561ae682382dad653a0452`。入口为 `scripts/nebula/run_alfworld_stage3d4.py` 与 `scripts/nebula/score_alfworld_stage3d4.py`。

[封口报告](https://github.com/wwwloewww/trace_base/blob/main/reports/alfworld_stage3d4_lora_anchor_ablation_results.md) · [训练汇总](https://github.com/wwwloewww/trace_base/blob/main/evidence/alfworld/stage3d4_lora_anchor_ablation/training-summary.json) · [配对统计](https://github.com/wwwloewww/trace_base/blob/main/evidence/alfworld/stage3d4_lora_anchor_ablation/paired-summary.json)


### A线扩采修订（2026-12-07 用户授权）

保留冻结协议的原512个R1及256个R2身份；新独立扩采清单覆盖剩余1,687个官方四族train，A的R1最多2,199个游戏，R2仍严格保留256个，seen/unseen均零交集。清单与附加游戏包先上传OSS完整回读，再派发逐游戏任务。`cross_model_extension.py`验证冻结清单SHA，`run_cross_model_extension_collection.py`使用已有slot01/02及共享slot05，不申请GPU。目标160；未耗尽全部R1时不得以小池开训。若耗尽后100–159条，则全数保留，用ceil(n/4)步跑完整1epoch，最后部分批次不重复、不丢样，wake/dorm仍1:1，四组wake行号/种子一致。B线原协议不变。当前相关检查22项通过；远端扩采已完成并实际进入训练，见最新里程碑。


扩采已完成（2026-12-08）：1,778局、145个翻盘游戏、160个触发状态；160条wake与160条dorm已冻结，四组40步训练均已完成，三卡进入R2采集。详细数字、文件SHA和来源归档见上述最新里程碑及`A-r1-extension-progress.json`；256个R2游戏未参与R1。


逐游戏派发优化已通过22项本地协议、覆盖及并发检查：仅在上条作业已经OSS归档并完整回读、没有其他待完成命令且心跳仍新鲜时，允许不等待陈旧的running心跳刷新为idle即派发下一条；A扩采派发循环缩短到5秒，并仅在新增归档回执时重新解析训练候选，人工检查仍为10分钟。改动前，三张A卡最近20次作业的计算结束至下次派发间隔中位数约32–34秒。部署后已实测三张A卡的等待中位数约6秒（原约32–34秒），原始配对间隔与样本数见`dispatch-latency.json`；仅指任务之间的派发等待，不把它当成模型推理吞吐或实验效果提升。不改变游戏集合、局部种子、模型、回滚或训练配方。


本轮后续进度（2026-12-08）：A的R2首160个全新train游戏已完整归档，严格去重二阶翻盘11条，来自10个游戏；不足60条门槛，已按原协议扩至预留256局。只在空卡期间提前执行原定最终检查点评测，M¹和Unanchored KV的seen各92局已归档，评测结果不参与调参或采集决策。未启动M²。证据见`A-r2-initial160.json`。

控制通道续接准备：旧四卡的控制签名于2026-12-09中午到期。新增`cross_model_resident_executor.py`使用独立锁与新邮箱，必须等旧作业的完整上传回执出现后才接收新命令；等待时只镜像该作业日志，不发出任何进程停止信号。新签名只允许更新相同slot及对象端点。`prepare_cross_model_control_renewal.py`已生成七日限期私有控制包并OSS回读；准备阶段尚未部署；后续已完成五卡切换，详见下段。三项续接边界检查与两项派发并发检查通过。该工程准备不代表远端续接已经成功。


最新完整二阶采集与控制续接（2026-12-08）：A的R2全部256局、16个分片均已归档回读，23个严格去重翻盘状态来自21个游戏（按游戏计8.20%），同成功分支合法非导航锚点候选150个。未达60条原定门槛，M²未开训、未降低标准；已请求用户确认是否将剩余421个未使用的官方train游戏从未执行R1候选移交R2，回复前不扩采。已有四个最终R1检查点继续按原ID进行seen/unseen固定评测；仅核对完成性，不汇总盲测成绩作决策。`A-r2-max256.json`保存完整不足门槛证据。

五张H20的新控制通道已实际启用，证据`control-renewal.json`已OSS归档完整回读。首卡只读探针确认旧执行器PID155与本轮模型actor仍存活，新通道成功回传；三、四卡的新侧进程持续镜像原B采集，尚未执行任何交接终止。独立锁避免双重接单，必须等旧作业完整上传后的本地receipt出现；本地逐slot只有一条待完成计划的锁仍生效。新控制签名约七日有效，支持只更新同slot/同对象路径的签名，不打印或发布链接；旧执行器及GPU占位不动。后续续签可从任一空卡经项目私有通道原子更新共享Jindo控制文件，不必停止模型服务。B的主动actor/client交接授权仍待回复，此次续接没有绕过该限制。


A线R2扩展修订（2026-12-08 用户明确授权）：将未执行的421个原R1候选移交R2，实际R1固定为已归档1,778局，R2由原256局扩为677局。新角色清单`A-r2-extension-frozen.json`在新增采集前OSS归档并完整回读，原协议及原R1清单不改写；此修订撤销那421局的R1候选角色，`candidates()`对R1/R2均按新角色清单校验，允许集合也严格零交集。seen/unseen与Retail边界保持不变，B协议不变。原额外官方游戏包已在slot01/02/05验证安装，不重新生成环境。

执行入口`run_cross_model_r2_extension_collection.py`使用已有三卡上的固定M¹逐游戏扩采，保留模型revision、seed101及回滚配置。达到60条后不再派发新游戏，等待已启动作业完整归档后才放行冻结二阶池与M²训练；若677局全部耗尽仍不足60，继续记协议决策需求，不自动降量开训。`run_cross_model_pipeline.py`加入扩采收尾屏障，防止达到60的瞬间抢先冻结。相关CPU协议、曝光、覆盖和并发检查28项通过。清单已冻结，新扩采已在slot01/02/05实际运行。后续本地协调器仅为加载新屏障而重载，远端模型、B采集及GPU任务均未停止。实际点时进度与完整归档来源见`A-r2-extension-progress.json`，不能把采集中状态当作M²已开训。


M²训练实际收尾：A二阶池60/60，588个来源游戏、53个翻盘游戏，均完整OSS回读。40步下限使wake_r2实际曝光80次（1.3333epoch，全部60行覆盖），其余三个流各80次；不把“约1.1epoch”写成实际值。两次授权的数据角色SHA及最终子权重/回滚载荷SHA已记录。`A-m2-training-progress.json`包含独立逐比特回滚复算与实际流曝光；当前三卡自动继续固定全组评测，B两卡采集不动。仍须完成两模型全部阶段、固定统计及最终双仓发布，不能以A训练完成宣告整个目标完成。


A固定评测执行收尾（2026-12-08）：12个模型组/分区队列各92局，共1,104局，含直接复用Bare184局；新增非Bare40分片共920局均退出0并OSS完整回读。实际task身份、seed101、固定revision与预设队列逐项匹配，证据`A-fixed-evaluation-completion.json`仅含完成性与文件指纹，不汇总成功率。A数据角色/池/检查点索引已独立打包OSS回读，详情在本地`A-fixed-completion-archive.json`。旧统计入口曾临时要求两模型共同完成，现已按用户“两条线完全独立”要求修正为按模型完整矩阵放行。使用`--model A`仅分析A，并写`A-results.json`；默认无参数仍要求两模型均完成，才写合并`results.json`。未降低任何单模型固定矩阵完整性或盲测隔离门槛。三张空卡按用户要求保留，B原两卡继续采集，其主动actor/client交接许可仍待回复；未终止B进程。全目标仍未完成。


A预设配对统计（2026-12-08，完整六组后一次汇总）：seen/unseen各92局，Bare11/14，Unanchored KV10/16，M¹15/21，M²22/28，Unanchored LoRA0/0，Dormant LoRA18/44。LoRA休眠锚定Holm7 p为5.34e-5与7.96e-13，重现无锚LoRA约99.5%导航占比坍缩及锚定救援；M¹相对无锚KV均+5.43pp，均未校正显著。M²相对Bare为+11.96pp（seen，Holm7 p=0.04431）、+15.22pp（unseen，p=0.06450）；相对M¹均+7.61pp，均未显著。unseen M²显著低于Dormant LoRA17.39pp（p=0.01860）。M²相对Bare仍有seen2局/unseen8局配对退化，不能声称零退化。只支持部分假设，不宣称KV整体最优或完整跨模型规律已确认。

`A-results.json`保存总体、四族、首动词/循环和全部预设配对统计，20,000次任务级Bootstrap、seed17、各split七项总体Holm校正。`A-analysis-archive.json`已OSS完整回读。此次只将统计放行范围从跨模型绑定改为独立已完成模型，不调整样本、超参数、分片、检查点或检验方法；B继续原协议。默认全模型统计与最终归档仍待B完成，勿把A阶段结果当作整个目标完成。


B五卡交接授权（2026-12-08）：用户已明确“授权”在游戏边界结束本轮slot03/04的B actor/client，以将剩余游戏分给五张已有H20。两端dry-run均验证脚本SHA与唯一目标；交接监视器已实际启动，等待当前完整游戏后写计划重分片标记。旧模型服务、缓存、执行器、GPU平台任务均不操作。此前“待交接许可”描述是历史状态，当前已获授权。

动态调度改为逐卡登记：某一旧队列先完整归档，即允许其未完成游戏先占空卡；另一个尚未交接队列的全部待处理ID继续锁定，不会重复采集。仍保留原first256→条件512、模型revision和任务局部seed101，复用常驻模型。派发循环5秒，六项队列隔离/并发检查通过。新协调器已实际重载；当前运行状态见下方2026-12-09核验记录。

B五卡采集交接完成（2026-12-09）：已按明确授权重载本地动态协调器；slot03/04均在完整游戏边界交接，各51局旧结果已完整OSS回读，两端归档SHA见`B-five-card-handover.json`。slot01–05现均运行逐游戏动态采集，五卡日志均有实际分支推进。已归档122/256局，后续逐局完成、归档并领取新任务；未完成游戏才重新排队，不重跑完整游戏。保持原first256→条件512、局部seed101及固定回滚配方。平台占卡任务和历史服务保留，未新增GPU。

B首批门槛核验（2026-12-09）：原定256个官方train游戏均完成并完整OSS回读，得到105条去重严格0→1触发状态，低于160条训练门槛。按原授权与冻结清单自动扩至512局，五张保留H20均已实际推进r1b动态任务。未提前训练、未更改样本门槛、数据角色、模型revision、局部seed101或采样配方；未查看B最终评测分数。数值与源归档SHA见`B-r1-initial256.json`。

## 2026-12-10 收尾与下一轮选型边界

A正式封口；B因主实验转向现代多模态/Agent基准，于第一轮扩采阶段主动暂停收尾。B最终365局完整采集、184局Bare评测和64局门控，首256局105条严格翻盘保留；280份源归档已完整回读并建立OSS索引。五个B actor/client均退出，五张H20按用户最新要求持续保留，不释放。`B-user-closure.json`运行标记已阻止四个原调度入口重启，全部原本地采集/训练协调器已退出；收尾协调器只停止本轮B模型与回收结果。主动中止不计模型失败。

当前单卡H20轻量探针4.52秒完成：Transformers5.2原生VLM类支持，2层FP32图文32-token缓存/M-RoPE+32最大误差1.788e-7，DeepStack不覆盖前缀；没有KVM、浏览器或容器运行时，但有CAP_SYS_ADMIN且namespace探针成功。实际嵌套容器未验证，不能误报平台禁止。详见[决策报告](../reports/h20_multimodal_benchmark_probe.md)与`evidence/probe_multimodal/`。未下载新大权重或基准资产、未运行新基准或训练。

**下一步必须等待用户选择基准与模型。不得根据A成绩重启B、不得默认下载VLM或开始适配后的大规模实验。Retail独立测试和历史封存归档继续禁止触碰。**

## OSS主存储与本机清理

2026-12-10已将权重和中间数据补齐OSS并清理本机缓存，按原文件逻辑大小累计57.15GiB。660份SQLite与runs下实验权重文件已清空。代码、配置、报告、轻量恢复索引保留；上游小测试夹具不属于实验权重。具体校验边界及恢复总索引见[存储报告](../reports/oss_storage_check_2026-12-10.md)。旧任务读取应先按OSS恢复索引按需取回，不因本地缓存已清理而重跑实验；cross_model_control.collect显式收集已清理任务时支持重新验证并恢复缓存。

- 新增R1训练调度：`run_modern_bfcl_training.py`先等待Step 1状态为frozen且池归档完整回读；`modern_prepare_bfcl_training.py`生成不可变的六组spec。现有五槽按空闲动态分配六组训练和一次Playbook，固定逻辑batch不变。失败科学训练不自动重跑；该调度器不启动R2或盲测。

- pass0三分片400条及81块OSS归档已结束。第一次池汇总读到399条状态索引；只读诊断确认缺失项已有唯一completed.json（a2b5d201…），属于索引缺失。池汇总入口现在仅允许从身份严格匹配的现存completed记录恢复缺失索引，不新增模型采样、不合成结果，保留来源SHA。另已分离failed_episode与parent_manifest变量，防止后续反思覆盖R2检查点身份。

- pass0恢复汇总完成，证据`r1-pass0.json`：20翻盘任务、21W/124D候选，未达160W，剩余333个失败任务。第一追加种子pass1已发布5个分片（`bfcl-r1-pass1-shard0..4-job.json`），不得提前把候选计作冻结池。采集协调器原实例因索引不一致自行退出后，新实例PID记录仍以`bfcl-step1-coordinator-process.json`为准；稳定GPU600秒检查，短池汇总30秒交接。

- 协调器已修复跨种子轮次推进：若pass1指针已存在，必须继续检查pass1完成和准入，不能每次从pass0提前return。新增运行中及完成后两项检查通过；仅重载本目标本地协调器，不影响五槽远端采集和占卡。

- DeepPlanning真实Step 0入口：`modern_planning_step0.py --data-root <获批版本目录> --split-decision <确认回执> --phase sweetspot|determinism --model-size 8B|14B`。确认回执须绑定完整split SHA并来自明确用户切分决定；缺失时在任务文件读取之前拒绝。不得自行生成确认回执或执行此入口来代替用户回答。
- `benchmark_planning_data.py`仅从固定归档提取当前获准角色的当前场景，源SHA及提取清单冻结；不解出其他场景。官方缺省表保留缺省，不补造数据。任务文件必须与冻结角色身份及顺序完全一致。
- 规划Step 0的工具/最终上限为256/1024，短思考总1536；短思考需8B低于8%且14B低于5%的已完成no-think证据。确定性用冻结R1清单前15条各2次，甜区每类前8条，共24条；单次任务进程最多加载一次既有模型。已完成缓存只复用，不重新生成完整实验。
- 新入口尚无真实GPU/数据库验收。59项相关检查包括6项新增合成归档/角色用例；不能据此宣称DeepPlanning基线或门控已完成。官方工具和裁判详细日志只留远端并进OSS，工具调用历史避免原始markup与结构化call重复，未闭合思考不进入正常历史。

- DeepPlanning双次判分对比使用all_constraints、程序分、逐约束布尔向量及购物计数，不把官方报告中set转list的顺序当作判分翻转；完整token序列哈希另行记录，不放宽真实约束差异。

- 第一追加种子pass1已完成333条、68块回读，新增1个翻盘任务/2W/2D。跨轮候选23W/126D，下一步只监测pass2；最多三次反思扫描，耗尽仍未达标时保持真实失败并报告，不自行降低准入、扩任务或加第四种子。

- 最后种子pass2已完成332条，新增4个翻盘任务/5W/19D；三轮总共1065个task-seed记录、2017次回滚尝试，仍只有400个独立R1任务。Composite的80题裸根与三轮翻盘均为0，不能通过删除这类题使准入达标。完整OSS索引SHA为bea8bc7256f401fe418f3568913052b802c830323624d8f72daa610d24cc648f。

- 下一步协议决定的可审阅方案见`docs/bfcl_admission_decision.md`：A为已有14B保持160W目标重做R1准入；B为明确授权28W/28D小样本探索、每组7次更新。均未执行，不能从此说明推断已授权。
