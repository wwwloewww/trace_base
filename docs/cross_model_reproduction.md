# H20 跨模型固定协议（进行中）

本阶段从代码底座 `6000047624e87b607bf351655671505ae180ccf6` 独立开始。模型A按预案回退到 Qwen2.5-7B-Instruct，模型B为 Qwen3-14B no-think。旧 Qwen3-8B / WebShop 收口记录保持封存，Retail 独立测试不得读取。当前公开记录不代表训练或最终评测已经完成。

固定目标为每模型六组：Bare、Unanchored KV、Dormant KV M¹、Dormant KV M²、Unanchored LoRA、Dormant LoRA。统一 NVIDIA H20-141GB、Torch 2.6.0+cu124、Transformers 5.2.0、BF16、原生 CUDA SDPA；零付费模型 API。模型与中性前缀身份见轻量证据。

## 数据与运行入口

Bare seen/unseen 各92局只收集一次；unseen成绩不进入调度、筛选或训练决策。train前64局仅用于既定止损检查。R1先固定256个独立train游戏，翻盘不足160条才扩到512；首批在原两卡运行，扩采在该模型两卡与共享第5卡分为86/85/85个游戏。两模型的游戏身份可对照，轨迹、反思和训练池独立生成。R2使用与R1及评测集零交集的新160–256个train游戏。

仅使用当前已保留五卡，不查询或追加GPU。先检查本地运行目录的PID并核实实际进程和OSS心跳，再决定是否恢复：

```sh
.venv/bin/python scripts/run_cross_model_initial.py
.venv/bin/python scripts/run_cross_model_pipeline.py
.venv/bin/python scripts/run_cross_model_infra_recovery.py
```

这三个入口分别负责初始评测/采集、后续固定训练/评测、已核实临时盘故障的缺失任务恢复。它们是长期协调器，不应重复启动。进程锁、逐卡派发锁与逐作业回收锁共同防止重复工作；单次观察超时不能作为重启依据。任务状态和日志以OSS回传及完整回读SHA-256为准。公开仓库不含平台认证、原始任务/轨迹、训练池、模型、签名控制链接；执行需要授权源项目的运行资产。

为在A收尾后利用空卡，已实现B逐任务动态队列`run_cross_model_dynamic_collection.py`，但交接前不启用。`cross_model_yield_after_game.py --dry-run`先核实精确本轮actor/client及完整游戏数；实际交接等待当前游戏结束，只重载这两个本轮B服务，不触碰历史Qwen3-8B服务、权重、执行器、占位进程或平台GPU任务。所有完整任务与失败/迁移回执保留，未完整保存的游戏才重新排队；嵌套逻辑恢复验证原队列的完整覆盖与零重复。后续每个游戏独立归档，模型在每卡首次加载后常驻，避免大分片尾部阻塞空卡。模型、任务集合、任务局部种子、解码、回滚上限及扩采条件不变。

若某模型在固定最大采集量后仍达不到训练池下限，调度器记录`needs_protocol_decision`并继续另一模型；这不代表该路线完成，不降低门槛，也不强行训练。需要用户明确调整协议后才推进受阻路线。

## 固定训练与验收

R1冻结160–200个去重翻盘触发状态；dorm精确等量，严格来自选中wake对应成功支路的非触发正常交互延续步，排除wake状态，教师不加提示。先确定wake与来源支路，再分层选dorm，不能引入未选支路来补齐锚点。

四组共享相同wake行号、顺序和逻辑rank生成种子。KV为32槽全零FP32残差，lr=2e-3；LoRA为r16/alpha32，lr=1e-4。精确1epoch（40–50步），冻结裸教师、EMA=0、skip_tokens=0、完整completion Forward KL、warmup4、余弦最低0.1、梯度裁剪1.0。单卡通过严格逻辑rank梯度累积保持4wake或4wake+4dorm全局batch，不能增加样本暴露量来补偿卡数。

M²使用冻结BF16 M¹和全零FP32增量；每步2个R2 wake、2个R1 replay、2个R1 dorm、2个R2 dorm，lr=7.5e-4，40–54步。保存固定最后检查点；最终child减去float64有效残差后，必须逐比特恢复parent，keys/values例外均为0。不得按开发分数挑步或改配方。

只在预定全部队列完成后读取最终配对分数：

```sh
.venv/bin/python scripts/summarize_cross_model.py
.venv/bin/python scripts/archive_cross_model.py
```

总体与四族成功率、动作分布和循环指标均按相同92个任务配对；七项比较使用双侧精确McNemar、20,000次任务级配对Bootstrap（seed17）和每模型/每分区独立Holm7。Bare结果直接复用。归档脚本另核验实际训练draws四组一致，而非只比较计划参数。

## 临时盘故障处理

TextWorld每次环境创建复制约42MB动态库。ctypes仍映射时，POSIX删除不会释放背后磁盘块；在Jindo/FUSE上提前删除映射库还可能导致目录清理错误或SIGBUS。当前适配给每个本轮actor分配独立Jindo PID目录，保留不同库副本至进程退出；不改变共享库字节或游戏动态。

故障尝试的receipt和原始归档不改写；只恢复未完整保存的task ID。`partial-recovery.json`单独表达逻辑完成来源，严格检查全队列覆盖与零重复，零数据基础设施失败不计为模型失败。仅精确识别本轮失败/空闲actor后恢复，不操作历史Qwen3-8B服务、权重或平台占卡任务。临时库目录只能在对应进程已退出后回收，不能因文件名为临时文件就提前删除。

代码及进度同步仍按本项目GitLab与TRACE Base自身GitHub对应执行；训练检查点、原始轨迹、私有控制能力和封存测试资料不进入Git。


## 用户授权的A线扩采修订

A的512局只得到45条严格翻盘，用户于2026-12-07授权：保留原冻结256个官方四族train专供R2；A的R1可继续使用其余全部官方四族train（原512+新增1687=2199），与R2及seen/unseen保持零交集。原协议文件不改写，独立冻结扩采清单与游戏资产，并先完成OSS全量回读。启动入口`cross_model_extension.py`及`run_cross_model_extension_collection.py`；只使用已有五卡中A的两张主卡和共享第5卡，B继续独立采集。目标160条；仅当2199个R1游戏全部完成且最终翻盘100–159条时，允许全部样本冻结并完整1epoch训练。最后不满4条的wake与等量dorm作为实际部分批次，按活跃样本数平均梯度；不补重复样本、不丢尾部，四组wake顺序和logical-rank种子仍一致。该例外不适用于B。新增行为只依据train翻盘计数，不查看任何盲测成绩。


逐游戏队列使用5秒派发节奏；人工观察仍10分钟。只有存在新鲜心跳、上个command已有完整OSS回读证明且没有未完成command时，才可在旧running心跳尚未变idle期间提交下一条。派发锁继续阻止不同协调器覆盖同一卡。原始采集和训练参数均不改变。


A线R2扩展修订（2026-12-08 用户明确授权）：将未执行的421个原R1候选移交R2，实际R1固定为已归档1,778局，R2由原256局扩为677局。新角色清单`A-r2-extension-frozen.json`在新增采集前OSS归档并完整回读，原协议及原R1清单不改写；此修订撤销那421局的R1候选角色，`candidates()`对R1/R2均按新角色清单校验，允许集合也严格零交集。seen/unseen与Retail边界保持不变，B协议不变。原额外官方游戏包已在slot01/02/05验证安装，不重新生成环境。

执行入口`run_cross_model_r2_extension_collection.py`使用已有三卡上的固定M¹逐游戏扩采，保留模型revision、seed101及回滚配置。达到60条后不再派发新游戏，等待已启动作业完整归档后才放行冻结二阶池与M²训练；若677局全部耗尽仍不足60，继续记协议决策需求，不自动降量开训。`run_cross_model_pipeline.py`加入扩采收尾屏障，防止达到60的瞬间抢先冻结。相关CPU协议、曝光、覆盖和并发检查28项通过。清单已冻结，新扩采已在slot01/02/05实际运行。后续本地协调器仅为加载新屏障而重载，远端模型、B采集及GPU任务均未停止。实际点时进度与完整归档来源见`A-r2-extension-progress.json`，不能把采集中状态当作M²已开训。


独立模型分析入口：两个模型独立执行，某模型的全部六组seen/unseen固定队列完成后，可运行`.venv/bin/python scripts/summarize_cross_model.py --model A`（或B）。该模式只读取已完成模型的输出，写`A-results.json`/`B-results.json`及阶段报告，不创建全局最终`results.json`，不改变另一模型配置。无参数运行仍要求两模型均达到终止状态，汇总完整总表。单模型未完成、仅部分分片完成或needs_protocol_decision均拒绝分析。六项统计与门控检查通过。A已按该入口汇总；复算不是重新采样。


B五卡交接授权（2026-12-08）：用户已明确“授权”在游戏边界结束本轮slot03/04的B actor/client，以将剩余游戏分给五张已有H20。两端dry-run均验证脚本SHA与唯一目标；交接监视器已实际启动，等待当前完整游戏后写计划重分片标记。旧模型服务、缓存、执行器、GPU平台任务均不操作。此前“待交接许可”描述是历史状态，当前已获授权。

动态调度改为逐卡登记：某一旧队列先完整归档，即允许其未完成游戏先占空卡；另一个尚未交接队列的全部待处理ID继续锁定，不会重复采集。仍保留原first256→条件512、模型revision和任务局部seed101，复用常驻模型。派发循环5秒，六项队列隔离/并发检查通过。当前新协调器代码已准备，实际重载与五卡运行以日志和回执为准。
