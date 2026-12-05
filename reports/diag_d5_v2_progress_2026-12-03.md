# D5-v2 执行记录

## 范围与止损

按用户最新修订，停止旧 Skill A 九组网格的新增训练和评测。仅保留 Soft Prompt λ=1 与 KV Prefix λ=1 的第20步完整60条开发观察点。平台取消记录：`runs/diag-d5/legacy-grid-stop-v2`。非保留旧任务149个经CLI核对最终为108 success、38 killed、3 failed，无非终态；已完成产物保留，不把取消样本当作失败或完整评测。

## 补采

输入为原172条候选中未被接受的96条（A51、B45），不是新读取benchmark或独立测试。输入：`runs/diag-d5-v2/teacher-resample-32b-v1/inputs.jsonl`，SHA256 `a67307564d99b995c2760e27016650daa00b06508b03db3584cd6ebb282a66c5`。

固定Qwen3-32B权重、efficient SDPA及repeat-KV兼容路径、batch1，temperature=.6/top_p=.95/top_k=20/max_new_tokens=4096。仅将教师私有规则和纠错指导后置，学生上下文不变。32个单卡常驻分片各3条，已实际提交；尚未声称生成完成或达成A70+/B50+。逐条复放真实前缀并用Qwen4-Max xhigh检查修正有效、动作合法、无提示来源泄漏及无不确定性；数量目标不替代质量门槛。

## 配方与验证

- 失败损失：Forward Partition KL，Top64加尾桶。与同一划分上的软交叉熵具有相同学生梯度，但记录值扣除了教师熵。
- 思考与动作分别求token均值，各权重0.5；`</think>`属于思考，之后完整动作及EOS属于动作。
- 成功锚定保持原Reverse Partition KL，λ=1。
- 30步预算，10%线性warmup后余弦衰减；5步冒烟使用max_steps30、stop_after_steps5，断点续训不重启warmup。
- Soft Prompt初始lr=1e-3，LoRA=1e-4，KV Prefix=1e-2仅为待冒烟候选；没有声称小梯度必然欠拟合或该LR已验证稳定。
- 每组4卡、每卡microbatch1，全局失败8/锚定8，保留梯度裁剪1。正式训练数据等待新缓存冻结。

新增3项数学/端到端小模型测试及原蒸馏6项回归测试通过。真实MI308X五步冒烟尚未执行，不以CPU测试替代GPU稳定性验收。

## 下一步

补采回收→逐条筛选→合并原合格样本并缓存新合格完整思考Top64→冻结Skill B失败样本与186锚点索引→三载体5步冒烟→仅通过者按同配方继续开发评测。先攻Skill B，有效后再推进Skill A、λ=0消融及A⊕B组合。独立测试集持续禁止读取。

## 旧配方保留观察点：KV λ=1 第20步

完整60条成功13条（21.67%），第10步为20条（33.33%），裸学生19条（31.67%）。对裸学生改善5、退化11，差值−10 pp，精确McNemar p=.21011，任务聚类95% CI [−18.33,0] pp。延长旧配方训练没有带来预期改善，不能仅凭第10步梯度较小断言多训即可解决。证据：`runs/diag-d5/carrier-study-v1/selection/kv_prefix-lambda1-step20.json`。旧selector记录仅保留历史选择信息，不触发第30步续训。

## 增量回收与基础设施恢复

补采已回收78/96条，真实前缀复放后开始Qwen4-Max xhigh逐条审核。首14条合格为A13/B1，已分别导出part01（A1/B1）与part02（A12），两个增量身份无重叠；审核顺序以A为主，不能用此判断B总体接受率。新合格样本增量Top64缓存已衔接，最终训练索引仍未冻结。

软提示λ=1第20步此前58份结果包括1条score=null的基础设施中断，实际57有效。确认原worker终态后已提交独立恢复，仅补t98/s103与未执行的t99/s101、s102；中断原件保留在recovery-v1/w10/original-infrastructure-interruption.json。恢复不改变任务/种子/推理时限。

## 全量生成完成，筛选继续

96/96原始输出已回收，32任务均正常结束；其中存在模型生成/解析失败，不能将任务exit0视为样本合格。首轮审核78条、另3条生成失败，已接受44条（A25/B19）；与原合格样本合计A71/B49，尚有15条待审核。增量part03为A12/B12，已分两个常驻worker缓存并优先B；最终缓存仍未全部完成，未启动训练冒烟。

## 数据量目标已达到，缓存继续

92条已审核，3条生成失败，1条仍等待API；接受51条（A30/B21）。加上原合格A46/B30，当前A76/B51，达到本轮期望数量；仅合格样本参与训练。part04为A5/B8，与前3批无重复。part01两条缓存已回收并完成逐文件SHA校验，其他增量缓存运行中。GPU五步冒烟尚未启动。

## 补采筛选最终完成

96条最终接受51条（A30/B21），42条被裁判拒绝，3条生成/解析失败。裁判检查中的meta_leak为A6/B5，与其他拒绝原因可重叠。与原合格数据去重合并后A76/B51（共127条），达到本轮数量期望。全部结论限定本次原淘汰候选的补采，不是对提示位置的严格随机因果实验。

冻结输入：`runs/diag-d5-v2/cache-inputs/failures-combined-final-v2.jsonl` SHA256 `9536146e50031adfe78a507453e2aea8680839b021267c3879ed5ac2a1e1270a`；B专用`skill-b-failures-final-v2.jsonl` SHA256 `e649b4ab07b5df2dc6028303fc879808f6300aedbd18d66b5eb8ab826a0f51a4`。四个增量part合计51条且不重复，a/b子分片不得再次重复计数。

Skill B训练应仅含51条失败与186条锚点，共237条缓存；无需等待A缓存完成即可启动B冒烟，但必须等待全部B缓存实际回收核验。

## Skill B完整监督长度核验

冻结的51条B目标均恰有一个原生`</think>`边界且之后存在动作。思考含关闭标签的token数中位366，动作含EOS中位90，逐样本思考token占比平均79.33%，其中5/51超过95%。这是token长度统计，不是梯度贡献测量；不能将全体样本表述为95%以上梯度被思考占据。D5-v2仍按用户指定将两个片段损失各赋0.5权重。证据：`runs/diag-d5-v2/skill-b-supervision-lengths.json`。

## Skill B缓存冻结与八卡冒烟已提交

全部51条新增缓存已回收校验；B专用索引为`runs/diag-d5-v2/cache-datasets/skill-b-final-v2/index.json`，237条（51失败+186锚点），SHA256 `c21ee3435606d34b5111bc705b9da078d815e2b6466a2b4dea4953a6d09b0e37`，root逐文件复核通过。

用户将每组从4卡提高到8卡，三组实际提交：Soft Prompt保障`01a23c726308a36f90adba3b4ab29d9c`，KV弹性`01a23c72739df997b7c51c1840c99396`，LoRA弹性`01a23c74cb55ca54f5ee885e4bdca7d7`。单节点torchrun8，每卡microbatch1，全局失败8/锚定8不变，max30/stop5。提交前分别检查保障池和共享弹性池，保障pending不跨池重复扣除；LoRA最后提交时共享free0，明确排队等待。提交完成尚不证明五步训练已运行或稳定，需读OSS原始history核实。

## Soft Prompt八卡五步冒烟通过初步稳定性检查

已实际完成5步，world_size8/microbatch1、Skill B/λ1/lr1e-3/max30均正确，cache SHA匹配237条冻结索引。裁剪前梯度范数依次0.191/0.500/0.486/0.692/0.986；锚定损失.01217/.00904/.01474/.01342/.02146，无非有限值或明显梯度尖峰。失败损失为.541/.871/.606/.596/.616，不同step采样状态不同，不能据此声称收敛或能力提高。学习率前三步.000333/.000667/.001，后两步按30步余弦衰减，未用五步重新定义调度。

初步稳定性通过，放行同检查点与优化器从5到10步，再完整60开发评测；不从零重跑，不将五步稳定性等同于长期稳定或有效。KV/LoRA官方从running回queueing，平台/OSS状态待进一步核实，尚不重复提交。

## Soft Prompt从5到10步续训提交

初步稳定性通过后，使用原state和优化器恢复，八卡保障任务`01a23c82a088e0f889ea3beb43d78909`已实际提交，目标累计10步。完成校验后将部署独立`b-v2-soft-l1-step10-v1`完整60条开发验证。最新权威状态为queueing，尚无新训练步数；KV/LoRA原冒烟也仍queueing，旧OSS smoke_running时间不作为当前训练活跃的证明。

## KV冒烟通过、Soft Prompt十步完成、LoRA内存故障

KV八卡5步真实history裁剪前norm=.032/.071/.053/.163/.074，锚定KL=.00275–.00915，lr预热到.01，无非有限值，初步稳定性通过。继续原state累计10步后做60dev；训练损失为不同采样状态，不据此声称收敛。

Soft Prompt已真实完成10步，同identity与优化器连续。第6–10步norm=.839/.562/.818/.891/1.213（最后一步按固定阈值1裁剪），anchor=.0478/.0494/.0424/.0518/.0480，较前五步升高；需完整开发任务与行为标签检验，不继续盲推20步。

LoRA官方failed且OSS退出1，rank4 backward HIP OOM：申请34.09GiB时空闲27.43GiB，allocated124.46GiB，reserved未用36.68GiB。碎片化是待核实解释，不能把内存故障归为算法效果失败；检查可恢复state并仅修内存管理，保留原研究配置。

## 第一个D5-v2开发检查点开始评测

Soft Prompt B第10步已完成，独立`b-v2-soft-l1-step10-v1`的12个单卡常驻分片（每片5条）均已实际提交。KV八卡原state从5→10续训已提交`01a23c969adff02ae276a94341e4be81`。LoRA故障归档实际保存completed_steps1及state/optimizer，可恢复1→5（再4步）；仅新增`PYTORCH_ALLOC_CONF=expandable_segments:True`处理可能的碎片化，是否有效需实测，不改变batch/8卡/loss/学习率计划。

## 2026-12-04：KV十步完成，出现锚定异常信号

KV累计10步完成、identity与5步一致。第6–9步anchor=.00268/.00341/.00389/.01063、norm=.0633/.0310/.0342/.1704；第10步anchor=.33613、norm=4.61284（按阈值1裁剪）。这说明前五步稳定不保证后续稳定，但每步采样状态不同，不能仅凭该点确定参数全局退化或具体根因。保存5/10检查点，继续既定10步60dev以检验总成功率、B目标行为及A非目标退化，不自动继续20步。

## 2026-12-04：两载体开发评测均已完整部署

Soft Prompt与KV B第10步开发评测均12/12个常驻单卡分片已提交，各60条。Soft已开始实际回传轨迹，未完成前不据部分样本宣称提升。KV12片使用提交前最新基本池12空卡；弹性池pending单独记账。LoRA恢复任务`01a23c980517e33e5f6131ad428ca4bd`已提交8卡，原第1步恢复到第5步（max30/再4步），allocator效果尚待实际日志验证。

## 2026-12-04：两个旧配方观察点全部收尾

旧Soft Prompt A λ=1第20步最终20/60（第10步15/60，裸学生19/60）。相对裸学生改善8、退化7，差值+1.67pp，McNemar p=1，任务聚类95%差值CI [−11.67,+15]pp，暂无可靠正收益证据。最后t98/s103独立恢复为失败，合并前身份/taskseed/冻结开场检查已通过，原中断证据保留。与KV第20步13/60一并完成用户指定的旧观察点收尾，旧selector继续保留历史统计但不触发任何后续旧网格训练。

## 2026-12-04：授权后替换LoRA故障恢复任务

旧恢复任务第一application退出1，平台在finished后约9秒SIGTERM，导致worker归档未能上传；错误具体原因无法确认，未断言allocator不支持或重复OOM。自动审批首次拒绝取消后未绕过，取得用户明确“授权”后CLI停止并确认旧task `01a23c980517e33e5f6131ad428ca4bd` killed。新任务`01a23cc0cc06f9bd035a663b4493a7fa`已提交queuing：8GPU、CPU64、384GiB主机内存、原第1步恢复至累计5步、max30/再4步；allocator保持，独立小型脱敏worker日志先于finished回传OSS并带attempt身份。提交前基本池1空、共享弹性7空，因此属于排队申请，不声称即时运行。

## 增量技能检查与Soft B中断恢复

新增显式`--allow-partial-development`只对已完成且评分有效的开发轨迹提前做技能标注，未评分case打印deferred并等待恢复；默认仍要求完整cohort，最终行为summarizer严格要求60条有效轨迹。API输入/裁判Qwen4-Max xhigh/标签标准不变，完成结果按fingerprint复用，开发标签不进入训练缓存。

Soft B第10步`t3/s101`遇ProviderError未评分，原worker已success后只补该条独立Store，task`01a23cc8ce1e35d9b1209c684544b649`；null与claim保留，不计为负样本，前4条同片有效轨迹不重跑。LoRA替代已running，尚无allocator有效性或5步完成证据。

## LoRA替代v2启动错误定位与v3修复

平台日志确认v2最终bundle bootstrap第74行IndentationError：替换多行cmd时遗留旧入口续行。属于生成提交包错误，不能将源模板编译通过当作最终包有效。v2failed回执及误包保留。修复后对v3实际bundle的bootstrap、runner、trainer三文件直接py_compile通过，确认旧任务terminal后重提同state1→5及8GPU/CPU64/384GiB，任务`01a23cd00cfaa5af16d4875940f49e62`。提交前保障7空/弹性67空，无本项目pending，使用queuing。仍需真实运行证明allocator修复有效。

## LoRA v3真实OOM与原生分配器修复

完整日志确认`expandable_segments not supported on this platform`，该设置实际被忽略；v3再次rank4 backward OOM，申请34.09GiB，free28.26GiB、allocated123.82GiB、reserved未用36.53GiB，累计步骤仍1。

下一次有限恢复使用原生`expandable_segments:False,max_split_size_mb:512,garbage_collection_threshold:0.6`，CUDA/HIP/unified三个环境别名一致；trainer新增显式`--trim-memory-cache`，在前向前、backward前及微批次反向后释放仅未占用缓存，不改数学算子/完整序列/有效batch/损失。选项从科学identity排除，在execution_options与history记录，保证step1优化器可恢复。该修复针对碎片化假设，仍需真实GPU结果，不保证解决所有峰值内存问题。PyTorch2.10官方说明empty_cache仅释放闲置缓存、可能减轻碎片，不增加PyTorch自身总可用显存：https://docs.pytorch.org/docs/2.10/generated/torch.cuda.memory.empty_cache.html 。

## LoRA原生内存修复完成五步冒烟

LoRA v4官方success/OSS0，完整归档验证累计5步、原identity与优化器连续，step2–5记录trim_memory_cache=true。裁剪前norm依次1.272/2.051/1.482/1.391/1.090，均有限且使用原阈值1裁剪；anchor=.00148/.00144/.00180/.00397/.01561，最后升高需开发行为检查。原生分配器+缓存释放越过此前第2步OOM，五步内未出现明显梯度尖峰；仅放行同状态5→10和完整60dev，不声称有效或长期稳定。之后继续native allocator/trim，不恢复无效expandable设置。

Soft同条t3/s101两次duration精确1200秒触及总执行时限，非随机可直接解决的单次中断；统一3600秒/复用已正常终止轨迹、保留40/80调用与4096token的方案已向用户发选择，尚待回复，未做第三次原样重跑。

KV t105/s102原GPU轨迹已完成，仅裁判非法JSON造成漏结果，已纯API重试同输入schema并恢复score0，原响应和新request ID映射保留在Store及结果native_score_recovery。t105/s103从未执行，已单卡独立恢复，未重跑s102。

## 首个D5-v2配置完整验证完成

KV B λ1第10步完整60：成功16/60 vs裸19；目标B违规50/60 vs45，非目标A违规29/60 vs21。成功率与行为差值区间均包含0，未看到正收益，不自动继续20，不据该配置启动A/组合。详细配对统计与限定见`reports/diag_d5_v2_first_checkpoint_results_2026-12-04.md`。LoRA10已完成待部署60dev，Soft同条1200秒超时口径仍等待用户选择。

## LoRA累计十步与完整开发评测部署

LoRA同identity累计10步完成，第6–10步failure=.401/.298/.294/.302/.340，anchor=.0754/.1081/.1068/.0690/.0776，norm=.918/1.245/1.180/.985/.812，保留原阈值1裁剪与native allocator/trim。训练损失变化不替代能力证据，锚定漂移通过开发行为检查。`b-v2-lora-l1-step10-v1`的12个单卡常驻分片已全部实际提交，回执逐片存在；当前只做60dev，不续20。

## Soft当前检查点的改善门槛已可通过上下界判断

59有效中成功13，缺失条目任何0/1结果均只得到13–14/60，低于裸19；59条标签A违规35、B违规50，缺失条目无法将B总违规降到裸45以下。因此当前Soft检查点不续训，不需为候选取舍盲重跑；正式完整评分仍缺1条，null保留且统一时限选择未回复。详见首检查点报告的敏感性分析，不把假设结果写入主评测。

## LoRA完整60成功率已回收

LoRA全部60有效，成功13/60 vs裸19；改善7、退化13，差值−10pp，McNemar p=.26318，任务聚类95% CI [−21.67,+3.33]pp。GPU全部正常退出，无新任务或续20。最后2条技能标注进行中；当前三种载体成功数均未超过裸学生（Soft用严格上下界表述、仍有1未评分）。

## 三载体第10步结果与行为全部可评审

LoRA完整60技能标签已完成：B违规42 vs裸45，CI[−15,+5]pp；A26 vs21，CI[−8.33,+26.67]pp；成功13 vs19。KV成功16/B违规50，Soft成功范围13–14/B至少50。三组当前均不满足总成功率与目标技能同时改善门槛。GPU全部收尾，API标签也完成；用户随后确认在第10步正式收口。保留未评分原件与13–14/60上下界，历史产物继续归档。

## Step 0A 正式收口

D5-v2 三载体收口于第 10 步。停止第 20/30 步续训及旧配方下的 Skill A、λ=0、组合训练。Soft Prompt `t3/s101` 保留 `null` 原件，正式采用 13–14/60 的成功数区间与至少 50/60 的 Skill B 违规下界。后续 τ²-Bench 单局总时限统一为 3600 秒，保持 40/80 次调用与 4096 token。D0–D5-v2 历史结果保留原协议。
