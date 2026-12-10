# 当前执行结论（2026-12-10）

共享场景隔离方案已获授权并完成重冻，SHA-256为`816328b459ef6b41448ac5cc72effc6c9e1db7b0b00b2e654eb76f2b8b9c82b0`；分区150/60/60/90，跨角色共享场景为0。旧分区保持历史只读。[重冻回执](../evidence/deepplanning/approved-scene-refreeze.json)。

**四配置各24题train_r1裸根及首10个失败题的一轮反思全部结束，无一达到裸通过10%–65%及反思改善的共同准入。Step 1未启动，未选择不合格基座。上述四组Thinking均按原1536-token硬上限执行；其后用户已单独批准4096复测，见下方后续边界。**

| 配置 | 裸严格通过 | 反思严格翻盘 | 根轨迹末次生成命中上限 | 反思分支末次生成命中上限 | 官方缺失属性异常调用 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8B no-think | 0/24 | 0/10 | 17/24 | 7/10 | 56 |
| 8B Thinking | 0/24 | 0/10 | 24/24 | 10/10 | 0 |
| 14B no-think | 0/24 | 0/10 | 19/24 | 9/10 | 30 |
| 14B Thinking | 1/24 | 0/10 | 23/24 | 9/10 | 4 |

## 失败解释与范围

Thinking预算包含思考及动作/最终输出共1536 tokens；no-think沿用工具256、最终1024。8B Thinking裸根15局不完整、9局无合法计划JSON；14B Thinking相应为12局和11局，仅一道购物题严格成功。高命中上限和未闭合思考说明当前预算/结构化输出组合明显影响可观测成功率，不能把这批低分直接解释为无截断条件下的能力上限。

缺失属性异常均来自固定官方`filter_by_range`中的同一`ValueError`分支：检索范围内至少一个商品缺少请求字段。14B no-think集中在两道购物题（24次、6次）；14B Thinking为3个工具步上的4次调用。未修改官方工具，不将此异常当作磁盘、加载或CUDA故障；也不能仅凭错误消息区分模型臆造字段与商品属性不齐。

各组反思队列均为固定任务顺序的首10个失败题，实际全为Travel-EN八题和Travel-ZH两题，不包含Shopping。因此0/10是该固定失败队列的结果，不能冒充对三类任务整体反思效果的无偏估计。

原始轨迹通过OSS CLI在内存完整SHA-256/长度校验后统计，未把原始数据落地Mac；零新增诊断rollout。四份`*-failure-types.json`和`*-probe.json`记录执行提交、原始归档指纹、完整成功率与失败计数；[两基准最终探针汇总](../evidence/modern_benchmarks/thinking-probes-final.json)覆盖全部10个作业。

## 后续边界

用户已更正误选并明确授权：仅将14B Thinking单步预算改为4096，保持原24题、首10失败反思、种子、解码和划分不变。4096使用独立缓存目录，不覆盖1536结果；首个采集分片在slot03结束后，已完成该worker小型依赖恢复并实际提交4096复测。其余七卡BFCL采集继续；全部占卡保留。新预算结果尚未生成。见[预算授权](../evidence/deepplanning/thinking4096-authorization.json)。BFCL已按用户在完整达标报告后的继续指令进入14B Thinking独立320题R1采集，8分片均已派发，8张H20继续保留。Retail独立测试与已封存test始终不参与研究。下方旧“待批准/未执行”段落均为先前历史，已由本节覆盖。

---

# DeepPlanning 实验进度

2026-12-10，Step 0 进行中，尚无可报告的任务成功率或训练收益。

固定 Qwen-Agent 官方代码 `31a4d36d123688581a9e9744427272b33ce940e0`，
HF 数据 `Qwen/DeepPlanning` revision
`213876cce679f993a476d01042e13d111c0e3648`。
身份清点确认 Travel-EN 120、Travel-ZH 120、Shopping-EN 120（购物难度三级分别 50/50/20），共 360 条。
官方源代码、查询来源包和五份数据库归档已保存私有 OSS，全部完整回读 SHA-256 校验。

每类按身份哈希固定 R1/R2/dev/test 为 50/20/20/30，合计 150/60/60/90。
[冻结清单指纹](../evidence/deepplanning/freeze-summary.json)（私有清单 `manifests/deepplanning_split.json`）SHA-256：
`e5a1784f7e5cc197c340b0511ef1fad28dd679ca26f738d173964d3c4a525a4b`。
当前零交集按带语言/购物难度的官方身份定义；不声称另已完成跨语言语义去重。
测试正文与答案未返回本机，未参与研究。

进一步仅检查身份后，Travel-EN / Travel-ZH 共用 120 个场景 ID，其中 89 个 ID
分到不同角色，38 个 ID 跨训练/测试角色。这构成翻译场景潜在泄漏风险，尚未查看
测试正文来判断语义。已请求在任务执行前授权按共享场景重新冻结分区；确认前不运行
DeepPlanning 任务正文，仅继续工具软件适配。BFCL 独立推进。

DeepPlanning 中性完整对话前缀已补充。8B、14B 均通过 32 槽零残差
分段 logit 精确一致及 KV / 非零 LoRA 六 token 生成一致性检查。

依赖安装和工具注册已实际通过：Travel EN/ZH 各9个工具、Shopping 15个工具，语言注册表隔离。
Jindo的小文件安装耗时过长，现使用容器已有8 GiB可执行内存工作盘安装小型软件依赖，
完整依赖归档至OSS并回读校验，未替换CUDA/PyTorch/Transformers。模型和数据库不放入内存工作盘。
[依赖证据](../evidence/deepplanning/dependencies.json) · [工具注册证据](../evidence/deepplanning/runtime.json)。
完整规划提交与判分循环已实现并通过合成任务回放/特权隔离检查，尚未在真实任务上验收；未运行 24 条真实模型甜区、15 条双次确定性验收，
未锁定基座，也未开始 dev、训练或盲测。官方 Travel 默认流程的 LLM 格式转换
不符合本目标零付费 API 约束；适配将直接要求本地模型提交官方结构化计划并调用确定性验证器，
不能静默调用 `qwen-plus` 转换服务。

九组对照的 36 对比较族已提前冻结，见
[统计协议](../evidence/modern_benchmarks/statistical-protocol.json)。
总体及三类均报告严格全约束通过率和程序约束分；严格通过率精确 McNemar，
程序约束分配对置换检验，任务级 Bootstrap 20,000 次及族内 Holm 校正。

下一步：待场景切分决定后，实际执行本地工具、结构化提交与官方纯代码裁判，再按预设甜区门槛选基座。

slot01、slot04均已从同一已验证依赖快照恢复，实际完成Travel EN/ZH各9个、
Shopping 15个工具注册检查，未读取任务或数据库正文，未加载模型；
见[执行槽软件准备](../evidence/deepplanning/worker-readiness.json)。

仅按身份生成的共享场景隔离提案已准备：保持150/60/60/90总数、保留Shopping原分配，
Travel同场景的EN/ZH进入同一角色，跨角色共享场景数为0。拟冻结指纹：
`816328b459ef6b41448ac5cc72effc6c9e1db7b0b00b2e654eb76f2b8b9c82b0`。
[提案摘要](../evidence/deepplanning/scene-split-proposal.json)。原冻结清单仍为
`e5a1784f7e5cc197c340b0511ef1fad28dd679ca26f738d173964d3c4a525a4b`，未改动。
该提案未生效，仍等待此前关于重新冻结的明确确认。

Step 0真实执行入口现为`modern_planning_step0.py`，场景提取入口为
`benchmark_planning_data.py`：先校验切分确认，再读R1；每类8条、8B/14B各24条，
冻结清单前15条各重跑2次。no-think工具256/最终1024，短思考1536且需已有
8B<8%、14B<5%的no-think结果证明。一个任务进程最多加载一次模型，完整轨迹、
可变购物车和官方裁判详细日志直接留Jindo/OSS，Mac只回收计数与指纹。

按官方源码兼容归档中缺省的数据库表，不补造表或删题；仅提取获准角色的当前场景。
新增角色身份/顺序校验、场景隔离提取和缺省行为的6项合成检查通过，关联检查共59项。
**这些是实现与合成检查结果，尚无真实DeepPlanning模型评测结果。**
场景确认仍待处理，原冻结清单和所有真实查询/数据库正文均未用于本轮研究。
