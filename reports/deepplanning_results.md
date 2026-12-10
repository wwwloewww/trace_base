# 当前执行状态（2026-12-10）

共享场景隔离方案已获明确授权并实际重冻，SHA-256为`816328b459ef6b41448ac5cc72effc6c9e1db7b0b00b2e654eb76f2b8b9c82b0`，分区150/60/60/90，跨角色共享场景为0。原分区保持历史只读。实际归档与回读证明见[重冻回执](../evidence/deepplanning/approved-scene-refreeze.json)。

8B no-think、8B Thinking、14B no-think已实际产出轨迹；14B Thinking已在新增slot06派发，等待首条实际输出。每组固定24条train_r1，随后对前10个失败题各做一次自反思回滚；Thinking每步思考与动作合计上限1536 tokens。两组首次尝试在模型任务开始前发生共享缓存写入冲突，已保留失败回执并按worker隔离缓存恢复，不计模型失败。尚无四组完整成绩，不据部分输出选基座。8B Thinking的24条裸根已完成，严格成功0/24；共70个决策步、24步命中1536-token上限、14步思考未闭合，15局轨迹不完整、9局无合法计划JSON，工具执行异常0。此为根轨迹诊断，首10失败题反思已完成0/10翻盘；8B Thinking不进入Step 1。14B no-think也已完整结束，裸答0/24、反思0/10。14B Thinking随后也已完整结束，裸答1/24（4.17%）、首10失败反思0/10，裸通过仍未达到10%。目前仅8B no-think继续运行；不修改预算、不据此启动R1。详见[失败类型计数](../evidence/deepplanning/8b-thinking-root-failure-types.json)。

## 已完成配置的失败定位（仅 train_r1）

- **8B Thinking**：24/24裸根与10/10反思分支的末次生成均恰好达到1536-token上限。裸根14个决策步思考未闭合，15局因轨迹不完整结束、9局无合法计划JSON；反思分支相应为4局与6局。此结果说明当前预算/结构化输出组合存在明显截断问题，不足以证明无截断条件下模型也无法完成任务。未擅自提高既定上限或追加重跑。
- **14B no-think**：19/24裸根及9/10反思分支末次生成达到对应上限（工具256、最终1024）。裸根另有30个工具执行异常，全部为官方`filter_by_range`检测到检索范围内某个商品缺少所请求字段时抛出的`ValueError`；其中一道购物题24次、另一道6次。该异常分支位于未修改的官方工具中，不是磁盘或模型加载故障；仅凭异常不能区分臆造字段与检索范围中商品属性不齐。反思分支没有该异常。
- **14B Thinking**：裸根1/24成功（购物题），23/24裸根及9/10反思分支的末次生成达到1536上限；裸根12局不完整、11局无合法计划JSON。3个工具步共4次官方缺失字段异常。首10失败反思0/10，未过裸通过10%门槛。详见[14B Thinking失败类型](../evidence/deepplanning/14b-thinking-failure-types.json)。
- 原始轨迹经OSS CLI在内存完整SHA-256/长度校验后统计，无原始数据落地、零新增rollout。轻量证据：[8B Thinking失败类型](../evidence/deepplanning/8b-thinking-failure-types.json)、[14B no-think失败类型](../evidence/deepplanning/14b-no-thinking-failure-types.json)。仅8B no-think尚未完成，尚不选择基座或启动Step 1。

`run_modern_thinking_probes.py`仅回收并调度已批准的10个探针作业（6个BFCL分片、4个规划配置），完成后要求汇报，不自动启动R1训练。新增slot06/08/09均已完成独立uv、CUDA框架与持续保卡验收，全部8张H20已接入，按既定任务队列执行。下方旧“待批准”段落为历史记录，已由本段及实际重冻回执取代。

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
