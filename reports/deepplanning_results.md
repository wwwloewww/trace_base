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

下一步：接通本地工具执行、结构化提交与官方纯代码裁判，然后按预设甜区门槛选基座。

slot01、slot04均已从同一已验证依赖快照恢复，实际完成Travel EN/ZH各9个、
Shopping 15个工具注册检查，未读取任务或数据库正文，未加载模型；
见[执行槽软件准备](../evidence/deepplanning/worker-readiness.json)。

仅按身份生成的共享场景隔离提案已准备：保持150/60/60/90总数、保留Shopping原分配，
Travel同场景的EN/ZH进入同一角色，跨角色共享场景数为0。拟冻结指纹：
`816328b459ef6b41448ac5cc72effc6c9e1db7b0b00b2e654eb76f2b8b9c82b0`。
[提案摘要](../evidence/deepplanning/scene-split-proposal.json)。原冻结清单仍为
`e5a1784f7e5cc197c340b0511ef1fad28dd679ca26f738d173964d3c4a525a4b`，未改动。
该提案未生效，仍等待此前关于重新冻结的明确确认。
