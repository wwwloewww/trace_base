# Retail Stage 4-a：32B 裸基线与 wake/dorm 数据池

公开快照提供数值结果、源码和轻量证据；文中的 `runs/` 路径属于授权私有归档，原始轨迹、完整思考及平台任务回执不随本仓库发布。168 局数值结果见 `evidence/retail/stage4a/cohort-results.json`。

**状态：本轮采集、评分、标注与数据冻结已完成；严格 Stage 4-b 门控未通过，暂停，不启动训练。**

## 主要结果

- MI308X Qwen3-32B 裸学生在开发验证中成功 **24/60（40.00%）**；历史 MI308X Qwen3-8B 为 **19/60（31.67%）**。配对差值 +8.33 pp，胜 15 / 负 10 / 平 35；精确 McNemar p=0.424356，20 任务 Cluster-Bootstrap 95% CI **[-6.67, +23.33] pp**（20,000 次，固定 seed=20261202），未达到统计显著。
- train_demo 根轨迹成功 **48/108（44.44%）**。两部分合计 **168/168 有效评分，168/168 完成技能标注**；基础设施中断尝试另行保存并恢复。
- 修正提示模板后，**48 条**修正通过动作变化、确定性工具状态回放及 Qwen4-Max xhigh 单步检查。其中 **43 条**实际完成终局续跑：**10 条翻盘、33 条仍失败**；另外 **5 条**仅做单步检查。
- 严格主 wake 池冻结 **10 条终局翻盘样本**，配套 dorm **10 条**。辅助单步验证池为 **48 条**（包含上述 10 条），配套辅助 dorm **48 条**。辅助池不能解释为 48 条终局翻盘。
- 本轮零训练；独立测试 manifest 未读取，独立测试场景未执行。ALFWorld 继续封口。

## 模型与数据协议

| 职责 | 模型与位置 | 设置 |
|---|---|---|
| 裸学生根交互 | 本地 Qwen/Qwen3-32B，MI308X BF16 | thinking=True，temp=0.6，top_p=0.95，top_k=20，4096 token |
| 特权单步纠错 | 同一冻结 Qwen3-32B | 真实前缀之后追加原子规则与 hindsight，输出完整思考和动作 |
| 用户模拟器 | 百炼 qwen3.8-flash（S1） | thinking=False，temperature=0 |
| 原始任务评分、技能标注、纠错验收 | **百炼 qwen4-max API** | **thinking=True，reasoning_effort=xhigh** |

基座 revision 固定为 `9216db5781bf21249d130ec9da846c4624c16137`，按既有 OSS 模型清单核验 17 个权重分片与 7 个元数据文件。准备时核对长度和 CRC64，每个运行容器下载后再核对长度与 SHA-256。推理固定原生 ROCm Efficient SDPA，并显式展开 KV heads；Math SDPA 禁用，在线 batch=1。

仅使用 `manifests/retail_v1.json` 中 train_demo 54 题 × seeds 101/102，以及 validation 20 题 × seeds 101/102/103。两组任务 ID 无交集，也与该授权 manifest 的 test ID 无交集；没有读取独立测试 manifest 来做额外核验。

指定的 `87b82eb905f2bcf68221bad381feeeea1953b569343ece416f6e9b45e796044f` 是 manifest 内自校验的 canonical SHA-256；文件原始字节 SHA-256 为 `ffbae2f8ed620b2fd046e0d11a95717b4a2f103f7760338b34e723b26b7dbec0`，两者分别记录。

单局预算固定为 3600 秒、40 次 agent 调用、80 次总调用。开发验证 **60/60 首句逐条匹配既有冻结开场**。训练 episode ID 的 `-train-` 被旧缓存解析器误匹配为任务分隔符，导致 108 个训练开场在本轮另行生成并缓存；基础设施重跑复用本轮缓存。训练根轨迹不与历史训练轨迹配对，这个区别不影响开发验证开场复用。

历史 8B 结果来自已有 MI308X 记录，并非本轮重跑。旧记录的单局时限与本轮不同，因此 +8.33 pp 是历史配对观察，不能单独归因于模型规模；McNemar 的独立配对假设也不能消除任务内三个 seed 的相关性，应结合任务 Cluster-Bootstrap CI 阅读。

## 根轨迹与运行画像

| 指标 | validation | train_demo |
|---|---:|---:|
| 有效评分 | 60/60 | 108/108 |
| 成功 | 24 | 48 |
| user_stop | 49 | 96 |
| agent_error | 11 | 12 |
| max_steps / timeout | 0 / 0 | 0 / 0 |
| 单局平均耗时 | 703.18 秒 | 606.55 秒 |
| 单局 P90 耗时 | 1343.13 秒 | 1005.63 秒 |
| 平均已完成学生调用 | 12.42 | 11.26 |
| 生成次数（含解析失败） | 756 | 1228 |
| 触及 4096 输出上限 | 0 | 2 |
| 正常 RPC 返回记录中的峰值 allocated 显存 | 68.72 GiB | 69.45 GiB |

开发验证的 11 次 agent_error 均为 `partial tool call or mixed speech/tool output`；训练集中 10 次属于同类错误、2 次为截断动作。这些是模型有效失败，没有重采样替换。显存列来自正常完成 RPC 的逐次记录；失败生成诊断另行计入输出上限与解析错误统计，不能将 allocated 指标当作平台计费或全部服务阶段的 reserved 峰值。

技能判断以当时可见对话、工具证据和紧随该动作的工具返回为边界，不输入隐藏任务答案或终局得分。违规局数可相互重叠，也可出现在任务最终成功的轨迹中。

| 分区 | Skill | pass 回合 | fail 回合 | not_applicable | uncertain | 至少一次违规的局数 |
|---|---|---:|---:|---:|---:|---:|
| validation | A | 683 | 11 | 51 | 0 | 8 |
| validation | B | 111 | 94 | 540 | 0 | 37 |
| train_demo | A | 1088 | 50 | 77 | 1 | 31 |
| train_demo | B | 167 | 120 | 927 | 2 | 58 |

Skill B 的开发验证违规覆盖 37/60 局，明显多于 Skill A 的 8/60 局；同时还有 11/60 局直接因动作格式失败。当前主要问题集中于约束筛选、金额计算/确认以及严格工具调用格式，扩大模型后这些问题仍然存在。

## 纠错验收与冻结池

第一版实现遗漏了已验证后置模板中的完整技能规则和明确思考约束，出现元词汇泄漏。已逐字核对并恢复原 32B recency 模板，协议为 `postfix_rules_no_meta_v2`。旧简化提示输出保留为排错证据，**全部排除在正式冻结 wake 池之外**。补采复用原根轨迹和标注，裸基线不重跑。

单步入选要求：工具/动作合法；相对错误动作有实质变化；确定性工具环境回放一致；纠错有效、无元词汇泄漏、无不确定性。工具调用 ID 与 null/空内容差异不构成动作修正。教师和学生的完整思考分别保留在私有记录中，不进入用户模拟器可见对话。

**终局验证的具体策略：回放原失败前缀，注入一次修正动作，随后由裸 Qwen3-32B 继续到终局。** 续跑过程中没有持续注入原子规则或 hindsight。这是单步干预后裸模型续跑的验证，不能解释为“持续携带特权规则的教师完整策略”的性能。

严格主池只接受终局 reward=1 的 10 条；对应分支动作、评分与证据文件逐条匹配，并记录分支 SHA-256。另存的 48 条单步辅助池中，33 条已知终局未翻盘，5 条尚未测终局；不能作为严格主池直接放行训练。

主池按技能统计（同一条可同时关联两项）：{'B': 6, 'A': 4}；辅助单步池：{'B': 26, 'A': 23}。

严格主 wake 的动作分布：

| 动作类别 | 条数 |
|---|---:|
| speech | 4 |
| tool:calculate | 1 |
| tool:get_product_details | 3 |
| tool:get_order_details | 2 |

48 条辅助 wake 的动作分布：

| 动作类别 | 条数 |
|---|---:|
| speech | 18 |
| tool:calculate | 9 |
| tool:get_product_details | 4 |
| tool:get_order_details | 12 |
| tool:transfer_to_human_agents | 4 |
| tool:get_user_details | 1 |

未出现 ALFWorld 中接近单一导航动作占满样本的极端偏斜；本轮辅助池最大类别为 speech 18/48，其次 get_order_details 12/48。严格主池规模仅 10，分布结论应保持在这个样本规模内。

dorm 从 train_demo 成功根轨迹的合法合规正常决策步提取，teacher_prompt 与 student_prompt 完全相同。候选去重后 479 条，排除所有合格 wake 的同任务同前缀状态，固定 seed=17 按动作类别分层，冻结主池 10 条及辅助池 48 条，覆盖自然语言与工具动作。全部冻结样本只属于 train_demo，与 validation 无任务交集。

| 文件（`runs/retail/stage4a_32b/frozen-pools/`） | 条数 | SHA-256 |
|---|---:|---|
| `wake.jsonl` | 10 | `25053c3db4a205109e72034a791dd84a8491b95d1e8ab35d6c797d0659e9ca7c` |
| `dorm.jsonl` | 10 | `e4c5449b828dbcd78cefc1904eb175ac8a5f814c1c6bc694c0f6fa691c34aab8` |
| `wake_step_verified.jsonl` | 48 | `71e1d5193fece0d88129336d605ac73ee86b168158aec3252738d562d25ce4d0` |
| `dorm_step_verified.jsonl` | 48 | `6acdc867de55811ebea324ccce2f8448736240f7b7f8aeff1da65351467fe6b1` |

`wake_step_verified.jsonl` 包含主 wake 的 10 条，不能与主池相加为 58 条。此前混合口径快照保留在 `frozen-pools-step-verified-v1/`，其内容仅用于追溯；严格主集以当前 `frozen-pools/wake.jsonl` 与 `summary.json` 为准。

## Stage 4-b 门控与本轮结论

| 前置条件 | 结果 |
|---|---|
| 开发验证完整有效 | 通过，60/60 |
| 基线至少 15 pp 提升空间 | 通过，当前距 100% 为 60 pp |
| 严格终局翻盘 wake 至少 40 条 | **未通过，仅 10 条** |
| 与主 wake 等量、分层且无同状态重叠的 dorm | 通过，10 对 10 |
| 允许自动训练 | **否** |

本轮建立了可复算的 32B 裸基线，但模型扩大后的历史配对提升未显著。单步修正与终局恢复之间存在实际落差：已终局验证的 43 条单步合规修正中只有 10 条翻盘（23.26%）。应先围绕剩余未翻盘分支补足严格终局样本；本轮不降低门槛，不启动 Stage 4-b，也不执行新的测试场景。

## 执行与归档

单卡端到端冒烟 task 6 / seed 101 成功，用时 724.14 秒、13 次学生调用、6 次工具调用；加载约 24.06 秒，峰值 allocated 约 66.43 GiB。第一尝试因 Efficient SDPA GQA 适配缺失失败，复用既有显式 KV 展开后重试通过。

提交前核对基础池与弹性池。首批 168 个单卡任务采用 instant 12 个、queuing 156 个；1 个平台启动前退出（143）的分片和 3 条 RPC 未评分轨迹分别恢复，后续纠错补采使用 34 个额外单卡任务。累计 208 个 GPU 任务尝试，均已结束；失败或未评分尝试保留，不计作模型负样本。两条引用未来证据的无效标注重新请求并通过原校验；早期纠错生成格式失败由后续完整协议覆盖。相关 RPC 与 ROCm 适配测试已通过。

百炼实际成功响应：qwen4-max **388 次**，qwen3.8-flash **1216 次**。已结算账本记录输入 3,862,472 token、输出 3,099,581 token；另有 1 次调用用量未确认，单独保留，不将预留当成实际消耗。未查询计费单价，不将未定价解释为零成本。

证据入口：`evidence/retail/stage4a/summary.json`、`protocol.json`、`attempt-summary.json`、`api_usage.json`、`teacher_protocol_correction.json`；根轨迹、技能标注、纠错分支与冻结池均位于新的 `runs/retail/stage4a_32b/`。平台显示的 Git 元数据沿用旧 main，本轮实际 worker 代码以任务 bundle SHA-256 和归档源码为准。OSS 归档对象与回读 SHA-256 见 `evidence/retail/stage4a/archive_receipt.json`。

## 本轮代码与发布关联

实现归档对应 GitLab 提交 `62579b0259deff9445b56cfd2f7fc14542d4eb2d`。该提交晚于实验执行；部署时的平台 Git 元数据和实际 bundle 身份已在上文区分。公共快照将平台、账号、队列和存储配置示例化，私有运行资产由授权环境保管。同步对应关系见 [publication.json](../evidence/retail/stage4a/publication.json)。本次同步零新增实验。
