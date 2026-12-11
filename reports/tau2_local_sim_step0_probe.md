# τ²-Bench 本地冻结用户模拟器 Step 0

**本轮仅本地模型、仅train，付费外部API为0；全量采集与训练未启动。BFCL test-200及Retail独立测试清单继续封存，八张H20保留。**

冻结官方源码768f3d8fe8528b4f32a5096f9ed008ae50f48ead。优先32B no-think贪婪用户模拟器，14B学生；官方τ² Python3.12 CPU父进程通过同机管道调用既有Python3.10/CUDA子进程，BF16、原生SDPA、无Docker、无外部模型调用。权重及原始轨迹保留Jindo/OSS，软件执行使用tmpfs并归档，避免容器根盘。

## 冻结角色与物理隔离

| 官方域 | 主集任务数 | train | dev | 官方test | 本轮train探针 |
|---|---:|---:|---:|---:|---:|
| Retail | 114 | 54 | 20 | 40 | 20 |
| Airline | 50 | 20 | 10 | 20 | 15 |
| Telecom | 114 | 54 | 20 | 40 | 0 |

Airline/Telecom以seed17从官方train预先隔离dev，官方test不变；Retail保留既有分区。Telecom辅助small/full清单不混入主集。运行数据目录仅包含选中的Retail20与Airline15个train任务，业务DB及策略单独提供；官方全量tasks.json仅词法扫描顶层ID，未选中任务不反序列化、不打包、不输入模型，不能将此称为零字节读取原始文件。受保护Retail独立测试清单未打开。

## Retail前10题双次重跑

完成10对，canonical不一致0对，reward翻转0对。用户格式合格76/76（100.00%）；质量未通过0/10题。

canonical包含可见对话、工具参数/观测、生成token IDs、终止原因及官方reward；去除时钟、请求ID并规范化工具ID。确定性验收学生和用户均no-think贪婪，同一任务同卡双次运行。质量采用程序格式检查加冻结32B贪婪审查，检查幻觉越权、违背场景约束及提前妥协/STOP；这是模型审查证据，不替代人工质量保证。

## 冻结本地客户复核 profile

本表全部轨迹在review-audit-v3下重新生成：每轮固定两次32B no-think贪婪调用，先生成客户草稿，再根据客户可见对话复核；仅customer_reply进入学生历史。草稿、复核JSON和原始token序列私有归档，官方reward裁判不变。独立质量裁判显式区分customer/service_agent/hidden_tool，先给理由再给布尔值。
Profile SHA-256：`47a8e871322beaeab7ae0f4aeaefb612e0549438d3e40bfd00fd074d113a6376`。CPU驱动与GPU适配器身份在每个分片回执单独核验。

原始Flash-v2的10对结果单独保留：0 canonical/reward翻转、格式86/86，自动审查标记6/10。该数字包含已确认的裁判角色误归因，不能表述成6个已证实的客户质量缺陷。原始提前STOP与修复后抗议/转人工的同前缀核验已归档，该有限校准不计入本表完整验收样本。

## 复盘上下文恢复

四个分片因复盘输入重复附带每轮完整前缀而超出模型容量。从原始 OSS 归档核验并复用了 70 条裸根。恢复仅在原复盘请求超限时启用，以完整对话中的结束索引表示每轮前缀，保留原有用户场景、官方评分条件、完整对话和各轮生成。

恢复中若复盘模型选择已纠正的轮次，后续运行会校验候选是否为真实存在且严格后移的轮次，格式或轮次不合格时仅重试一次。两次均未得到有效提案时结束该局接力，计为未严格翻盘。提案校验与重试记录保存在各分片私有归档中。

各分片恢复回执沿用原始模型及确定性验收配置，来源归档与失败轨迹指纹单独记录。

从 OSS 回读核验了 70 条的父轨迹、纠错轮次、终局指纹和分数。模型复盘提案重试 33 次，18 次得到合规提案。 [回读证据](../evidence/tau2_local_sim/probe-lineage-readback.json)

## 多域甜区与depth≤3接力翻盘

14B先测no-think和Thinking两档；仅两模式聚合裸过率都低于15%才补32B。Thinking温度0.6/top_p0.95/top_k20、局部seed17+turn，每步完整输出上限1024。接力每次严格重建环境及用户前缀，纠错位置严格后移，最多3处；只以最终官方reward=1计严格翻盘。

14B 跨域裸根通过率为 no-think **11.43%**、Thinking **20.00%**。接力所用学生为 **Qwen3-14B**。

| 域 | 思考模式 | 最终探针学生 | 裸根成功 | 失败分母 | 严格翻盘 | 条件翻盘率 | ≥25% |
|---|---|---|---:|---:|---:|---:|---|
| Retail | no-think | Qwen3-14B | 2/20 | 18 | 1 | 5.56% | 否 |
| Retail | Thinking | Qwen3-14B | 4/20 | 16 | 5 | 31.25% | 是 |
| Airline | no-think | Qwen3-14B | 2/15 | 13 | 3 | 23.08% | 否 |
| Airline | Thinking | Qwen3-14B | 3/15 | 12 | 4 | 33.33% | 是 |

两域两种模式合计 **13/59（22.03%）** 失败局严格翻盘，低于 25% 门槛。首次成功出现在第 1、2、3 次纠错的局数分别为 **8、3、2**。

no-think 跨域严格翻盘 **4/31（12.90%）**。

Thinking 跨域严格翻盘 **9/28（32.14%）**。

本轮实测单位是翻盘局。80–120 条 wake 的产量还取决于不同局内可提取、去重并通过验收的纠错状态数。全量采集与训练等待用户拍板。

## 证据与限制

Train-only执行包SHA-256：`b5e577f57c48f2a47c87b7ebca201bef1d490864c7fd2375aaa2ddbc857ac564`。

每个完成分片的原始train归档均已上传私有OSS并完整回读校验；Mac仅保存统计、角色清单与SHA指纹。原始轨迹、场景、hindsight及权重不发布到GitHub。独立测试不可用于后续诊断或当前模型选择。

[确定性门控](../evidence/tau2_local_sim/determinism-gate.json) · [进度](../evidence/tau2_local_sim/progress.json) · [域与划分证据](../evidence/tau2_local_sim/domain-inventory-and-splits.json) · [模型恢复](../evidence/tau2_local_sim/model-staged.json)
