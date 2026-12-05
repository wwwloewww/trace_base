# WebShop Stage W1-ext：并行扩采与合并冻结池

截至 2026-12-06，**W1-ext 已完成，W2 数据门槛全部通过；当前暂停，未启动训练。** 新增 1,200 个 train 任务，与 W1 的 200 题合并为 1,400 题。dev 直接复用 W1 的 5/100，没有重跑；WebShop test 与 Retail 独立测试继续封存，test session 数为 0。

## 结果总表

| 指标 | W1 原始 200 题 | W1-ext 新增 1,200 题 | 累计 1,400 题 |
| --- | ---: | ---: | ---: |
| 裸根严格成功 | 8/200（4.00%） | 52/1,200（4.33%） | **60/1,400（4.29%）** |
| 裸根平均连续得分 | 0.222992 | 0.202223 | **0.205190** |
| 原失败任务严格翻盘数 | 14 | 124 | **138** |
| 去重后严格 wake | 19 | 169 | **188** |
| 原始严格候选条数 | 23 | 205 | 228 |

冻结 **wake / dorm = 188 / 188**，正常无反思延续步候选为 1,550 条。累计执行 18,689 条根/分支轨迹。以上是同一冻结裸模型的数据采集结果，不是训练后成功率，也不能把不同任务队列的差异解释为能力提升。

[机器可读汇总](../evidence/webshop/stage1_ext/pool-summary.json) · [逐题数值及来源摘要](../evidence/webshop/stage1_ext/cohort-results.json) · [门控](../evidence/webshop/stage1_ext/gates.json)

## 队列、隔离与冻结协议

从原冻结 train 池 6,310 题中排除 W1 已采 200 题，保留原 manifest 的 ID 顺序，按 `random.Random(17).sample(..., 1200)` 固定抽样。新增 1,200 题与原 200 题、dev 100 题、test 500 题交集均为 0。只核对分区 ID 元数据，未打开、执行或评分封存 test 任务。

完整 train ID 队列见 [cohort.json](../evidence/webshop/stage1_ext/cohort.json)，运行原件位于 `runs/webshop/stage1_ext_collect/queue.json`；规范 payload SHA-256：

`981672e5fb2c94995ad6aa69bb3ac7d33b2d7c06fdb384d2f3f6a29389223688`

新 ID 数组 SHA-256 为 `07e777e15622c8c37cdafdbd3f082c8e8b00241ac7bc28880249021439cddb35`，队列审计见 [queue-audit.json](../evidence/webshop/stage1_ext/queue-audit.json)。WebShop test ID 数组摘要仍为 `90665ea613cd0fbe228814e0eb5e94c0c3446c41b67652cd86fe66d261e77cb1`。任务隔离不等同于商品互斥，商品索引是共享环境基础设施。

| 冻结资产 | 校验身份 |
| --- | --- |
| 分区 canonical payload | `e6ac8fb3b90330875efa7ac6eca67e59cd3dd6556d2dafd703308f0a489b014a` |
| Qwen/Qwen3-8B revision | `b968826d9c46dd6066d109eabc6255188de91218` |
| 原生环境包 | `2dbbceddd94bdd7f3fb5dd6a90ccde6f1aa58dd22db500cd3dab2dc5c18e9887` |
| Linux 依赖包 | `f916b10fa2eaeb2b79dbe83b573721014c00a8aa313826724d81b96d9d086dc0` |
| W1 原 wake 19 条 | `05281abff07b3a6bb3270bc4ca0b88704c45dc77f21d95e2e03fbdd46db055e5` |
| W1 原 dorm 19 条 | `5b6e1532b4c72df71e7862678748669f44ae116ba6c4ca4890fda4616bc4c9ab` |

运行前完成本地完整摘要核验，每个 GPU worker 加载前再次逐字节核验签名资产。采集/推理源码直接从已验证 W1 bundle 按文件复制并比对 SHA，不修改已归档的 W1 文件或其协议。模型 BF16、全部参数冻结；280 个 actor 的实际 Torch、Transformers 4.57.6、spaCy 3.7.2、NumPy 1.26.4 版本均与 W1 一致。

协议保持：no-think；根贪婪，动作输出上限 96 token；反思与子分支 temp=0.7、top_p=0.95；max_steps=15、max_depth=3、max_branches=16（包含根），每题最多 3 条严格翻盘；只在子分支第 0 个新动作前注入反思，后续历史不保留反思文本。反思生成沿用 W1 的 512-token 上限。原生商品索引、环境 seed=1000、两步提示历史和解析规则均不变。

## 并行执行与完整性

36 个作业采用合法 8 卡或 4 卡规格，共 **280 个常驻 GPU actor**：80 张卡各连续采 5 题，200 张卡各采 4 题，恰好 1,200 题。基础池 12 卡，弹性池 268 卡，提交前分别查询实时余量。官方快照确认 **280 张 MI308X 同时 RUNNING**。

每张卡仅加载一次 Qwen3-8B，任务间重置原生环境。每个 actor 执行 W1 已冻结的两条 train 环境前缀重放，观测、按钮和 score 一致；该检查不调用模型生成新轨迹，不是 dev 重跑。全部 280 个 actor 重放通过，全部 36 个作业退出 0 并处于 FINISHED，原始输出经 OSS CLI 取回并核验归档和逐题摘要。没有新增失败重试，也没有选择性重跑低分任务。

W1 原 200 条原始记录逐文件与原归档摘要一致，旧 wake/dorm 的 19/19 文件保持原 SHA；dev 基线文件与 W1 归档提交逐字节一致。ALFWorld、Retail 和 W1 原始归档保持不变。

[执行与归档来源](../evidence/webshop/stage1_ext/execution-summary.json) · [并发快照摘要](../evidence/webshop/stage1_ext/peak-concurrency.json) · [调度分配](../evidence/webshop/stage1_ext/schedule-audit.json)

## 严格合并入池规则

重新读取全部 1,400 题的成功/失败分支，沿用 W1 入池代码；没有将 W1 小池与新增小池简单拼接后直接作为训练集。

- wake：原根 score < 1.0；修正首动作合法且不同于原动作；子分支终局严格 score == 1.0。按 `(task_id, prefix_sha256, corrected_action)` 去重。prefix 是模型实际接收的 student_prompt；教师提示包含反思与已验证成功动作。W1 的 19 条 wake 全部逐字段保留。
- dorm：来自全部成功根与成功分支的合法、无反思正常延续步，严格排除子分支第 0 步；teacher_prompt == student_prompt。排除与完整 wake 同 `(task_id, prefix_sha256)` 的状态，按六类动作和 seed=17 均衡抽样至 188 条。旧 19 条 dorm 不强制保留，原文件不变；合并锚定池从全部 1,550 个合格状态重新抽取。
- 两池同状态交集为 0，与 dev/test 的任务 ID 交集均为 0。没有放宽严格终局成功条件，没有将部分分数、相同动作或重复状态补入主池。

## 动作类型分布与偏斜

| 动作类型 | wake 条数 | wake 占比 | dorm 条数 | dorm 占比 |
| --- | ---: | ---: | ---: | ---: |
| search | 77 | 40.96% | 31 | 16.49% |
| click[product] | 31 | 16.49% | 31 | 16.49% |
| click[option] | 45 | 23.94% | 31 | 16.49% |
| click[Buy Now] | 0 | 0.00% | 32 | 17.02% |
| click[details] | 12 | 6.38% | 31 | 16.49% |
| click[Back/Next/Prev] | 23 | 12.23% | 32 | 17.02% |

重点观察：wake 中 search 为 77/188（40.96%），较按类均衡的 dorm 高 24.47 pp；Back/Next/Prev 为 23/188（12.23%）；**Buy Now 修正为 0 条**，而 dorm 中有 32 条（17.02%）购买锚点。因而本池主要提供搜索与商品/选项选择的修正，不包含直接购买动作的正向纠错监督。尚未训练，不能据此声称已消除动作先验漂移；这组分布应作为 W2 消融的冻结数据条件。

## 冻结文件与 OSS 回读

新冻结池位于授权运行目录 `runs/webshop/stage1_ext_collect/frozen-pools/`：

- wake：188 条，SHA-256 `101b3cc78c9ec22981ca57e04efb2928645e5d0d8c46e70e51f280f7a357d680`
- dorm：188 条，SHA-256 `c0884831a65de4c9a16ceaece70d80bff82b1bd954c85296de0736133bc9f6f4`

两池和 summary 已上传本项目授权 OSS 的独立 `webshop/stage1_ext/` 前缀，完整回读摘要一致。恢复对象记录见授权源仓的 `evidence/webshop/stage1_ext/frozen-pools-oss.json`；公开快照只提供数值与文件摘要，不发布原始提示、轨迹或训练池。

## W2 数据门控与暂停状态

| 门槛 | 证据 | 判定 |
| --- | --- | --- |
| 全部 1,400 题有效完成，确定性通过 | 原 200 + 新 1,200；280 个 actor 重放通过 | 通过 |
| 严格 wake 至少 100 条 | 188 条 | 通过 |
| 等量、分层、零同状态重叠的 dorm | 188 条，六类各 31–32 条，重叠 0 | 通过 |
| 零 dev/test 泄漏 | 任务 ID 交集 0，test session 0，dev 未重跑 | 通过 |

**W2 数据门槛通过；按用户要求暂停，训练未启动。** 后续如获准启动 W2，应使用本轮 188/188 合并池，并复用 W1 的 5/100 dev 裸基线，不应继续使用旧 19/19 小池。封存测试仍不打开。

实现入口：`scripts/nebula/prepare_webshop_ext.py`、`submit_webshop_ext.py`，以及 `scripts/collect_webshop_ext.py`、`assemble_webshop_ext.py`、`finalize_webshop_ext.py`。本轮已有 WebShop 动作/严格入池的 5 项单元检查及新脚本语法检查通过；运行身份以冻结 W1 源码哈希、模型/环境摘要和逐题来源为准。
