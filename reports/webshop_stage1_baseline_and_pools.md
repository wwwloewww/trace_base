# WebShop Stage W1：裸基线与反事实池结果

截至 2026-12-06，**W1 已完成；W2 不放行，完成归档后暂停。** 全程零训练、零百炼 API 调用。ALFWorld 阶段正式封口，Retail Stage 4-a 保持暂停；WebShop test 与 Retail 独立测试继续封存。

## 主要结果

| 项目 | 结果 |
| --- | --- |
| dev 裸基线 | **5/100（5.00%）**；平均连续得分 **0.250726** |
| dev 平均耗时 | 17.33 秒/局；含 reset 的测量为 17.33 秒/局，不含模型加载 |
| train 根轨迹 | **8/200（4.00%）**；平均连续得分 0.222992 |
| 回滚采集 | 2576 条根/分支轨迹，14 个原失败任务产生严格终局翻盘 |
| 冻结池 | 23 条原始严格候选，去重后 **wake 19 / dorm 19**；正常延续步候选 185 条 |
| W2 门槛 | 确定性通过，100 局完整基线及 95 pp 上界空间通过；**wake 未达 100 条，不进入训练** |

翻盘任务数与候选条数是采集结果，不是训练后成功率。W1 没有训练或验证任何参数模块。

## 环境与上游对齐

上游为 [LEAFE / Counterfactual-Distillation](https://github.com/motigrez/Counterfactual-Distillation)，核对提交 `d76a45cdd834cc587f781aae4079d827fa5923fa`。使用其 vendored 原生 WebShop、SimServer / SimBrowser、Lucene 搜索和原生 reward；没有云端用户模拟器或模型裁判。

- small 索引，1,000 个实际加载商品，6,910 个合成目标；`human_goals=False`，环境 seed 固定为 1000。
- 最多 15 步、最近 2 步历史、历史提示超过 13,000 字符时回退到无历史模板，复用上游原始提示模板。
- 学生为冻结 `Qwen/Qwen3-8B`，revision `b968826d9c46dd6066d109eabc6255188de91218`；MI308X 192 GiB，BF16，原生 efficient SDPA 与显式 KV-head 展开，不使用 CUDA 扩展。
- GPU 实测 Torch `2.10.0+rocm7.2.0.gitb6ee5fde`；隔离目录优先加载 Transformers 4.57.6、spaCy 3.7.2、NumPy 1.26.4。PySerini 0.17.0、jdk4py 17.0.9.2、spaCy 英文模型 3.7.1 均固定。GPU 使用平台 Python 3.10；Mac 预检独立 uv 子环境为 Python 3.10.22。
- 没有用项目 CUDA lock 覆盖平台 ROCm Torch。固定组件清单为 `thirdparty/webshop-linux-requirements.txt`，另保留平台 Torch 和已校验 spaCy 模型 wheel；实际可复用 Linux 依赖包有完整 SHA-256。

商品数据来自固定公共镜像 revision `ce990fff5aee388db2706f07820c578ab68e0453`，三文件字节数与 SHA-256 见 [资源清单](../evidence/webshop/stage1/catalogue-assets.json)。原始 Google 下载不可达，未取得其官方摘要，不能声称镜像与 Google 原文件逐字节相同。Lucene 文档 SHA-256 为 `353cfab6bb6673ac2b8a39cf23e11499d2e345550a65cea4ed6b909b09844af0`；逐个索引文件摘要及 Mac 依赖版本见 [环境预检](../evidence/webshop/stage1/environment-preflight.json)。

## 数据隔离与确定性

| 分区 | 全量任务 ID 数 | 本轮模型任务数 | 约定 |
| --- | ---: | ---: | --- |
| train | 6,310 | 200 | 从原上游 train 范围 500–5499 中，剔除 dev 后按 seed 17 抽取 |
| dev | 100 | 100 | 从原上游 train 范围按 seed 101 抽取；前 10 个固定任务比较两种解码 |
| test | 500 | **0** | 原上游索引 0–499，持续封存 |

三集两两交集均为 0。完整 ID 清单、采集顺序和配置存于授权源仓的 `manifests/webshop_stage1.json`；公开快照省略封存 ID 清单，仅保留摘要。

各 ID 数组按规范 JSON 序列化的 SHA-256：

| 分区 | SHA-256 |
| --- | --- |
| train | `c2769f5be9a12277e28621f3e3780f83f8e72122b67e8a418bd982e0bce3f22c` |
| dev | `62d98a407670d4b41746c3d0e0d0a29f1f2f4f555e27330a9efcbe5733aeac63` |
| test | `90665ea613cd0fbe228814e0eb5e94c0c3446c41b67652cd86fe66d261e77cb1` |

manifest 规范 payload 摘要为 `e6ac8fb3b90330875efa7ac6eca67e59cd3dd6556d2dafd703308f0a489b014a`。完整分区审计见 [split-audit.json](../evidence/webshop/stage1/split-audit.json)。共享商品目录是环境基础设施，任务隔离不代表商品互斥或新商品泛化。

两个 train task 的相同搜索、选商品、可选规格和购买前缀，在分别重建的 Mac 原生环境中重复执行，观测逐字符、按钮列表与 score 全部相同；MI308X Linux 逐状态重放也通过。全部 290 个主任务 GPU actor 通过了同一原生重放检查。分区门控覆盖构造函数及购买终局的隐式 reset，test session 数始终为 0。

单卡 2 局 smoke：模型加载 10.09 秒，峰值分配显存 15.79 GiB，23/23 步格式及合法性通过，严格成功 0/2。这两局仅用于 train 环境连通验收，不混入 dev 基线。

## 解码探针与冻结配置

先完成同一前 10 个 dev task 的双模式比较，再锁定正式模式。

| 模式 | 严格成功 | 平均 score | 格式合规率 | 合法动作率 | 平均秒/局 |
| --- | ---: | ---: | ---: | ---: | ---: |
| no-think，贪婪，96 输出 token | 1/10 | 0.268571 | 100.00% | 99.07% | 10.74 |
| think，512 输出 token，temp=0.6 / top_p=0.95 / top_k=20 | 0/10 | 0 | 18.00% | 18.00% | 211.08 |

think 的 150 步中有 123 步达到上限且未解析出动作；未发生超过 512 token 的单次输出。此结果针对短思考预算，不能解释为思考模式的一般能力。按事先冻结的“格式至少 95%、合法率至少 90%、有合法搜索及购买则优先 no-think”规则，正式固定 no-think。前 10 局的该模式结果直接复用至完整 100 局，不重复挑选。

Qwen 模板会在输入中打开 `<think>`，解析器因此要求思考 completion 明确出现 `</think>` 后才解析动作。加固后的解析与实际探针全部 258 步动作一致，没有执行思考内部的示例动作。无思考模式只要求 `<action>`，这是与上游强制思考格式的显式差异。

## 完整 dev 行为画像

共 1,160 步，格式合规率 100%，合法动作 **1,159/1,160（99.91%）**，未出现输出截断。

| 动作类型 | 步数 |
| --- | ---: |
| search | 118 |
| click[Back/Next/Prev] | 677 |
| click[product] | 169 |
| click[details] | 79 |
| click[Buy Now] | 45 |
| click[option] | 71 |
| illegal | 1 |

`Back/Next/Prev` 占 58.36%。3 局出现重复相同查询，连续搜索局数为 0；55 局未发生合法购买便耗尽 15 步，其余 45 局完成购买，其中 5 局严格成功。失败多数发生在格式正确、动作合法的交互中，不能将低成功率归因于解析失败。

重复查询按同局完全相同的规范化 `search[...]` 至少两次计数；连续搜索按相邻两步均为 search 计数。这些是行为统计，不将所有搜索调整判为错误循环。逐任务数值见 [cohort-results.json](../evidence/webshop/stage1/cohort-results.json)。

## train 翻盘与 wake / dorm 冻结

200 个固定 train 任务，根贪婪，反思和子分支 temp=0.7、top_p=0.95；树深不超过 3，至多 16 次根/分支尝试（包含根），每题最多保留 3 个成功修正。总计 2,576 次尝试，包括 200 根、2,376 子分支，平均每题采集 134.03 秒。

wake 同时满足：原根 score≠1、修正首动作合法、与原动作不同、子分支终局 score=1。保留学生提示、含反思与成功动作的教师提示、原/修正动作、可执行动作及来源。按 `(task_id, prefix_sha256, corrected_action)` 去重，其中 prefix 是模型实际接收的 student_prompt；另存完整重放历史摘要，避免截断历史造成相同模型输入被重复计数。

dorm 只来自成功根或成功子分支的合法、无反思正常延续步，排除子分支第 0 个修正步；teacher_prompt 与 student_prompt 完全相同。按动作类别、固定 seed 17 均衡抽样，与 wake 的同任务同输入状态交集为 0，两池与 dev/test 任务交集均为 0。

| 动作类型 | wake | dorm |
| --- | ---: | ---: |
| click[Back/Next/Prev] | 4 | 4 |
| click[Buy Now] | 0 | 3 |
| click[details] | 2 | 3 |
| click[option] | 4 | 3 |
| click[product] | 3 | 3 |
| search | 6 | 3 |

最大 wake 类别为 search，6/19（31.58%）；本批没有出现类似 ALFWorld 87.91% 导航修正的单一动作支配，但样本量仅 19 条。当前限制是严格翻盘数量不足。

冻结文件在授权运行目录 `runs/webshop/stage1_baseline_and_pools/frozen-pools/`：

- wake SHA-256：`05281abff07b3a6bb3270bc4ca0b88704c45dc77f21d95e2e03fbdd46db055e5`
- dorm SHA-256：`5b6e1532b4c72df71e7862678748669f44ae116ba6c4ca4890fda4616bc4c9ab`

冻结的两池与汇总已上传授权 OSS 前缀并完整回读校验，恢复位置记于源仓 `frozen-pools-oss.json`。原始轨迹、提示和训练池不进入公开快照。[pool-summary.json](../evidence/webshop/stage1/pool-summary.json) 保留规模和分布；[train-collection.json](../evidence/webshop/stage1/train-collection.json) 保留来源摘要、深度与生成配置核验。记录到的反思 token 数仅覆盖成功解析的反思提案，不能作为全部反思生成用量。

上游 WebShop 在整个子分支持续保留经验，本实现按复用的 ALFWorld 逻辑只在首个修正步注入；正常延续步因此可以作为无反思锚点。这一差异必须在后续 LEAFE 对照中保留说明，不能声称已完成严格原论文复现。

## 算力执行、恢复与证据

首次主批申请 290 卡位，使用基础池 12、弹性池 278；实际平台快照记录至少 **284 张主任务卡同时 RUNNING**。6 卡尾批在 worker 启动前因平台仅接受 1/2/4/8 等规格而拒绝，改为 4+2 卡补齐未执行的 6 个 dev 任务。最终 39 个有效主作业覆盖 290 个不同任务，模型在每张卡常驻，回滚树内不重复加载。初始单卡另有一次数据打包遗漏导致的失败；两项失败均保留，没有选择性重跑低分轨迹。

所有有效主任务退出 0，OSS 归档全部取回并校验，模型 revision、环境包、依赖包与生成相关源码哈希一致。所有本阶段远端任务已终止并释放；未操作其他项目或旧任务。

- 环境包 SHA-256：`2dbbceddd94bdd7f3fb5dd6a90ccde6f1aa58dd22db500cd3dab2dc5c18e9887`
- Linux 依赖包 SHA-256：`f916b10fa2eaeb2b79dbe83b573721014c00a8aa313826724d81b96d9d086dc0`
- [执行汇总](../evidence/webshop/stage1/execution-summary.json) / [门控结果](../evidence/webshop/stage1/gates.json) / [当前状态](../evidence/webshop/stage1/progress.json)

运行时旧 `packages` 字段扫描了平台与隔离目录的重复 distribution，可能显示平台版本；最终版本以固定依赖包、优先 PYTHONPATH 和补提交进程直接记录的 loaded_versions 为准。元数据记录已修正，不改变任何已执行轨迹。新增 WebShop 与所选既有 ALFWorld 的 12 项单元测试通过，真实环境验收由上述重放和 GPU 输出提供，不能用单元测试替代。

源码与原始运行的关联以逐文件 bundle 哈希为准；最终源码提交是实验后的归档，不冒充所有任务运行时的 Git 提交。平台连接信息在公开快照中使用示例值。

## W2 决策

| 门槛 | 实测 | 判定 |
| --- | --- | --- |
| 纯本地确定性重放 | Mac / Linux 逐字符、按钮及分数一致 | 通过 |
| dev 完整且有至少 15 pp 上界空间 | 100/100 有效；成功率 5%，上界空间 95 pp | 通过 |
| 至少 100 条严格 wake、等量分层 dorm | 19 / 19 | **未通过** |

**不启动 W2，不启动训练。** 后续若调整采集方案，应建立新版本协议并重新获得推进指令，不把部分得分、重复状态或未严格翻盘的分支补入主池。封存测试继续不使用，ALFWorld 与 Retail 归档保持原状。
