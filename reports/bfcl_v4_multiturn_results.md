# BFCL-V4 多轮实验进度

2026-12-10，Step 0 进行中，尚无可报告的任务成功率或训练收益。

固定 `bfcl-eval==2026.3.23`，原始 wheel SHA-256 为
`3bb6dfa5f0c68ad403c9ec50b00db2bb3b4cc9b38ab1ff33f48fe30d853d3a0a`。
五类各 200 条，共 1,000 条。Composite 来自该官方发行包的
`unused_datasets`，不应描述为当前默认 leaderboard 的完整多轮聚合口径。
无联网 web_search，无付费外部 API。

固定身份哈希分层，seed=17，每类 R1/R2/dev/test 为 80/40/30/50，
合计 400/200/150/250，严格身份零交集。
[冻结清单指纹](../evidence/bfcl_v4_mt/freeze-summary.json)（私有清单 `manifests/bfcl_v4_mt_split.json`）SHA-256：
`64ba2279810a88804238de98e9a8dd1d3bdfc61e73a75dbc83aaed4e4afa6262`。
任务和答案仅在 Jindo 的独立角色分区及私有 OSS 中保存；本地清单仅含身份与哈希。

已有 Qwen3-8B / Qwen3-14B 均通过 H20 单卡真实模型验收：32 槽零残差
原生分段 logit 差精确为 0，KV 与非零 LoRA 六 token 连续生成均与完整前缀
逐步 argmax 一致。详见 `evidence/modern_benchmarks/*-model-preflight.json`。

8B、14B 各 25 条 train_r1 冒烟已提交，单步上限 256 tokens、no-think、贪婪解码。
首次因 Jindo 不支持官方只读 schema 加载器的 POSIX flock，在第一条模型执行前失败；
已改为从固定官方文件只读加载，保持 schema 及 holdout 语义，重新提交。不计为模型失败。
官方已知答案的 checker 自检与真实模型重跑确定性验收分开记录；前者不能替代后者。
基座尚未锁定；未开始 dev、训练、自反思采集或盲测。

九组所有两两比较共 36 对已在开发评测之前预设，见
[统计协议](../evidence/modern_benchmarks/statistical-protocol.json)。
严格通过率使用双侧精确 McNemar，任务级 Bootstrap 20,000 次、seed=17、95% CI，
各基准各指标的比较族内 Holm 校正。仅使用预设最终步，不按 dev 选检查点。

下一步：完成真实模型甜区与 20 条两次重跑验收，再按目标进入 Step 1。
