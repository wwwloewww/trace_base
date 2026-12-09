# BFCL-V4 多轮实验进度

2026-12-10，Step 0 已通过，进入 Step 1；尚无开发、测试或训练收益。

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
此前“基座待定”已由下方正式锁定结果取代；尚未开始训练或盲测。

有效协议 `history-clean-v1` 下，8B no-think 的 25 条训练集冒烟成功 **3/25（12%）**，
工具调用解析率 **98.55%**，满足预设甜区 [8%, 65%] 与解析率 ≥85%。
证据：[8B 冒烟摘要](../evidence/bfcl_v4_mt/8b-smoke.json)。
14B 正确格式对照为 **4/25（16%）**，解析率 **97.73%**。
8B 在前 20 条 train_r1 上两次真实重跑共 40 条：**0 判分翻转，全部生成 token 序列一致**。
按预设“8B 满足甜区则优先”规则，正式锁定 **Qwen3-8B no-think、贪婪解码、单步256 tokens**，
不因 14B 点估计更高改选基座。
[14B 冒烟](../evidence/bfcl_v4_mt/14b-smoke.json) · [实际重跑](../evidence/bfcl_v4_mt/determinism.json) · [冻结选择](../evidence/bfcl_v4_mt/base-selection.json)。

后续修复了生成 EOS 被重复放入对话正文的问题：原始 completion 继续保留 EOS，
可见 assistant 正文只保留回复内容，由 chat template 负责边界。
修复前模型冒烟和重跑记录全部不纳入科学门控，独立目录 `history-clean-v1` 从零重跑。
五类各五条官方已知答案均已通过 checker 自检；这仍不等于真实模型重跑验收。

下一阶段的原位回滚、仅触发步经验注入和严格 train 角色 wake/dorm 构造代码已准备，
回归检查验证经验不会残留到后续正常步；尚未执行采集或训练。
`scripts/modern_collect_bfcl.py` 在加载任何模型前检查正确协议下的 40 条实际重跑门控，
再按固定 train_r1 分片执行最多三组反思种子、depth≤2 回滚；每五个游戏的原始记录
单独归档 OSS 并完整回读。当前尚未提交该采集。

九组所有两两比较共 36 对已在开发评测之前预设，见
[统计协议](../evidence/modern_benchmarks/statistical-protocol.json)。
严格通过率使用双侧精确 McNemar，任务级 Bootstrap 20,000 次、seed=17、95% CI，
各基准各指标的比较族内 Holm 校正。仅使用预设最终步，不按 dev 选检查点。

下一步：并行推进 150 条 dev Bare 基线与 train_r1 回滚工程试运行，通过后扩展正式采集。
