# BFCL-V4 多轮实验进度

2026-12-10，Step 0 已通过；Step 1开发Bare已完成，R1采集正在运行，训练及测试未执行。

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

Step 1 已启动：两张 H20 各执行 75 条 dev Bare，另三张各执行 134/133/133 条
train_r1 首轮采集。R1 单题工程试运行已完成：根失败、两层回滚均未翻盘，
前缀复现、触发步经验隔离与 OSS 完整回读正常；不将工程通过写成能力收益。
[试运行证据](../evidence/bfcl_v4_mt/r1-pilot.json) · [派发状态](../evidence/bfcl_v4_mt/step1-status.json)。

首次扫描每题只用一组反思种子；仅在完整扫描后，若冻结目标仍未达到，
才对仍失败的题追加最多两组种子。深度≤2，每五局原始记录单独归档 OSS 并完整回读。
第5卡原缺少旧四卡的8B缓存路径，启动前退出，未执行模型案例；已从项目现有OSS归档
恢复到Jindo并逐文件校验SHA，重启原分片。未下载外部权重、未改变冻结基座选择。

数据池冻结及六组匹配训练入口已实现，尚未执行训练。固定完整wake一轮，
六组共享wake行号、顺序和逻辑rank种子；锚定组保持4+4，M²保持2+2+4，
使用预设学习率与4步warmup/余弦衰减。训练输出只写Jindo并归档OSS。
M²更新数按R2约1.1 epoch计算，不继承历史协议的40步最低限制。

九组所有两两比较共 36 对已在开发评测之前预设，见
[统计协议](../evidence/modern_benchmarks/statistical-protocol.json)。
严格通过率使用双侧精确 McNemar，任务级 Bootstrap 20,000 次、seed=17、95% CI，
各基准各指标的比较族内 Holm 校正。仅使用预设最终步，不按 dev 选检查点。

每600秒回收本轮任务回执的协调器已准备；追加种子的全局扫描门控与五卡派发通过专门检查。

开发集150条Bare已完成：**8/150（5.33%）**，工具调用解析率819/836（97.97%），
强制退出0。五类各30条：Base 4、Composite 0、Long-Context 2、Missing Functions 0、
Missing Parameters 2。两路结束回执及所有轨迹分块完整回读通过，
见[开发裸基线](../evidence/bfcl_v4_mt/dev-bare.json)。开发结果不触发基座改选或训练调参。
空出的两卡正在从R1清单末端预采裸根轨迹，按同一冻结门控/种子进入公共缓存，
不额外反思，不改400题首次完整扫描及后续种子准入。

下一步：完成 R1 首次完整扫描，按预设门槛冻结训练池；不足时执行授权内的追加种子，不按开发成绩修改训练方案。

后续入口已补齐（工程准备，不代表已执行实验）：

- `modern_collect_bfcl.py --round 2` 仅允许挂载固定最终M¹与读取200题train_r2；禁止借用R1缓存、开发/测试任务及未经预设的额外种子。
- `modern_finalize_bfcl_pool.py --round 2` 按实际W2数量与均衡D2覆盖冻结；W2<40按原协议记录跳过M²，W2达标但D2不足则报告，不能把它伪装成预设跳过。
- `modern_build_playbook.py` 只使用冻结R1 wake，一次本地生成，保留完整规则并核验10–15条、400–600 tokens；不按dev结果重写。
- `modern_freeze_bfcl_finals.py` 核对实际最终训练步、六组wake配对和M²逐比特回滚，冻结完整组表；dev覆盖全部150题后才能创建唯一test放行记录。
- `modern_eval_bfcl_final.py` 仅使用冻结组表中的最终载体；已完成的dev Bare复用，测试恢复仅复用已完成轨迹，不重新采样。

本轮相关CPU检查共33项通过；上述新增后续入口尚无GPU训练/最终评测实测结果。

最终配对统计入口为`modern_summarize_results.py`：只读取已完整回读的轻量评测回执，
严格核对全部组的任务身份、同型H20、最终载体与冻结划分；矩阵不完整时拒绝汇总。
总体36对比较保持预设统计族，执行双侧精确McNemar、任务级20,000次Bootstrap
（seed=17）和Holm36校正。若按预设门槛跳过M²，涉及它的未执行比较保留为
保守的未检验位置，不把比较族从36事后缩小。子类区间仅作描述性统计。
统计模块也支持DeepPlanning程序约束分的配对置换检验；目前没有真实最终矩阵结果。
新增统计模块5项检查通过，累计相关检查38项。

slot01裸根预采在85条后遇到一次归档回读SHA不一致；事后连续3次Jindo/OSS对比均为
相同的1,146,714字节、SHA `c42fc182c3987335c66139f4564b9f4f0973f37c2da9bdca19f72a32172823c9`。
只能确认瞬时一致性故障，不能据此声称模型失败或确定单一存储根因。
修复将临时压缩包移至项目已有tmpfs，并对同一确定字节串最多执行3次上传/完整回读；
协调器仅对已识别的基础设施错误有限续跑，保留完成案例与旧失败回执，不重采模型失败。

修复后的slot01已越过故障点：复用85条旧根轨迹，累计进度93/100，新增8条；
推进至第91条证明第一个新回传分块已完成代码要求的完整回读。
slot04首批100条已结束、全部分块和控制归档校验通过，已接续其余尚未缓存的R1根轨迹。
裸根预采只是加速缓存，不等于获得同等数量的严格翻盘训练样本。
