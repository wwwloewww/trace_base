# Kimi 最高思考示范版首次 CSPD 训练

2026-12-01 提交训练 Job 4571088；首次官方查询状态 NEW，尚未证明开始训练或分配 A100。实时资源查询返回 AUTH_OR_ACCESS_HTTP_302，按用户已授权的已知 A100 池排队，未以历史余量代替实时空闲。

训练数据冻结为 `kimi-highest-loop-v1-early-r3-prefix6`：前两轮全部 28 条与第三轮先完成的连续 6 条，先冻结批次后评分，不按结果选择。34 条中 26 条准入，覆盖 12 个训练任务，导出 340 个 assistant 训练样本。其余示范生成继续，不能改写本次输入。

数据哈希：`dddd4febf0f37fe4f06c69dbf7cf6c845cd92f2a25d1a7c1cd37f391b24d2fad`。

配置 `configs/qwen-kimi-kimi-cspd-mb4-highest-v1.toml`；训练种子 17；单卡 A100，global batch 16，micro batch 配置 4 并启用实际显存测量，实际采用值待训练报告确认。学生 Qwen3-8B 冻结，训练 CSPD 软提示；这是第一个能力的首个 Kimi 示范候选，不是已准入能力模块。

回执与输入位于 `runs/kimi-highest-loop-v1/early-admission-r3-prefix6/`。训练 Job 已接受不等于训练成功；结束后通过 OSS CLI 回收并校验训练报告与软提示权重，再在固定的 20 个开发任务上执行配对评测。独立测试集继续隔离。

## 回收结果与开发验证

首次 Job 4571088 在 GitHub 固定依赖拉取阶段失败，未开始训练。进程级 Git HTTP/1.1 修复后，同数据、配置和种子重跑 Job 4571149；平台 COMPLETED，worker returncode 0，训练完成 210/210 步。OSS 归档 9 个文件的内部清单哈希校验通过，包含训练状态。原输入用于提交台账后含预留记录，因此重跑重新导出最小训练台账，并单独使用 submissions.sqlite；两次输入元数据及 dataset_hash 一致。

候选 artifact_identity：`c4429daefe700db5aa411e8ca783128ecb0d03d5e5b98b7175eb075c5ab04ebe`。实际 NVIDIA A100-SXM4-80GB；micro batch 4 OOM，2 可运行但实测速率未优于 1，选择 1；global batch 16 保持不变。

开发验证位于 `runs/validation-kimi-highest-cspd-v1`：固定 20 个任务 × 3 个种子 × 裸学生/候选两组，共 120 条。配置 8 个 A100 和 4 个 L20 队列槽位，不代表已占用 12 张卡。原 13 项行为判据已冻结，Qwen4-Max xhigh，未加入训练专属补充判据；尚未产生完整开发验证结论。

同日 DeepSeek 开发反馈修订版累计生成 42 条、准入 32 条，覆盖 13 个训练任务，提交 Job 4571977。Qwen4 与 Qwen3.8 各 20 个开发任务分析完成，独立知识包修订进程已启动。独立测试仍隔离，未注册新模块。
