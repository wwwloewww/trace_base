# 原生上下文软提示验证结果（2026-11-30）

两路各完成 120 条轨迹，组成 20 个 validation 任务 × 3 个种子的 60 个裸学生—软提示配对；无缺失或未评分样本。学生使用固定 Qwen3-8B 原生上下文（40960），软提示权重仍来自原 16K 训练，不声称按新上下文重训。

| 权重 | 裸学生成功 | 软提示成功 | 成功率差 | 软提示胜/负 |
| --- | ---: | ---: | ---: | ---: |
| 原始软提示 | 18/60（30%） | 8/60（13.33%） | −16.67 个百分点 | 7/17 |
| CSPD 软提示 | 21/60（35%） | 12/60（20%） | −15 个百分点 | 7/16 |

两版均低于各自配对裸学生基线，不注册为有效模块。两路裸学生是独立执行的轨迹，不能用跨路裸学生差异宣称 CSPD 的因果收益。当前结果针对 Qwen 标注→Kimi 知识包→DeepSeek 示范训练的这两份冻结权重；不代表正在生成的新 Qwen/Kimi 示范路线结果。

明细：`runs/validation-qwen-kimi-a1-native-v2/final-paired-summary.json` 和 `runs/validation-qwen-kimi-cspd-native-v1/final-paired-summary.json`。原始路线一次 worker 超时已重跑；最后两条排队样本在原 H20 作业确认 STOPPED 后转 L20，保持任务、种子和 canonical trajectory ID。两条 L20 归档已通过 OSS CLI 回收校验。

归档限制：CSPD 的 `trace-capacity-val-qk-cspd-native1-prompt-t105-s101.tgz` 返回 OSS NoSuchKey；本地评分轨迹保留，因此评分完整但该作业的 worker 归档不完整。

后续：依用户要求，对 Qwen4-Max-xhigh、Qwen3.8-Max-max 的知识包示范持续补采至至少 24 条合格示范且覆盖 12 个训练任务；Kimi 知识包示范继续生成。新训练使用独立数据与权重身份，不覆盖本轮负结果。
