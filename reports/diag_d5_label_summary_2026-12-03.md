# D5 决策轮次标注结果

已完成 108/108 条 train_demo 轨迹、1316/1316 个决策轮次。模型为 Qwen4-Max，开启思考，reasoning_effort=xhigh。

| 技能 | fail | pass | not_applicable | uncertain |
| --- | ---: | ---: | ---: | ---: |
| A | 97 | 1015 | 200 | 4 |
| B | 75 | 123 | 1116 | 2 |

所有结果通过结构、覆盖范围和证据索引边界校验；前5条冒烟的hindsight已人工检查。此校验不代表全部标注语义无误，也不代表教师纠错成功。两条格式不合格结果及一条无响应请求保留原始记录并分别重试一次。

下一步按最新诊断方案抽取Skill A/B各10个fail turn，检验完整思考+修正动作的纠错率及元词汇泄漏；达到门槛后方可进行全量logit缓存和训练。独立测试集未用于本阶段。

原始证据：`runs/diag-d5/skill-labels-v1/summary.json`，逐轨迹`labels.json`及原始API响应。
