# LEAFE 与 SDFT 源码核对

2026-12-04。两份上游源码已拉取到 `work/upstream/LEAFE` 和 `work/upstream/SDFT`。以下为固定提交的静态核对，运行结果另行记录。

## LEAFE：ALFWorld 回放与反事实分支

- 提交 `d76a45cdd834cc587f781aae4079d827fa5923fa`。采集直接用 `textworld.gym.register_game` 打开指定的 `game.tw-pddl`，启用 ALFWorld 的 `AlfredDemangler`、`AlfredExpert`，请求 `won` 与 `admissible_commands`。提示提供目标、局部观测和动作历史，以及当前可执行动作。默认文本配置关闭域随机化，官方版本化数据根为 `json_2.1.1`，三个目录对应 `train`、`valid_seen` 和 `valid_unseen`。[采集器](https://github.com/motigrez/Counterfactual-Distillation/blob/d76a45cdd834cc587f781aae4079d827fa5923fa/Counterfactual-Distillation/alfworld/collect_alfworld_rollback_and_data.py#L238-L366)
- 每 10 步或失败时让策略基于完整轨迹返回回退步 `τ` 和简短纠错经验。子分支重新打开同一 game，从头回放前 `τ−1` 个动作，在 `τ` 的提示中加入经验生成修正动作，其余步骤继续普通策略。环境状态靠确定性回放恢复。每组广度优先，默认深度 3、分支上限 100、每局 50 步、最多 3 个成功分支，根节点成功即收组。采集默认 8 组、temperature 0.7、单次生成上限 2048、保留最近 5 步历史。[回放与采集](https://github.com/motigrez/Counterfactual-Distillation/blob/d76a45cdd834cc587f781aae4079d827fa5923fa/Counterfactual-Distillation/alfworld/collect_alfworld_rollback_and_data.py#L372-L704)
- 实际筛选依据是环境 `info['won']`，归一后的二值成功可记为 `reward=1`。采集代码另外保存 TextWorld 原始累计回报，verl-agent 的训练包装还将文本成功映射为 10。Gate 1 统一使用环境 `won` 判定，同时保存原始回报。源码在普通续跑动作后写 `branch.success`，若回滚修正动作本身结束游戏，则可能漏记成功。移植时在每次 `step` 后统一按终态判定，并核对回放到 `τ` 前的观测和可执行动作。
- 导出器对首轮成功做行为复习，对成功分支去掉经验后以修正动作做 SFT，另抽其他成功步作复习。Gate 1 的 `0→1` 只收原始根分支失败且重放后的可验证分支成功的同一游戏实例。应显式保留原状态、反思和修正动作，供 SDFT 教师条件化。论文从 GRPO 检查点出发，ALFWorld 的 Pass@1 并未超过 GRPO 对照。Gate 1 的 Qwen3-8B LoRA 是组合方法的新验收，+10–15 pp 是本项目目标。[导出器](https://github.com/motigrez/Counterfactual-Distillation/blob/d76a45cdd834cc587f781aae4079d827fa5923fa/Counterfactual-Distillation/alfworld/collect_alfworld_rollback_and_data.py#L732-L819) · [论文与超参](https://arxiv.org/html/2603.16843)

## SDFT：在线学生样本、Forward KL 与 EMA

- 提交 `d77573212fa0a3ae2eeb64b9b44db1c251f75e3e`。`main.py` 从同一 checkpoint 初始化学生和教师。学生提示是原问题，教师提示加专家示范并要求自行回答。`generate_from_teacher=False`、`num_generations=1`、`num_iterations=1`，每轮生成取当前学生的 `ŷ`。上游 vLLM 同步用于生成的学生权重。梯度累积可以切分同一个生成批次。[训练入口](https://github.com/idanshen/Self-Distillation/blob/d77573212fa0a3ae2eeb64b9b44db1c251f75e3e/main.py) · [生成及双上下文](https://github.com/idanshen/Self-Distillation/blob/d77573212fa0a3ae2eeb64b9b44db1c251f75e3e/distil_trainer.py#L1316-L1413)
- 学生和教师分别把**同一组 `ŷ` token IDs**拼到自己的上下文后。以各自的前缀对齐 next-token logits，按温度缩放，再对全词表取对数概率。教师 forward 无梯度。默认 `alpha=0` 为 `KL(π_T || π_S)`，先对词表求和，再对每条有效生成 token 取平均，最后按样本平均。入口跳过生成的前 3 个 token，截断屏蔽是可选项。vLLM 生成/训练后端分离时另有重要性修正。用同一 HF 模型生成和计算时可避免该后端差异。[损失](https://github.com/idanshen/Self-Distillation/blob/d77573212fa0a3ae2eeb64b9b44db1c251f75e3e/distil_trainer.py#L1590-L1691)
- 正式入口每次优化更新后同步教师，默认 EMA 系数 0.01，教师参数更新为 `0.99 * teacher + 0.01 * student`。关闭同步才是固定教师。LoRA 实现需跟踪学生 LoRA 所代表的有效权重，直接分别 EMA 两个低秩因子一般不等价于对有效权重做 EMA。移植需保留这一差异以及 Gate 1B 的载体边界，并在训练配置中记录。旧 D5 的离线教师答案、Top-64 缓存、思考与动作分权均不沿用于这一在线标尺。[EMA](https://github.com/idanshen/Self-Distillation/blob/d77573212fa0a3ae2eeb64b9b44db1c251f75e3e/distil_trainer.py#L110-L150) · [ICML 论文](https://proceedings.mlr.press/v306/shenfeld26a.html)

## Gate 1 对齐口径

训练回滚采集与 SDFT 更新使用 `train`，基线模式选择与门控只使用 `valid_seen`，保留 `valid_unseen`。同一游戏、种子、环境动作格式、时限和成功判定做裸模型与训练模型配对。先对比短思考和非思考的基线，记录合法动作率和用时。反事实成功动作进入教师上下文，默认训练采样始终由本轮学生从未加经验的状态生成，只有实测冷启动无法产生有效动作才按方案启用 GKD 混合。报告最终以基座与 LoRA 的开发成功率差值、配对胜负及区间判定 Gate 1A。
