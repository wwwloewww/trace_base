# D5 32B 特权教师纠错体检

固定20个训练前缀，Qwen3-32B BF16，MI308X，原生 efficient SDPA，batch 2；采样0.6/0.95/20，最多4096个新token。提示与8B正式体检相同，裁判Qwen4-Max xhigh。

- 合格7/20（35%）：Skill A 4/10，Skill B 3/10。8B为6/20（30%），仅多1条，不能证明稳定提升。
- 19条可解析，1条格式失败；4条思考引用纠错提示来源。泄漏与纠错失败可能重叠。
- 常见失败：忽略已有订单证据、重复错误操作、心算替代calculate、引用纠错提示。
- 初始6个Flash worker因变长padding mask不受支持失败，没有语义输出；改用efficient后完成全部20条。基础设施失败不计入上述分母。

后续按已指定32B教师生成全部失败候选，仅纳入逐条有效、合法、无泄漏且不确定性为假的目标。80%/60%规则用于决定8B是否升级，并非用户指定的32B整体停机线；35%不是质量通过声明。全部172条中复用20条，剩余152条生成；成功锚定250条独立并行生成。尚未开始全量logit缓存或载体训练。

证据：`runs/diag-d5/teacher-probe-32b-v1/judgment_summary.json`、各`judgments/*/verdict.json`；完整生成清单`runs/diag-d5/teacher-full-32b-v1/manifest.json`。独立测试集未读取。
