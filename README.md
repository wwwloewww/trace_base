# TRACE Base · Agent 能力缺失诊断与自迭代

本项目研究如何让冻结的 Qwen3-8B 从自己的失败交互中学到局部行为修正，并在后续交互中保留原有能力。当前主线在 ALFWorld 上回退失败轨迹，寻找能使任务成功的反事实动作，再用在线自蒸馏把修正写入 32 槽残差 KV。对成功分支的正常交互步，用冻结裸学生约束输出分布，减少模块在无需纠错时造成的动作偏移。

**进度截至 2026-12-05。Stage 3-c 已完成，Stage 4 尚未启动。** 92 局 ALFWorld `valid_seen` 开发评测中，裸学生为 **13/92**，带函数级休眠锚点的第一轮 KV 为 **40/92**，LoRA 为 **41/92**，第二轮 KV **M² Step 36 为 47/92**。M² 相对第一轮 KV 配对 10 胜 3 负，差值 +7.61 pp，精确 McNemar p=0.0923。该检查点未通过自动训练门槛，经人工批准进入这次开发评测。

## 阅读顺序

1. [接手文档](docs/HANDOFF.md) 汇总方法、实验账本、目前可下的结论和代码入口。
2. [Stage 3-a](reports/alfworld_stage3a_results.md)、[Stage 3-b](reports/alfworld_stage3b_results.md)、[Stage 3-c](reports/alfworld_stage3c_results.md) 保留实验配方、配对统计和行为变化。机器可读汇总在 [evidence/alfworld](evidence/alfworld/)。
3. [ALFWorld 执行方案](新主线执行方案_顶会锚点复现与休眠KV门控验证_2026-12-04.md) 和 [论文证据草稿](论文核心进展与证据源汇编_ICML2027_2026-12-04.md) 记录设计演变。阶段报告和接手文档反映较新的实际进度。
4. [Retail 历史入口](README.retail-history.md) 串联 TRACE 风格的能力诊断、知识包、示范及软提示实验。[D2](reports/diag_d2_summary_2026-12-03.md) 和 [D5-v2 收口](reports/diag_d5_v2_first_checkpoint_results_2026-12-04.md) 记录转向 ALFWorld 前的主要证据。

## 本地入口

使用项目独立的 Python 3.12 / uv 环境。以下命令读取配置并跑离线模拟。

```sh
uv sync --frozen
uv run --frozen trace-base validate
uv run --frozen trace-base mock --run-dir runs/offline-smoke
```

公开快照包含源码、脚本、测试、配置、研究文档和数值汇总。GPU 复算需要另行取得权重、ALFWorld 数据和经授权的运行资产，并配置自己的平台与存储。内部平台地址、租户及存储标识已替换为示例值。原始运行证据路径可以在报告中查到。ALFWorld `valid_unseen` 和 Retail 独立测试继续封存。
