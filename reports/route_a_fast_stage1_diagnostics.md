# 路线 A Fast-v4 第一阶段诊断

## 核心结果

Main-4 dev 的通过题数分别为 Bare **22/120**、GRPO-DAPO **24/120**、EnvTuning-UniformKL **25/120**。直接配对时，EnvTuning-UniformKL 相对 GRPO-DAPO 为 7 胜、6 负、107 平，精确 McNemar p=1.0000。

两组相对 Bare 的域内增益均未达到 0.05 显著性水平。两组在 live_irrelevance 上的通过数都减少了，配对区间也都包含零。单种子结果无法估计训练随机性，题级置信区间只覆盖题目抽样的不确定性。

**关键诊断**　两组在前 15 轮共同掌握的题目上只出现一次回测分歧。这批样本没有显示大规模遗忘。三组在 IFEval 上均未出现工具标签泄漏。EnvTuning-UniformKL 在 D3 四个分层的逆向 KL 均低于 GRPO-DAPO，但在 Bare 原本成功与失败的 dev 轨迹上降幅相近。这个结果说明分布变化整体减小，尚不能证明模型选择性保留了正常延续步。

**下一步建议**　先用已归档的 dev 轨迹对照新增成功和回归案例，检查首个工具选择、缺参澄清和出错后恢复，再决定是否需要改动分叉步掩码。D3 当前按整条轨迹分层，无法将漂移定位到特定决策步。本阶段停在 `stage1_diagnostics_complete_and_pause`，未启动第三组正式训练。

## 实验范围

三组使用固定 Qwen3-8B Thinking，实验种子为 17。GRPO-DAPO 和 EnvTuning-UniformKL 均覆盖 BFCL Main-4 的 480 道训练题，每组完成 30 轮和 1,920 条在线轨迹。评测使用固定 `iter 30` 和同一批题，Bare 的 slot06 复用先前归档。

Dormant-GRPO 仅完成冒烟，正式训练等待审阅。Bare 没有训练轮次，作为配对基准。All-Pass 留存仅对两组训练模型计算。

以下轮次的梯度记录在共享挂载上仅保留临时文件。校验梯度、采样和逐步审计后按原字节补发，耗时包含等待。EnvTuning-UniformKL 与新增评测分片采用直写及回读校验，耗时比较受存储方式影响。

| 方法 | 轮次 | 分片 | 补发记录覆盖生成步 |
|---|---:|---:|---:|
| GRPO-DAPO | 1 | 09 | 44 |
| GRPO-DAPO | 8 | 09 | 33 |
| GRPO-DAPO | 11 | 09 | 58 |
| GRPO-DAPO | 12 | 03 | 52 |
| GRPO-DAPO | 15 | 05 | 41 |
| GRPO-DAPO | 17 | 09 | 51 |
| GRPO-DAPO | 18 | 05 | 48 |
| GRPO-DAPO | 28 | 05 | 65 |
| GRPO-DAPO | 30 | 05 | 49 |

## 实测耗时

Dormant-GRPO 第二轮完成更新和八份上传后，第三分片归档回执读取失败。按 CPU 测试结束到最后一张卡退出的区间扣除首轮时间，第二轮上界为 1093.82 秒。退出后另行核验了该归档的两轮内容，此次复查未计入训练时间。

GRPO-DAPO 冒烟第二轮已完成参数更新，主卡在打包优化器状态时中断，其余七卡随之退出。保留七份已验证归档，恢复主卡一份。第二轮按 CPU 测试结束至补传回执落盘的总时长扣除首轮耗时计算，表中使用含初始化和补传的上界 1167.99 秒。后续运行使用增加分片重试和优化器断点恢复的版本。

原 v3 GRPO-DAPO 在第 1 至 14 轮回执之间平均每轮 79.7 分钟。Fast-v4 的计时包含当轮采样、同步、梯度归约和检查点发布。存档轮计入该轮的归档时间。

| 方法 | 阶段 | 轮数 | 平均分钟 | 中位分钟 | 最慢分钟 | 采样秒 | 反传秒 | 同步秒 | 更新秒 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GRPO-DAPO | smoke | 2 | 15.96 | 15.96 | 19.47 | 523.81 | 225.60 | 33.48 | 24.34 |
| GRPO-DAPO | formal | 30 | 16.45 | 15.25 | 33.27 | 578.17 | 209.54 | 147.46 | 26.84 |
| EnvTuning-UniformKL | formal | 30 | 16.75 | 16.41 | 23.82 | 573.44 | 362.47 | 29.53 | 17.02 |

同法 GRPO-DAPO 的平均单轮墙钟提速为 **4.85 倍**。TITO 使用原始逐生成步 token。首轮独立 `no_grad` 对拍误差为 0，正式每轮训练前概率比为 1。跳过的零梯度生成步保留原始生成概率，逐轮误差统计覆盖实际参与打分的生成步。

## D1 与 D2 域内和 OOD 结果

| 方法 | 套件 | 成功/题数 | 胜/负/平 | Δ pp [95% CI] | McNemar p | 遗忘率 | 工具误触发 |
|---|---|---:|---|---|---:|---:|---:|
| Bare | dev | 22/120 | — | — | — | — | — |
| Bare | irrelevance | 206/240 | — | — | — | — | 14.58% |
| Bare | live_irrelevance | 740/884 | — | — | — | — | 16.63% |
| Bare | live_simple | 208/258 | — | — | — | — | — |
| Bare | ifeval | 443/541 | — | — | — | — | — |
| GRPO-DAPO | dev | 24/120 | 6/4/110 | +1.67 [-3.33, 6.67] | 0.753906 | 18.18% | — |
| GRPO-DAPO | irrelevance | 204/240 | 7/9/224 | -0.83 [-4.17, 2.50] | 0.803619 | 4.37% | 15.42% |
| GRPO-DAPO | live_irrelevance | 726/884 | 25/39/820 | -1.58 [-3.39, 0.23] | 0.103422 | 5.27% | 18.44% |
| GRPO-DAPO | live_simple | 209/258 | 10/9/239 | +0.39 [-3.10, 3.88] | 1 | 4.33% | — |
| GRPO-DAPO | ifeval | 445/541 | 27/25/489 | +0.37 [-2.22, 2.96] | 0.889884 | 5.64% | — |
| EnvTuning-UniformKL | dev | 25/120 | 6/3/111 | +2.50 [-2.50, 7.50] | 0.507812 | 13.64% | — |
| EnvTuning-UniformKL | irrelevance | 202/240 | 4/8/228 | -1.67 [-4.58, 1.25] | 0.387695 | 3.88% | 15.83% |
| EnvTuning-UniformKL | live_irrelevance | 731/884 | 21/30/833 | -1.02 [-2.60, 0.57] | 0.262438 | 4.05% | 17.65% |
| EnvTuning-UniformKL | live_simple | 206/258 | 6/8/244 | -0.78 [-3.49, 1.94] | 0.790527 | 3.85% | — |
| EnvTuning-UniformKL | ifeval | 444/541 | 31/30/480 | +0.18 [-2.59, 2.96] | 1 | 6.77% | — |

| 方法 | Main-4 子类 | 成功/题数 |
|---|---|---:|
| Bare | Base | 8/30 |
| Bare | Long-Context | 5/30 |
| Bare | Missing Functions | 5/30 |
| Bare | Missing Parameters | 4/30 |
| GRPO-DAPO | Base | 8/30 |
| GRPO-DAPO | Long-Context | 7/30 |
| GRPO-DAPO | Missing Functions | 4/30 |
| GRPO-DAPO | Missing Parameters | 5/30 |
| EnvTuning-UniformKL | Base | 10/30 |
| EnvTuning-UniformKL | Long-Context | 5/30 |
| EnvTuning-UniformKL | Missing Functions | 6/30 |
| EnvTuning-UniformKL | Missing Parameters | 4/30 |

表中胜负相对 Bare。胜/负/平中的第二个数字为回归题数，遗忘率为回归题数除以 Bare 通过题数。题级配对 Bootstrap 使用 20,000 次重采样和 seed 17。各项 p 值未做多重比较校正。
部分对照使用同型 H20 的不同物理卡。与 Bare 的 GPU UUID 有差异的逻辑分片为 GRPO-DAPO [6]，EnvTuning-UniformKL [6]。

| 方法 | 训练前 15 轮 All-Pass 题数 | iter 30 重测通过 | 留存率 |
|---|---:|---:|---:|
| GRPO-DAPO | 29 | 28 | 96.55% |
| EnvTuning-UniformKL | 25 | 23 | 92.00% |

**共同题补充分析**　两组在前 15 轮均有 4/4 通过记录的题目共有 20 道。GRPO-DAPO 留存 20/20，EnvTuning-UniformKL 留存 19/20。后者相对前者 0 胜、1 负、19 平，p=1.0000。各组原始集合不同。每题仅重测一次，失败可能包含采样波动，不能全部归因于遗忘。

| 方法 | IFEval strict prompt | loose prompt | strict instruction | loose instruction | 未闭合思考 | 工具标签泄漏 |
|---|---:|---:|---:|---:|---:|---:|
| Bare | 81.89% | 84.66% | 85.97% | 87.77% | 5.55% | 0.00% |
| GRPO-DAPO | 82.26% | 85.03% | 85.85% | 87.65% | 4.44% | 0.00% |
| EnvTuning-UniformKL | 82.07% | 85.03% | 86.33% | 88.25% | 4.81% | 0.00% |

## D3 固定 Bare 响应的分布漂移

| 方法 | Bare 分层 | 题数 | token 数 | 全词表逆向 KL | 固定 token k3 |
|---|---|---:|---:|---:|---:|
| GRPO-DAPO | a_dev_bare_pass | 22 | 81716 | 0.010248 | 0.013255 |
| GRPO-DAPO | b_dev_bare_fail | 98 | 240910 | 0.009094 | 0.009937 |
| GRPO-DAPO | d_ifeval_bare_pass | 443 | 361027 | 0.001488 | 0.000899 |
| GRPO-DAPO | c_bfcl_ood_bare_pass | 400 | 144743 | 0.005461 | 0.005142 |
| EnvTuning-UniformKL | a_dev_bare_pass | 22 | 81716 | 0.002757 | 0.001944 |
| EnvTuning-UniformKL | b_dev_bare_fail | 98 | 240910 | 0.002396 | 0.002254 |
| EnvTuning-UniformKL | d_ifeval_bare_pass | 443 | 361027 | 0.000583 | 0.000347 |
| EnvTuning-UniformKL | c_bfcl_ood_bare_pass | 400 | 144743 | 0.001404 | 0.000864 |

| 方法 | 跨题 Distinct-4gram | 跨题 Jaccard |
|---|---:|---:|
| Bare | 51.34% | 2.26% |
| GRPO-DAPO | 48.70% | 2.50% |
| EnvTuning-UniformKL | 50.06% | 2.45% |

## D4 纯训练 All-Pass 激活子空间碰撞

冻结 Bare 使用 107 个 All-Pass 组的 428 条训练轨迹，以 top-64 激活主子空间测量 LoRA 更新的投影平方范数占比。该比例反映参数几何关系，不能单独证明某次动作回归的原因。

| 方法 | 投影 | ρ_sub |
|---|---|---:|
| GRPO-DAPO | down_proj | 0.64% |
| GRPO-DAPO | all | 1.79% |
| GRPO-DAPO | gate_proj | 1.87% |
| GRPO-DAPO | up_proj | 1.94% |
| GRPO-DAPO | o_proj | 1.96% |
| GRPO-DAPO | k_proj | 1.86% |
| GRPO-DAPO | q_proj | 2.00% |
| GRPO-DAPO | v_proj | 2.02% |
| EnvTuning-UniformKL | down_proj | 0.58% |
| EnvTuning-UniformKL | all | 1.68% |
| EnvTuning-UniformKL | gate_proj | 1.78% |
| EnvTuning-UniformKL | up_proj | 1.81% |
| EnvTuning-UniformKL | o_proj | 1.81% |
| EnvTuning-UniformKL | k_proj | 1.84% |
| EnvTuning-UniformKL | q_proj | 1.95% |
| EnvTuning-UniformKL | v_proj | 1.87% |

训练及评测均为离线本地模型，零付费 API、零 LLM 裁判、零 Docker。独立测试集继续封存。
