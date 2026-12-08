模型 A 因 Llama-3.1-8B-Instruct 拉取不可用，按预案切换为 Qwen2.5-7B-Instruct（无 QK-Norm）；模型 B 为 Qwen3-14B（no-think）。

# ALFWorld 跨模型固定协议结果（独立模型阶段汇总）

全部新增计算使用灵境 H20-141GB、PyTorch 2.6.0+cu124、Transformers 5.2.0 与原生 CUDA SDPA。零付费 API；固定最终检查点，未使用开发或盲测分数调整训练。历史归档与 Retail 独立测试集保持封存。

本次仅汇总已完成全部六组固定矩阵的模型 A。其他模型执行状态：B=initial_collection。该阶段汇总不代表两模型目标完成；不读取未完成模型的结果，不根据本模型成绩调整另一模型的采集、训练或评测。

## 模型 A

训练集前 64 局裸通过率：6/64（9.38%）；状态：`complete`。

| 分区 | 组别 | 总成功 | Clean | Heat | Cool | PickTwo | 合法率 | go占比 | 连续go≥5 | 往返≥6 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| valid_seen | bare | 11/92 | 4/27 | 2/16 | 0/25 | 5/24 | 88.51% | 26.99% | 2 | 2 |
| valid_seen | unanchored-kv | 10/92 | 6/27 | 0/16 | 3/25 | 1/24 | 76.97% | 46.27% | 8 | 1 |
| valid_seen | m1 | 15/92 | 5/27 | 3/16 | 4/25 | 3/24 | 75.60% | 38.03% | 8 | 0 |
| valid_seen | m2 | 22/92 | 8/27 | 3/16 | 7/25 | 4/24 | 79.49% | 49.44% | 22 | 1 |
| valid_seen | unanchored-lora | 0/92 | 0/27 | 0/16 | 0/25 | 0/24 | 87.34% | 99.47% | 92 | 31 |
| valid_seen | dormant-lora | 18/92 | 5/27 | 6/16 | 6/25 | 1/24 | 81.74% | 89.16% | 69 | 36 |
| valid_unseen | bare | 14/92 | 5/31 | 2/23 | 3/21 | 4/17 | 91.84% | 25.07% | 4 | 1 |
| valid_unseen | unanchored-kv | 16/92 | 8/31 | 4/23 | 4/21 | 0/17 | 79.39% | 48.71% | 10 | 0 |
| valid_unseen | m1 | 21/92 | 9/31 | 4/23 | 8/21 | 0/17 | 83.94% | 40.29% | 7 | 0 |
| valid_unseen | m2 | 28/92 | 12/31 | 7/23 | 8/21 | 1/17 | 84.30% | 50.40% | 23 | 3 |
| valid_unseen | unanchored-lora | 0/92 | 0/31 | 0/23 | 0/21 | 0/17 | 87.38% | 99.57% | 91 | 30 |
| valid_unseen | dormant-lora | 44/92 | 16/31 | 9/23 | 15/21 | 4/17 | 79.95% | 85.30% | 56 | 14 |

| 分区 | 配对差 | 胜/负 | 成功率差 pp [95% CI] | 精确 McNemar p | Holm7 p |
|---|---|---:|---:|---:|---:|
| valid_seen | m1 − unanchored-kv | 7/2 | 5.43 [-1.09, 11.96] | 0.17969 | 0.71875 |
| valid_seen | dormant-lora − unanchored-lora | 18/0 | 19.57 [11.96, 28.26] | 7.6294e-06 | 5.3406e-05 |
| valid_seen | m1 − bare | 7/3 | 4.35 [-2.17, 10.87] | 0.34375 | 1 |
| valid_seen | m2 − bare | 13/2 | 11.96 [4.35, 19.57] | 0.0073853 | 0.044312 |
| valid_seen | m2 − m1 | 10/3 | 7.61 [0.00, 15.22] | 0.092285 | 0.46143 |
| valid_seen | m1 − dormant-lora | 8/11 | -3.26 [-13.04, 6.52] | 0.64761 | 1 |
| valid_seen | m2 − dormant-lora | 15/11 | 4.35 [-6.52, 15.22] | 0.5572 | 1 |
| valid_unseen | m1 − unanchored-kv | 11/6 | 5.43 [-3.26, 14.13] | 0.33231 | 0.43039 |
| valid_unseen | dormant-lora − unanchored-lora | 44/0 | 47.83 [38.04, 57.61] | 1.1369e-13 | 7.9581e-13 |
| valid_unseen | m1 − bare | 14/7 | 7.61 [-2.17, 17.39] | 0.18925 | 0.43039 |
| valid_unseen | m2 − bare | 22/8 | 15.22 [4.35, 26.09] | 0.016125 | 0.064499 |
| valid_unseen | m2 − m1 | 12/5 | 7.61 [-1.09, 16.30] | 0.14346 | 0.43039 |
| valid_unseen | m1 − dormant-lora | 1/24 | -25.00 [-34.78, -16.30] | 1.5497e-06 | 9.2983e-06 |
| valid_unseen | m2 − dormant-lora | 6/22 | -17.39 [-28.26, -6.52] | 0.0037192 | 0.018596 |

固定配对结果的解释：

- valid_seen：LoRA休眠锚定差+19.57pp（Holm7 p=5.3406e-05）；KV首轮锚定差+5.43pp（p=0.71875）。
- valid_seen：M²相对Bare差+11.96pp（Holm7 p=0.044312，配对退化2局）；相对M¹差+7.61pp（p=0.46143）；相对Dormant LoRA差+4.35pp（p=1）。
- valid_unseen：LoRA休眠锚定差+47.83pp（Holm7 p=7.9581e-13）；KV首轮锚定差+5.43pp（p=0.43039）。
- valid_unseen：M²相对Bare差+15.22pp（Holm7 p=0.064499，配对退化8局）；相对M¹差+7.61pp（p=0.43039）；相对Dormant LoRA差-17.39pp（p=0.018596）。

按预设总体Holm7校正p<0.05判定显著性，不能只据点估计或未校正p值宣称成立。这里为单模型、单训练种子的固定结果；逐比特可逆性是独立工程验证，不能替代性能配对证据。

| 分区 | 组别 | go | take | put | clean | cool | heat | open |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| valid_seen | bare | 479 | 210 | 180 | 5 | 14 | 8 | 128 |
| valid_seen | unanchored-kv | 434 | 54 | 46 | 6 | 7 | 4 | 82 |
| valid_seen | m1 | 650 | 177 | 109 | 7 | 21 | 6 | 137 |
| valid_seen | m2 | 1109 | 207 | 140 | 14 | 27 | 4 | 174 |
| valid_seen | unanchored-lora | 4133 | 10 | 0 | 0 | 0 | 0 | 0 |
| valid_seen | dormant-lora | 3414 | 80 | 59 | 22 | 19 | 10 | 111 |
| valid_unseen | bare | 550 | 285 | 266 | 23 | 17 | 8 | 128 |
| valid_unseen | unanchored-kv | 527 | 75 | 66 | 14 | 17 | 5 | 67 |
| valid_unseen | m1 | 828 | 143 | 167 | 29 | 26 | 7 | 138 |
| valid_unseen | m2 | 1207 | 197 | 179 | 18 | 42 | 12 | 144 |
| valid_unseen | unanchored-lora | 4212 | 8 | 0 | 0 | 0 | 0 | 0 |
| valid_unseen | dormant-lora | 2536 | 89 | 78 | 32 | 41 | 15 | 90 |

训练数据与实际预算：

| 轮次 | 完整采集游戏 | 去重翻盘状态 | 冻结wake / dorm |
|---|---:|---:|---:|
| r1 | 1778 | 160 | 160 / 160 |
| r2 | 588 | 60 | 60 / 60 |

R1四组均为固定40步，实际匹配wake行号/顺序/种子/提示。M²固定40步，保持2 wake_r2 +2 R1回放 +2 dorm_r1 +2 dorm_r2；wake_r2实际曝光80次（1.3333epoch，采用40步下限时不声称恰好1.1epoch）。逐比特回滚异常元素：`{"keys": 0, "values": 0}`。完整训练与独立回滚证据见相应训练进度JSON。

逐任务配对 Bootstrap：20,000 次，seed=17；每个模型、每个分区的七项总体 McNemar 检验独立进行 Holm 校正。四族分层检验为描述性结果。动作计数、训练配置、回滚和归档回读证据见 `evidence/alfworld/cross_model/`。

执行与授权边界：A原R1最大512局不足160条后，经用户授权扩采，且预留原R2的256个身份；后续又明确授权将未执行的421个R1候选移交R2，新角色允许集合严格零交集。两次修订先冻结并OSS回读，原协议不改写。B沿用其原协议。具体角色SHA见`A-r1-expansion-protocol.json`、`A-r2-expansion-protocol.json`。
