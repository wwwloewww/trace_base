# ALFWorld Stage 3-d-4 LoRA 锚定消融与阶段封口

**冻结裸教师、匹配暴露量的无锚点 LoRA 在 valid_seen 和 valid_unseen 分别成功 0/92、0/92。** 对应锚定组为 41/92、50/92。固定教师后的配对消融支持休眠锚定的独立贡献。

本轮固定冻结裸教师、LoRA r=16 / alpha=32、seed 17，184 次触发及生成种子与 Stage 3-b LoRA 的 wake 流逐条一致。关闭休眠锚定流，四卡每步对四条触发样本梯度求均值，学习率 1e-4，46 步，4 步 warmup，余弦尾比例 0.1，梯度裁剪 1。Step 46 为预设唯一评测检查点。

训练合法动作 159/184（86.41%），末四步 Forward KL 0.13115，裁剪前梯度峰值 8.08627，空生成 0。冻结教师路径不挂 EMA 模块，教师更新回调为空。

Step 23 SHA-256 `30395b3ac7a3f2717dd3aa98f8a6500738bdb8bc867c51f72d0673e944a94dd1`。Step 46 SHA-256 `bf2063ace6a50de53c34c93b439fe4aa0e053a766c0310e618e9d2b380d0c840`。

## 载体 × 锚定总表

| 数据集 | 载体 | 无锚点冻结裸教师 | 有休眠锚点冻结裸教师 |
| --- | --- | ---: | ---: |
| valid_seen | kv | 15/92 | 40/92 |
| valid_seen | lora | 0/92 | 41/92 |
| valid_unseen | kv | 14/92 | 35/92 |
| valid_unseen | lora | 0/92 | 50/92 |

## 总体及分族

| 数据集 | 组别 | 总体 | Clean | Heat | Cool | PickTwo |
| --- | --- | --- | --- | --- | --- | --- |
| valid_seen | unanchored | 0/92（0.00%） | 0/27（0.00%） | 0/16（0.00%） | 0/25（0.00%） | 0/24（0.00%） |
| valid_seen | dormant | 41/92（44.57%） | 15/27（55.56%） | 10/16（62.50%） | 6/25（24.00%） | 10/24（41.67%） |
| valid_seen | bare | 13/92（14.13%） | 6/27（22.22%） | 1/16（6.25%） | 3/25（12.00%） | 3/24（12.50%） |
| valid_seen | ema | 0/92（0.00%） | 0/27（0.00%） | 0/16（0.00%） | 0/25（0.00%） | 0/24（0.00%） |
| valid_unseen | unanchored | 0/92（0.00%） | 0/31（0.00%） | 0/23（0.00%） | 0/21（0.00%） | 0/17（0.00%） |
| valid_unseen | dormant | 50/92（54.35%） | 16/31（51.61%） | 13/23（56.52%） | 14/21（66.67%） | 7/17（41.18%） |
| valid_unseen | bare | 15/92（16.30%） | 5/31（16.13%） | 2/23（8.70%） | 4/21（19.05%） | 4/17（23.53%） |

## 预设配对统计

逐任务初始环境一致。MI308X，seed 101，无思考贪婪解码，96 token 上限、50 步、环境反馈。任务级配对 Bootstrap 20,000 次，seed 17。精确 McNemar 为双侧，表中 p 值未作多重比较校正。

| 数据集 | 比较 | 任务组 | 胜/负/平 | 差值 pp | 95% CI pp | McNemar p |
| --- | --- | --- | --- | ---: | --- | ---: |
| valid_seen | dormant_vs_unanchored | overall | 41/0/51 | +44.57 | [+34.78, +54.35] | 9.09495e-13 |
| valid_seen | dormant_vs_unanchored | Clean | 15/0/12 | +55.56 | [+37.04, +74.07] | 6.10352e-05 |
| valid_seen | dormant_vs_unanchored | Heat | 10/0/6 | +62.50 | [+37.50, +87.50] | 0.00195312 |
| valid_seen | dormant_vs_unanchored | Cool | 6/0/19 | +24.00 | [+8.00, +40.00] | 0.03125 |
| valid_seen | dormant_vs_unanchored | PickTwo | 10/0/14 | +41.67 | [+20.83, +62.50] | 0.00195312 |
| valid_seen | unanchored_vs_bare | overall | 0/13/79 | -14.13 | [-21.74, -7.61] | 0.000244141 |
| valid_seen | unanchored_vs_bare | Clean | 0/6/21 | -22.22 | [-37.04, -7.41] | 0.03125 |
| valid_seen | unanchored_vs_bare | Heat | 0/1/15 | -6.25 | [-18.75, +0.00] | 1 |
| valid_seen | unanchored_vs_bare | Cool | 0/3/22 | -12.00 | [-24.00, +0.00] | 0.25 |
| valid_seen | unanchored_vs_bare | PickTwo | 0/3/21 | -12.50 | [-25.00, +0.00] | 0.25 |
| valid_seen | unanchored_vs_ema | overall | 0/0/92 | +0.00 | [+0.00, +0.00] | 1 |
| valid_seen | unanchored_vs_ema | Clean | 0/0/27 | +0.00 | [+0.00, +0.00] | 1 |
| valid_seen | unanchored_vs_ema | Heat | 0/0/16 | +0.00 | [+0.00, +0.00] | 1 |
| valid_seen | unanchored_vs_ema | Cool | 0/0/25 | +0.00 | [+0.00, +0.00] | 1 |
| valid_seen | unanchored_vs_ema | PickTwo | 0/0/24 | +0.00 | [+0.00, +0.00] | 1 |
| valid_unseen | dormant_vs_unanchored | overall | 50/0/42 | +54.35 | [+44.57, +64.13] | 1.77636e-15 |
| valid_unseen | dormant_vs_unanchored | Clean | 16/0/15 | +51.61 | [+35.48, +67.74] | 3.05176e-05 |
| valid_unseen | dormant_vs_unanchored | Heat | 13/0/10 | +56.52 | [+34.78, +78.26] | 0.000244141 |
| valid_unseen | dormant_vs_unanchored | Cool | 14/0/7 | +66.67 | [+47.62, +85.71] | 0.00012207 |
| valid_unseen | dormant_vs_unanchored | PickTwo | 7/0/10 | +41.18 | [+17.65, +64.71] | 0.015625 |
| valid_unseen | unanchored_vs_bare | overall | 0/15/77 | -16.30 | [-23.91, -8.70] | 6.10352e-05 |
| valid_unseen | unanchored_vs_bare | Clean | 0/5/26 | -16.13 | [-29.03, -3.23] | 0.0625 |
| valid_unseen | unanchored_vs_bare | Heat | 0/2/21 | -8.70 | [-21.74, +0.00] | 0.5 |
| valid_unseen | unanchored_vs_bare | Cool | 0/4/17 | -19.05 | [-38.10, -4.76] | 0.125 |
| valid_unseen | unanchored_vs_bare | PickTwo | 0/4/13 | -23.53 | [-47.06, -5.88] | 0.125 |

## 行为指标

| 数据集 | 组别 | 合法率 | go 占比 | take/put/clean/cool/heat/open | 连续 go ≥5 | 同 go ≥3 | 往返 ≥6 |
| --- | --- | --- | --- | --- | ---: | ---: | ---: |
| valid_seen | unanchored | 51.48% | 99.85% | 0/0/0/0/0/7 | 92 | 63 | 30 |
| valid_seen | dormant | 97.42% | 85.54% | 89/88/22/12/15/157 | 55 | 4 | 27 |
| valid_seen | bare | 92.88% | 41.55% | 409/477/32/62/11/197 | 28 | 4 | 14 |
| valid_seen | ema | 74.33% | 99.78% | 0/0/0/0/0/10 | 92 | 45 | 42 |
| valid_unseen | unanchored | 51.35% | 99.98% | 0/0/0/0/0/1 | 92 | 64 | 36 |
| valid_unseen | dormant | 98.74% | 79.34% | 105/97/18/15/31/118 | 53 | 4 | 24 |
| valid_unseen | bare | 94.45% | 36.87% | 425/499/28/19/11/177 | 20 | 1 | 6 |

## 结论与边界

- valid_seen 上，支持锚定提高成功率，差值 +44.57 pp，p=9.09495e-13。
- valid_unseen 上，支持锚定提高成功率，差值 +54.35 pp，p=1.77636e-15。

本轮冻结裸教师的无锚点组与 Stage 3-b 的锚定组匹配触发暴露和调度，直接检验锚定效应。历史 Stage 3-a EMA 组仍有触发暴露量与调度差异，历史 EMA 与本轮冻结教师的差值不能全部归因于教师切换。同样，单个训练种子的结果不覆盖跨种子波动。

ALFWorld 实验阶段正式封口。本轮无超参调优或检查点选型，Retail 独立测试继续封存，Stage 4 尚未启动。

[训练汇总](../evidence/alfworld/stage3d4_lora_anchor_ablation/training-summary.json) · [配对汇总](../evidence/alfworld/stage3d4_lora_anchor_ablation/paired-summary.json)
