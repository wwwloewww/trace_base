# ALFWorld 收口：多种子、Playbook、训练支集与部署开销

所有固定配方评测完成。本轮零新增超参搜索、零按开发集选点、零付费模型 API。已完成的训练全部复用；迁移后仅补齐 Generic LoRA。WebShop test-500 与 18 配置部署压测直接复用已封存结果，未重跑。

## 主要结果

三种子汇总中，M²的成功率点估计最高：seen为45.29% ± 7.63%，unseen为50.00% ± 5.43%；Dormant LoRA分别为34.78% ± 8.63%、44.57% ± 8.63%。这些为3个固定最终检查点的均值与样本标准差，含下述分硬件复用边界，不能把单一seed17的结果当作跨种子稳定上限。
H20同卡对照中，Same-State KV/LoRA为27/92、33/92，Generic KV/LoRA为18/92、0/92，对应Dormant参照为39/92、41/92。仅用同一触发状态或通用提示替代成功延续支集，未恢复到本轮Dormant参照的点估计水平；Generic LoRA的训练平台差异另见下文。低训练KL也未保证完整交互成功。
Offline SFT KV的seen/unseen为31/92、36/92，LoRA为33/92、41/92。Playbook-Compact为30/92（MI308X seen）与31/92（H20 unseen），Family为26/92与26/92。完整同硬件配对胜负、CI与p值见后表；不据此追加调参或选点。

## CUDA 迁移与统计边界

新作业在灵境 H20-141GB（实际设备 NVIDIA H20-3e）执行，PyTorch 2.6.0+cu124、Transformers 5.2.0、原生 CUDA SDPA。固定底座 revision `b968826d9c46dd6066d109eabc6255188de91218`；评测 seed 101、no-think 贪婪、96 tokens、50 步。seen/unseen 各 92 局。
9 个已在 MI308X 完整回收的 92 局队列直接复用；27 个队列在 H20 整组执行（2,484 局）。旧 MI308X 未完成队列的 180 局只保留归档，不混入替代队列。1D/1E 与同型 H20 上重跑的 Bare、M¹、M²-54、Dormant LoRA 配对。
跨硬件数值漂移单独描述，不作为方法收益。三种子统计按固定检查点汇总，逐项标注硬件；若硬件与种子相关，不能将其差异全部归因于训练随机性。MI308X 未锚定对照只作历史描述，不与 H20 新对照作配对显著性检验。
Generic LoRA 固定 46 步、r=16、alpha=32、lr=1e-4、seed 17；单张 H20 顺序累积 8 个逻辑 rank（4 wake + 4 generic），按原 rank 种子独立采样，梯度总和除以 8 后统一裁剪、更新；未改变全局 batch 或样本暴露量。
训练平台也须区分：仅原先未完成的 Generic LoRA 在 CUDA 补训，其余检查点复用 MI308X 训练产物。因此所有新对照的推理硬件已匹配，但 Generic LoRA 的训练运行栈未与其余组统一；其差异不能全部归因于支集类型。跨平台推理核对同时包含硬件及 PyTorch/ROCm/CUDA 运行栈变化。
Retail 独立测试保持封存。unseen 是用户预先授权的固定配方复测，未用于调参。

## 1B 三种子稳定性

固定最终 Step 46 / 54；以下均为百分点的均值 ± 样本标准差（ddof=1）。

| 分区 | 方法 | seed17/18/19 成功局数 | 硬件17/18/19 | 总体 | Clean | Heat | Cool | PickTwo |
|---|---|---|---|---:|---:|---:|---:|---:|
| valid_seen | unanchored | 15/7/21 | MI308X/MI308X/MI308X | 15.58 ± 7.63 | 34.57 ± 17.11 | 14.58 ± 3.61 | 6.67 ± 8.33 | 4.17 ± 7.22 |
| valid_seen | m1 | 40/29/29 | MI308X/MI308X/MI308X | 35.51 ± 6.90 | 56.79 ± 9.32 | 20.83 ± 7.22 | 21.33 ± 8.33 | 36.11 ± 14.63 |
| valid_seen | m2 | 49/41/35 | MI308X/H20-141GB/H20-141GB | 45.29 ± 7.63 | 69.14 ± 11.91 | 31.25 ± 16.54 | 26.67 ± 4.62 | 47.22 ± 4.81 |
| valid_seen | lora | 41/26/29 | MI308X/MI308X/H20-141GB | 34.78 ± 8.63 | 43.21 ± 11.32 | 43.75 ± 16.54 | 16.00 ± 6.93 | 38.89 ± 8.67 |
| valid_unseen | unanchored | 14/14/33 | MI308X/MI308X/H20-141GB | 22.10 ± 11.92 | 27.96 ± 9.31 | 27.54 ± 18.10 | 22.22 ± 18.03 | 3.92 ± 3.40 |
| valid_unseen | m1 | 35/40/34 | MI308X/MI308X/H20-141GB | 39.49 ± 3.49 | 53.76 ± 12.21 | 40.58 ± 6.64 | 25.40 ± 2.75 | 29.41 ± 5.88 |
| valid_unseen | m2 | 46/51/41 | MI308X/H20-141GB/H20-141GB | 50.00 ± 5.43 | 65.59 ± 11.33 | 52.17 ± 8.70 | 44.44 ± 7.27 | 25.49 ± 8.99 |
| valid_unseen | lora | 50/38/35 | MI308X/MI308X/H20-141GB | 44.57 ± 8.63 | 49.46 ± 6.72 | 47.83 ± 7.53 | 44.44 ± 19.25 | 31.37 ± 8.99 |

### 行为稳定性

| 分区 | 方法 | 任务族 | 合法率 mean ± std (%) | go 占比 mean ± std (%) | 往返局数 mean ± std |
|---|---|---|---:|---:|---:|
| valid_seen | unanchored | overall | 93.04 ± 4.91 | 94.26 ± 1.43 | 49.33 ± 9.02 |
| valid_seen | unanchored | Clean | 94.49 ± 3.71 | 93.21 ± 3.28 | 11.67 ± 4.62 |
| valid_seen | unanchored | Heat | 93.18 ± 5.81 | 93.35 ± 0.96 | 7.67 ± 2.08 |
| valid_seen | unanchored | Cool | 88.19 ± 10.01 | 95.74 ± 0.74 | 15.67 ± 1.53 |
| valid_seen | unanchored | PickTwo | 96.62 ± 2.50 | 93.94 ± 1.93 | 14.33 ± 3.06 |
| valid_seen | m1 | overall | 88.93 ± 4.29 | 83.45 ± 1.78 | 31.33 ± 4.04 |
| valid_seen | m1 | Clean | 93.68 ± 4.78 | 83.56 ± 4.82 | 6.33 ± 2.08 |
| valid_seen | m1 | Heat | 97.25 ± 0.49 | 76.03 ± 3.05 | 6.33 ± 0.58 |
| valid_seen | m1 | Cool | 74.81 ± 14.00 | 89.01 ± 3.36 | 11.67 ± 3.51 |
| valid_seen | m1 | PickTwo | 94.77 ± 4.40 | 82.21 ± 3.66 | 7.00 ± 0.00 |
| valid_seen | m2 | overall | 97.68 ± 0.92 | 81.16 ± 1.74 | 26.33 ± 7.57 |
| valid_seen | m2 | Clean | 98.59 ± 0.59 | 80.67 ± 3.16 | 5.00 ± 4.36 |
| valid_seen | m2 | Heat | 98.00 ± 1.60 | 78.00 ± 6.61 | 3.67 ± 1.53 |
| valid_seen | m2 | Cool | 97.63 ± 0.65 | 82.97 ± 3.58 | 11.67 ± 0.58 |
| valid_seen | m2 | PickTwo | 96.71 ± 2.59 | 81.25 ± 0.77 | 6.00 ± 2.65 |
| valid_seen | lora | overall | 94.15 ± 4.77 | 87.13 ± 2.15 | 36.00 ± 7.94 |
| valid_seen | lora | Clean | 95.13 ± 7.09 | 88.15 ± 4.61 | 11.33 ± 4.04 |
| valid_seen | lora | Heat | 91.34 ± 5.89 | 83.89 ± 5.89 | 4.33 ± 2.08 |
| valid_seen | lora | Cool | 93.06 ± 5.49 | 91.08 ± 2.36 | 12.67 ± 2.31 |
| valid_seen | lora | PickTwo | 96.75 ± 2.29 | 82.41 ± 2.33 | 7.67 ± 0.58 |
| valid_unseen | unanchored | overall | 92.09 ± 4.85 | 94.10 ± 2.08 | 38.00 ± 1.73 |
| valid_unseen | unanchored | Clean | 95.96 ± 3.13 | 95.56 ± 2.20 | 12.00 ± 2.65 |
| valid_unseen | unanchored | Heat | 90.51 ± 2.60 | 93.44 ± 2.56 | 9.67 ± 2.08 |
| valid_unseen | unanchored | Cool | 87.07 ± 14.44 | 94.30 ± 2.02 | 9.67 ± 3.06 |
| valid_unseen | unanchored | PickTwo | 93.68 ± 0.93 | 92.38 ± 1.53 | 6.67 ± 1.53 |
| valid_unseen | m1 | overall | 93.87 ± 2.83 | 82.93 ± 3.60 | 35.67 ± 1.53 |
| valid_unseen | m1 | Clean | 95.97 ± 4.16 | 82.65 ± 4.27 | 9.33 ± 2.52 |
| valid_unseen | m1 | Heat | 97.93 ± 0.88 | 80.57 ± 4.19 | 12.33 ± 3.06 |
| valid_unseen | m1 | Cool | 89.25 ± 9.63 | 87.77 ± 6.11 | 9.67 ± 1.53 |
| valid_unseen | m1 | PickTwo | 93.11 ± 3.19 | 79.95 ± 1.76 | 4.33 ± 0.58 |
| valid_unseen | m2 | overall | 97.16 ± 0.78 | 80.64 ± 1.73 | 28.33 ± 5.51 |
| valid_unseen | m2 | Clean | 98.45 ± 1.02 | 84.78 ± 4.07 | 6.67 ± 3.21 |
| valid_unseen | m2 | Heat | 99.01 ± 0.52 | 79.73 ± 3.03 | 7.67 ± 1.53 |
| valid_unseen | m2 | Cool | 98.96 ± 0.55 | 77.18 ± 5.84 | 8.67 ± 1.53 |
| valid_unseen | m2 | PickTwo | 92.07 ± 1.05 | 79.89 ± 6.46 | 5.33 ± 1.53 |
| valid_unseen | lora | overall | 96.85 ± 2.58 | 83.20 ± 3.38 | 28.33 ± 4.51 |
| valid_unseen | lora | Clean | 95.36 ± 4.62 | 86.74 ± 7.21 | 8.67 ± 3.06 |
| valid_unseen | lora | Heat | 98.01 ± 0.99 | 77.90 ± 2.47 | 6.67 ± 2.08 |
| valid_unseen | lora | Cool | 99.18 ± 0.73 | 83.91 ± 2.85 | 7.33 ± 1.53 |
| valid_unseen | lora | PickTwo | 95.25 ± 4.02 | 83.57 ± 2.01 | 5.67 ± 0.58 |

## 1C/1D/1E 固定对照

Playbook 由 182 条 train 翻盘经验一次离线生成。Compact 12 条、405 tokens；Family 四族 28 条加同批通用检查、1,213 tokens，补长仅复用同次生成内容。无二次生成或评测反馈。
Offline SFT 在相同 wake/dorm 池上对动作及 EOS 做 CE。Same-State 将裸教师锚点移到同一触发状态；Generic 用 182 条固定非 ALFWorld 指令替代成功延续锚点。固定 46 步、4+4、seed17。输入增量在各方法实际经过的相同状态逐步与裸提示对照计数。
轨迹延迟为实际单步生成中位数；部分队列单卡1个模型进程、后续队列单卡2个独立进程并行，且实际状态长度不同，因此这些秒数只描述运行成本，不作为提示开销的因果比较。Playbook 的受控延迟/显存开销采用1F已归档的同MI308X、同K、固定输入/输出长度微基准。

| 分区 | 方法 | GPU | 每卡进程 | 成功/92 | 合法率 | go 占比 | 往返局数 | 输入增量 tok/步 | 生成秒/步 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| valid_seen | bare | MI308X | 1 | 13 | 92.88% | 41.55% | 14 | 0.0 | 0.3644 |
| valid_seen | unanchored-s17 | MI308X | 1 | 15 | 95.02% | 94.74% | 50 | 0.0 | 0.3550 |
| valid_seen | unanchored-lora-s17 | MI308X | 1 | 0 | 51.48% | 99.85% | 30 | 0.0 | 0.5881 |
| valid_seen | m1-s17 | MI308X | 1 | 40 | 88.50% | 84.15% | 29 | 0.0 | 0.3587 |
| valid_seen | m2-s17 | MI308X | 1 | 49 | 98.42% | 82.06% | 23 | 0.0 | 0.3674 |
| valid_seen | lora-s17 | MI308X | 1 | 41 | 97.42% | 85.54% | 27 | 0.0 | 0.6128 |
| valid_seen | reference-bare | H20-141GB | 1 | 12 | 94.20% | 43.10% | 11 | 0.0 | 0.2994 |
| valid_seen | reference-m1 | H20-141GB | 2 | 39 | 91.60% | 83.59% | 33 | 0.0 | 0.5289 |
| valid_seen | reference-m2 | H20-141GB | 2 | 50 | 98.62% | 80.89% | 21 | 0.0 | 0.5325 |
| valid_seen | reference-lora | H20-141GB | 1 | 41 | 97.14% | 84.74% | 31 | 0.0 | 0.4405 |
| valid_seen | playbook-compact | MI308X | 1 | 30 | 96.15% | 63.74% | 25 | 410.0 | 0.4271 |
| valid_seen | playbook-family | H20-141GB | 2 | 26 | 90.43% | 58.65% | 19 | 1218.0 | 0.8844 |
| valid_seen | offline-sft-kv | H20-141GB | 2 | 31 | 95.29% | 79.22% | 29 | 0.0 | 0.5238 |
| valid_seen | offline-sft-lora | H20-141GB | 2 | 33 | 93.32% | 76.02% | 37 | 0.0 | 0.6440 |
| valid_seen | same-state-kv | H20-141GB | 2 | 27 | 90.21% | 83.56% | 30 | 0.0 | 0.5348 |
| valid_seen | same-state-lora | H20-141GB | 2 | 33 | 95.30% | 86.91% | 44 | 0.0 | 0.6876 |
| valid_seen | generic-kv | H20-141GB | 2 | 18 | 93.37% | 92.48% | 38 | 0.0 | 0.5382 |
| valid_seen | generic-lora | H20-141GB | 2 | 0 | 51.09% | 99.98% | 22 | 0.0 | 0.6513 |
| valid_unseen | bare | MI308X | 1 | 15 | 94.45% | 36.87% | 6 | 0.0 | 0.3600 |
| valid_unseen | unanchored-s17 | MI308X | 1 | 14 | 93.72% | 94.85% | 40 | 0.0 | 0.3607 |
| valid_unseen | unanchored-lora-s17 | MI308X | 1 | 0 | 51.35% | 99.98% | 36 | 0.0 | 0.5911 |
| valid_unseen | m1-s17 | MI308X | 1 | 35 | 92.05% | 82.39% | 36 | 0.0 | 0.3602 |
| valid_unseen | m2-s17 | MI308X | 1 | 46 | 96.26% | 82.63% | 34 | 0.0 | 0.3641 |
| valid_unseen | lora-s17 | MI308X | 1 | 50 | 98.74% | 79.34% | 24 | 0.0 | 0.6142 |
| valid_unseen | reference-bare | H20-141GB | 1 | 14 | 94.89% | 39.09% | 8 | 0.0 | 0.2910 |
| valid_unseen | reference-m1 | H20-141GB | 2 | 37 | 93.32% | 80.72% | 34 | 0.0 | 0.5389 |
| valid_unseen | reference-m2 | H20-141GB | 2 | 46 | 97.22% | 80.14% | 31 | 0.0 | 0.5477 |
| valid_unseen | reference-lora | H20-141GB | 2 | 49 | 99.12% | 80.81% | 31 | 0.0 | 0.6848 |
| valid_unseen | playbook-compact | H20-141GB | 2 | 31 | 98.04% | 60.39% | 25 | 410.0 | 0.6439 |
| valid_unseen | playbook-family | H20-141GB | 2 | 26 | 95.58% | 60.12% | 20 | 1218.0 | 0.8700 |
| valid_unseen | offline-sft-kv | H20-141GB | 2 | 36 | 95.33% | 83.90% | 26 | 0.0 | 0.5403 |
| valid_unseen | offline-sft-lora | H20-141GB | 2 | 41 | 94.88% | 74.14% | 25 | 0.0 | 0.6544 |

### 同硬件配对统计

精确双侧 McNemar；任务级配对 Bootstrap 20,000 次、seed17。p 值未经多重比较校正，作为预设收口对照报告，不根据结果追加搜索。

| 分区 | 候选 − 参照 | GPU | 胜/负 | 差 pp [95% CI] | p |
|---|---|---|---:|---:|---:|
| valid_seen | playbook-compact − bare | MI308X | 18/1 | 18.48 [9.78, 27.17] | 7.6294e-05 |
| valid_seen | playbook-compact − m1-s17 | MI308X | 4/14 | -10.87 [-19.57, -2.17] | 0.030884 |
| valid_seen | playbook-compact − m2-s17 | MI308X | 2/21 | -20.65 [-30.43, -11.96] | 6.6042e-05 |
| valid_seen | playbook-compact − lora-s17 | MI308X | 6/17 | -11.96 [-21.74, -2.17] | 0.03469 |
| valid_seen | playbook-family − reference-bare | H20-141GB | 16/2 | 15.22 [6.52, 23.91] | 0.0013123 |
| valid_seen | playbook-family − reference-m1 | H20-141GB | 3/16 | -14.13 [-22.83, -5.43] | 0.004425 |
| valid_seen | playbook-family − reference-m2 | H20-141GB | 1/25 | -26.09 [-35.87, -17.39] | 8.0466e-07 |
| valid_seen | playbook-family − reference-lora | H20-141GB | 4/19 | -16.30 [-26.09, -6.52] | 0.0025995 |
| valid_seen | offline-sft-kv − reference-bare | H20-141GB | 22/3 | 20.65 [10.87, 30.43] | 0.00015652 |
| valid_seen | offline-sft-kv − reference-m1 | H20-141GB | 5/13 | -8.70 [-17.39, 0.00] | 0.096252 |
| valid_seen | offline-sft-kv − reference-m2 | H20-141GB | 2/21 | -20.65 [-30.43, -11.96] | 6.6042e-05 |
| valid_seen | offline-sft-kv − reference-lora | H20-141GB | 6/16 | -10.87 [-20.65, -1.09] | 0.052479 |
| valid_seen | offline-sft-lora − reference-bare | H20-141GB | 25/4 | 22.83 [13.04, 33.70] | 0.00010372 |
| valid_seen | offline-sft-lora − reference-m1 | H20-141GB | 7/13 | -6.52 [-16.30, 3.26] | 0.26318 |
| valid_seen | offline-sft-lora − reference-m2 | H20-141GB | 2/19 | -18.48 [-27.17, -9.78] | 0.00022125 |
| valid_seen | offline-sft-lora − reference-lora | H20-141GB | 6/14 | -8.70 [-18.48, 0.00] | 0.11532 |
| valid_seen | same-state-kv − reference-bare | H20-141GB | 19/4 | 16.30 [6.52, 26.09] | 0.0025995 |
| valid_seen | same-state-kv − reference-m1 | H20-141GB | 1/13 | -13.04 [-20.65, -5.43] | 0.0018311 |
| valid_seen | same-state-kv − reference-m2 | H20-141GB | 1/24 | -25.00 [-34.78, -16.30] | 1.5497e-06 |
| valid_seen | same-state-kv − reference-lora | H20-141GB | 8/22 | -15.22 [-26.09, -4.35] | 0.016125 |
| valid_seen | same-state-lora − reference-bare | H20-141GB | 22/1 | 22.83 [14.13, 31.52] | 5.722e-06 |
| valid_seen | same-state-lora − reference-m1 | H20-141GB | 5/11 | -6.52 [-15.22, 2.17] | 0.21011 |
| valid_seen | same-state-lora − reference-m2 | H20-141GB | 2/19 | -18.48 [-28.26, -9.78] | 0.00022125 |
| valid_seen | same-state-lora − reference-lora | H20-141GB | 8/16 | -8.70 [-19.57, 1.09] | 0.15159 |
| valid_seen | generic-kv − reference-bare | H20-141GB | 11/5 | 6.52 [-2.17, 15.22] | 0.21011 |
| valid_seen | generic-kv − reference-m1 | H20-141GB | 2/23 | -22.83 [-32.61, -13.04] | 1.9431e-05 |
| valid_seen | generic-kv − reference-m2 | H20-141GB | 1/33 | -34.78 [-44.57, -25.00] | 4.0745e-09 |
| valid_seen | generic-kv − reference-lora | H20-141GB | 2/25 | -25.00 [-34.78, -15.22] | 5.6475e-06 |
| valid_seen | generic-lora − reference-bare | H20-141GB | 0/12 | -13.04 [-20.65, -6.52] | 0.00048828 |
| valid_seen | generic-lora − reference-m1 | H20-141GB | 0/39 | -42.39 [-52.17, -32.61] | 3.638e-12 |
| valid_seen | generic-lora − reference-m2 | H20-141GB | 0/50 | -54.35 [-64.13, -44.57] | 1.7764e-15 |
| valid_seen | generic-lora − reference-lora | H20-141GB | 0/41 | -44.57 [-54.35, -34.78] | 9.0949e-13 |
| valid_unseen | playbook-compact − reference-bare | H20-141GB | 19/2 | 18.48 [9.78, 27.17] | 0.00022125 |
| valid_unseen | playbook-compact − reference-m1 | H20-141GB | 12/18 | -6.52 [-18.48, 5.43] | 0.36159 |
| valid_unseen | playbook-compact − reference-m2 | H20-141GB | 10/25 | -16.30 [-28.26, -4.35] | 0.016674 |
| valid_unseen | playbook-compact − reference-lora | H20-141GB | 5/23 | -19.57 [-30.43, -8.70] | 0.00091223 |
| valid_unseen | playbook-family − reference-bare | H20-141GB | 16/4 | 13.04 [4.35, 21.74] | 0.011818 |
| valid_unseen | playbook-family − reference-m1 | H20-141GB | 10/21 | -11.96 [-23.91, 0.00] | 0.070756 |
| valid_unseen | playbook-family − reference-m2 | H20-141GB | 6/26 | -21.74 [-32.61, -10.87] | 0.00053505 |
| valid_unseen | playbook-family − reference-lora | H20-141GB | 3/26 | -25.00 [-34.78, -15.22] | 1.5236e-05 |
| valid_unseen | offline-sft-kv − reference-bare | H20-141GB | 28/6 | 23.91 [11.96, 34.78] | 0.00019513 |
| valid_unseen | offline-sft-kv − reference-m1 | H20-141GB | 8/9 | -1.09 [-9.78, 7.61] | 1 |
| valid_unseen | offline-sft-kv − reference-m2 | H20-141GB | 8/18 | -10.87 [-21.74, 0.00] | 0.075519 |
| valid_unseen | offline-sft-kv − reference-lora | H20-141GB | 3/16 | -14.13 [-22.83, -5.43] | 0.004425 |
| valid_unseen | offline-sft-lora − reference-bare | H20-141GB | 31/4 | 29.35 [18.48, 40.22] | 3.4655e-06 |
| valid_unseen | offline-sft-lora − reference-m1 | H20-141GB | 15/11 | 4.35 [-6.52, 15.22] | 0.5572 |
| valid_unseen | offline-sft-lora − reference-m2 | H20-141GB | 11/16 | -5.43 [-16.30, 5.43] | 0.44207 |
| valid_unseen | offline-sft-lora − reference-lora | H20-141GB | 5/13 | -8.70 [-17.39, 0.00] | 0.096252 |

## MI308X 与 CUDA 推理一致性

相同固定检查点与任务，分别完整运行；这里只衡量硬件迁移的可复现程度。

| 分区 | 固定参照 | MI308X成功 | H20成功 | 成功翻转 | 首动作变化 | 整段动作变化 | 初始状态变化 |
|---|---|---:|---:|---:|---:|---:|---:|
| valid_seen | bare | 13 | 12 | 1 | 6 | 54 | 0 |
| valid_seen | m1 | 40 | 39 | 1 | 1 | 29 | 0 |
| valid_seen | m2 | 49 | 50 | 1 | 2 | 27 | 0 |
| valid_seen | lora | 41 | 41 | 4 | 0 | 30 | 0 |
| valid_unseen | bare | 15 | 14 | 1 | 4 | 60 | 0 |
| valid_unseen | m1 | 35 | 37 | 8 | 4 | 29 | 0 |
| valid_unseen | m2 | 46 | 46 | 2 | 0 | 21 | 0 |
| valid_unseen | lora | 50 | 49 | 5 | 4 | 25 | 0 |

## 1F 已归档单卡多技能部署压测

复用 MI308X 的 18 配置，不重跑。由冻结权重派生独立参数实例，仅证明系统开销，不声称学会 32 个新技能。LoRA grouped 为逐请求不同权重的两次 batched GEMM；merged-upper 是共享单适配器的理想上界，不支持异构实例。
基础输入 512 tokens、固定生成 64 tokens，3 轮预热、10 轮测量；GPU 同步计时。Prefill 包含前缀缓存构建，decode 统计后续 63 步。下列 IQR 为 [Q25,Q75]；原始十次测量保留在 deployment-results.json。

| 方法 | K | 输入tokens | 峰值GB median [IQR] | Prefill ms median [IQR] | Decode tok/s median [IQR] | 总延迟额外开销 |
|---|---:|---:|---|---|---|---:|
| bare | 1 | 512 | 16.591 [16.591, 16.591] | 70.203 [70.182, 70.214] | 39.803 [39.666, 39.910] | 0.00% |
| bare | 8 | 512 | 17.504 [17.504, 17.504] | 446.915 [446.847, 447.004] | 307.417 [307.254, 308.258] | 0.00% |
| bare | 32 | 512 | 20.631 [20.631, 20.631] | 1946.807 [1946.584, 1946.872] | 566.711 [566.646, 566.842] | 0.00% |
| kv | 1 | 512 | 16.622 [16.622, 16.622] | 71.863 [71.830, 71.881] | 39.465 [39.364, 39.541] | 0.92% |
| kv | 8 | 512 | 17.582 [17.582, 17.582] | 452.705 [452.591, 452.781] | 301.521 [300.605, 301.989] | 1.81% |
| kv | 32 | 512 | 20.942 [20.942, 20.942] | 1964.431 [1964.071, 1964.729] | 544.739 [544.556, 544.909] | 2.92% |
| lora-grouped | 1 | 512 | 16.691 [16.691, 16.691] | 81.025 [80.904, 81.151] | 23.642 [23.441, 23.746] | 66.11% |
| lora-grouped | 8 | 512 | 18.303 [18.303, 18.303] | 488.084 [488.004, 488.271] | 187.030 [185.524, 187.332] | 52.54% |
| lora-grouped | 32 | 512 | 23.827 [23.827, 23.827] | 2119.587 [2119.388, 2120.047] | 415.750 [415.629, 415.847] | 26.62% |
| lora-merged-upper | 1 | 512 | 16.608 [16.608, 16.608] | 70.956 [70.930, 70.973] | 39.401 [39.185, 39.505] | 1.02% |
| lora-merged-upper | 8 | 512 | 17.520 [17.520, 17.520] | 447.738 [447.563, 447.775] | 295.509 [291.456, 300.622] | 3.21% |
| lora-merged-upper | 32 | 512 | 20.647 [20.647, 20.647] | 1950.682 [1950.487, 1950.757] | 566.066 [565.892, 566.361] | 0.14% |
| text-compact | 1 | 928 | 16.716 [16.716, 16.716] | 95.509 [95.485, 95.525] | 39.305 [39.166, 39.535] | 2.75% |
| text-compact | 8 | 928 | 18.367 [18.367, 18.367] | 599.194 [599.044, 599.499] | 236.475 [236.301, 236.796] | 30.87% |
| text-compact | 32 | 928 | 24.035 [24.035, 24.035] | 3466.679 [3466.154, 3467.010] | 371.608 [371.563, 371.624] | 61.55% |
| text-family | 1 | 1736 | 16.924 [16.924, 16.924] | 247.132 [247.105, 247.137] | 39.239 [39.135, 39.618] | 12.08% |
| text-family | 8 | 1736 | 20.020 [20.020, 20.020] | 1130.140 [1129.760, 1130.357] | 162.445 [162.398, 162.458] | 102.87% |
| text-family | 32 | 1736 | 30.616 [30.616, 30.616] | 4506.743 [4506.224, 4507.218] | 222.505 [222.457, 222.536] | 146.50% |

| 方法 | K | Prefill额外开销 | 显存额外开销 | Decode/Bare |
|---|---:|---:|---:|---:|
| bare | 1 | 0.00% | 0.00% | 1.000 |
| bare | 8 | 0.00% | 0.00% | 1.000 |
| bare | 32 | 0.00% | 0.00% | 1.000 |
| kv | 1 | 2.36% | 0.18% | 0.992 |
| kv | 8 | 1.30% | 0.45% | 0.981 |
| kv | 32 | 0.91% | 1.51% | 0.961 |
| lora-grouped | 1 | 15.42% | 0.60% | 0.594 |
| lora-grouped | 8 | 9.21% | 4.56% | 0.608 |
| lora-grouped | 32 | 8.88% | 15.49% | 0.734 |
| lora-merged-upper | 1 | 1.07% | 0.10% | 0.990 |
| lora-merged-upper | 8 | 0.18% | 0.10% | 0.961 |
| lora-merged-upper | 32 | 0.20% | 0.08% | 0.999 |
| text-compact | 1 | 36.05% | 0.75% | 0.987 |
| text-compact | 8 | 34.07% | 4.93% | 0.769 |
| text-compact | 32 | 78.07% | 16.50% | 0.656 |
| text-family | 1 | 252.02% | 2.00% | 0.986 |
| text-family | 8 | 152.88% | 14.38% | 0.528 |
| text-family | 32 | 131.49% | 48.40% | 0.393 |

单模块磁盘大小 MB：`{"kv": 4.71876, "lora": 174.647944, "text-compact": 0.00193, "text-family": 0.0057}`。
单模块运行时参数 MB：`{"kv": 4.718592, "lora-grouped": 87.293952, "text": "no learned parameters; active token-cache cost included in peak memory"}`。文本无可训练参数，KV 缓存计入峰值。

## 证据与归档

结果、分硬件队列索引、逐任务成功与跨卡差异见同名 evidence 目录。原始日志、完整轨迹、冻结源码及权重保留在私有 OSS，以生产端 SHA-256 和完整回读校验关联。基础设施失败不计作任务失败；历史档案保持只读。ALFWorld 阶段正式封口，不启动后续实验。
