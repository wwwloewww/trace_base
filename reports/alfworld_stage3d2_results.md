# ALFWorld Stage 3-d-2 自动门控与合并触发数据对照

M²-Gated 未通过全部自动门槛，本组开发评测停止，相对 M¹ 的闭环收益未检验。

至少一组自动门槛未过，自迭代与单轮合并数据的开发性能比较未完成，现有证据不能裁决增量优势或等效。

Pooled-280 Step 82 开发评测成功 35/92。

## 训练与自动放行

组 A 仅将 Stage 3-c 的二阶残差峰值学习率从 1e-3 降至 5e-4。组 B 从中性提示初始化，合并 280 条触发数据，训练 82 步。两组共享冻结裸教师、seed 17 和冻结锚点。组 B 累计消费 328 条触发和 328 条锚点，匹配 M¹ 与二阶训练的总暴露量。

| 组别 | 合法动作 | 末四步 wake KL | 末四步 dorm KL | 梯度峰值 | 空生成 | 自动放行 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| m2 | 260/288（90.28%） | 0.28492 | 0.06651 | 1.36696 | 0 | False |
| pooled | 615/656（93.75%） | 0.10637 | 0.06806 | 2.61845 | 0 | True |

合法率至少 90%、末四步 wake KL 小于 0.25、dorm KL 小于 0.15、梯度峰值小于 20、空生成 0，五项须同时通过。

## 检查点与回退

- m2 Step 18 SHA-256 `a4457614a156cadd481e4b9959894d64c76054d423e07dc2606aadafe7a53b96`
  回退记录 {"bitwise_verified": true, "exception_elements": {"keys": 0, "values": 0}, "rollback_sha256": "97d9cf5a2ae4d4665dc40f0961c2370cf44e1ca5066852db12196943ae45474a", "restored_file_sha256": "41c8f961b67d4ec5862efdbb9cdecb3b7aa51931f41c16a7835a17b3ddf0703b", "parent_tensor_sha256": "394179a55584b48adea0e67bc20ef34191fd55dc608fe22e776b964865338e05"}
- m2 Step 36 SHA-256 `72f2d199abd4fd2044594c5c978fbd4647358be8556f33f695f1b5cf664f575c`
  回退记录 {"bitwise_verified": true, "exception_elements": {"keys": 0, "values": 0}, "rollback_sha256": "edc6a35a2c2c49a3036487a13b47de258150eae321d4703e5d5737985e1fa3e1", "restored_file_sha256": "41c8f961b67d4ec5862efdbb9cdecb3b7aa51931f41c16a7835a17b3ddf0703b", "parent_tensor_sha256": "394179a55584b48adea0e67bc20ef34191fd55dc608fe22e776b964865338e05"}
- pooled Step 70 SHA-256 `f6b4677bf76dae2a7ebdcf22fce2b91fd84be5919d194e77207befbc1c1340ac`
- pooled Step 82 SHA-256 `d6cd7f33960f2d9bfba088a00f1d7c6c12ccd3e22aa7f3bde999946fc2094aec`

## 配对开发评测

同批 92 局 valid_seen，MI308X，46 分片，seed 101，贪婪无思考，开启环境反馈。任务级 Bootstrap 20,000 次，seed 17。

| 对比 | 任务组 | 参照成功率 | 候选成功率 | 胜/负/平 | 差值 pp | 95% CI pp | McNemar p |
| --- | --- | --- | --- | --- | ---: | --- | ---: |
| pooled_vs_bare | overall | 14.13% | 38.04% | 22/0/70 | +23.91 | [+15.22, +32.61] | 4.76837e-07 |
| pooled_vs_bare | Clean | 22.22% | 51.85% | 8/0/19 | +29.63 | [+14.81, +48.15] | 0.0078125 |
| pooled_vs_bare | Heat | 6.25% | 50.00% | 7/0/9 | +43.75 | [+18.75, +68.75] | 0.015625 |
| pooled_vs_bare | Cool | 12.00% | 16.00% | 1/0/24 | +4.00 | [+0.00, +12.00] | 1 |
| pooled_vs_bare | PickTwo | 12.50% | 37.50% | 6/0/18 | +25.00 | [+8.33, +41.67] | 0.03125 |
| pooled_vs_m1 | overall | 43.48% | 38.04% | 6/11/75 | -5.43 | [-14.13, +3.26] | 0.332306 |
| pooled_vs_m1 | Clean | 66.67% | 51.85% | 0/4/23 | -14.81 | [-29.63, -3.70] | 0.125 |
| pooled_vs_m1 | Heat | 25.00% | 50.00% | 4/0/12 | +25.00 | [+6.25, +50.00] | 0.125 |
| pooled_vs_m1 | Cool | 24.00% | 16.00% | 1/3/21 | -8.00 | [-24.00, +8.00] | 0.625 |
| pooled_vs_m1 | PickTwo | 50.00% | 37.50% | 1/4/19 | -12.50 | [-29.17, +4.17] | 0.375 |

## 开发行为

| 组别 | 成功 | 合法率 | go 占比 | take/put/clean/cool/heat/open | 同 go ≥3 | 往返 ≥6 |
| --- | --- | --- | --- | --- | ---: | ---: |
| bare | 13/92 | 92.88% | 41.55% | 409/477/32/62/11/197 | 4 | 14 |
| m1 | 40/92 | 88.50% | 84.15% | 83/80/23/9/6/169 | 20 | 29 |
| old_m2 | 47/92 | 96.28% | 83.60% | 101/92/24/12/10/131 | 6 | 23 |
| lora | 41/92 | 97.42% | 85.54% | 89/88/22/12/15/157 | 4 | 27 |
| pooled | 35/92 | 96.53% | 84.55% | 89/87/31/7/15/177 | 11 | 27 |

未过自动门槛的组保留训练判定并停止本组开发评测。ALFWorld valid_unseen 与 Retail 独立测试继续封存，Stage 4 尚未启动。

[训练汇总](../evidence/alfworld/stage3d2_m2_gated_and_pooled/training-summary.json) · [配对汇总](../evidence/alfworld/stage3d2_m2_gated_and_pooled/paired-summary.json)
