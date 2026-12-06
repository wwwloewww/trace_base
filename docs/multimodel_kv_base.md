# 多模型 KV 与在线生成公共底座

本阶段仅升级代码并执行本地微型模型单测。没有提交GPU任务、采集轨迹或修改历史实验结果，W2/W2-b仍保持各自冻结版本的结果与暂停状态。

## 支持范围

| 配置model_type | 模型家族 | 中性chat格式 |
| --- | --- | --- |
| qwen3 | Qwen3 | ChatML user turn |
| llama | Llama-3.1 | begin_of_text + user header + eot_id |
| qwen2 | Qwen2.5 | ChatML user turn |

原生KV与Residual KV不再依赖QK-Norm或必需的layer_types字段；存在非空layer_types时仍拒绝滑窗层。FrozenLoRA在三个家族上覆盖q/k/v/o及gate/up/down投影。其他架构仍显式拒绝。

`neutral_prompt_ids(tokenizer, slots=32, domain="alfworld", model_type=None)`支持alfworld、webshop、bfcl、scienceworld。默认32槽；也支持其他能容纳完整chat的预算。域文本与普通中性补充语句均按实际tokenizer编码，完整保留起止控制符，严格验证长度和起始token。预算不足或家族不匹配会报错。真实Qwen3 tokenizer验证：历史ALFWorld/WebShop的32-token序列保持完全一致，四域均通过16/32/48-token预算。

父缓存按keys的slot维推断长度，同时验证层数、KV头、head_dim、values形状及dtype。head_dim缺省时使用hidden_size/num_attention_heads。冻结父缓存独立保存，FP32残差为唯一可训练项；回滚清零增量，不在已舍入缓存上反减。零残差保留父缓存全部位模式（包括负零），反向保持原加法梯度。

## 统一生成入口

```python
from dormant_kv.generation import prepare_generation_inputs, generate_with_cache
from dormant_kv.residual_kv import ResidualKVPrefix, neutral_prompt_ids
import torch

# backbone与tokenizer必须来自同一模型；每个worker独立拥有模型与缓存。
neutral = neutral_prompt_ids(tokenizer, 32, domain="bfcl",
                             model_type=backbone.config.model_type)
adapter = ResidualKVPrefix(backbone, torch.tensor([neutral], device=backbone.device))
adapter.enable_gradient_checkpointing()
request = prepare_generation_inputs(input_ids, attention_mask, prefix=adapter)
result = generate_with_cache(backbone, **request, do_sample=False, max_new_tokens=96)
```

LoRA可替换adapter，调用方式相同。每轮重新准备request，保留模型常驻但不复用已写入的会话缓存。

公共helper不保留会被HF固定复用的显式position_ids，让HF从不断增长的attention_mask逐token重建位置；同时显式提供虚拟KV前缀的cache_position偏移，避免切掉真实输入。生成期间暂时关闭原生checkpoint开关，结束或异常时恢复；不丢弃past_key_values，也不影响后续checkpointed反向。

旧`QwenPolicy.generate`、WebShop的`TrainingPolicy.generate`和`WebShopPolicy.generate`均接入公共helper；`train_lora.py`与`train_webshop.py`调用签名不变。WebShop旧模块继续导出generation_inputs/inference_checkpointing_disabled两个名称。显式文件列表的打包器也会携带新generation.py；历史已部署包不改写。

## 本地验收

准备训练依赖的本项目uv环境后运行：

```bash
uv run pytest tests/test_kv_prefix.py tests/test_multimodel_kv_prefix.py
```

工作区95项通过；仅含本次暂存代码的独立快照93项通过。差额为工作区原有的两项未提交测试，它们被保留且不混入本次commit。额外兼容检查：

```bash
uv run pytest tests/test_webshop_training.py tests/test_lora.py tests/test_generation.py tests/test_carrier_generation.py
```

另21项通过。微型模型覆盖三个家族，Llama使用llama3 RoPE缩放且没有QK-Norm/layer_types；验证零残差缓存及完整序列logits最大误差<1e-5、残差非零梯度及骨干无梯度、5/17/32槽FP32/BF16父缓存的零异常位回滚、KV/非零LoRA适配器六token贪婪序列精确一致、逐步logits误差<1e-5、左填充批次及checkpoint异常恢复。四域chat使用离线byte-BPE fixture验证完整格式与预算；不下载模型权重。

独立快照只导出源码、指定测试与项目配置，不读取或导出封存清单、evidence或reports。本轮没有启动后续四条实验线。

环境：Python 3.12.16，Torch 2.6.0，Transformers 4.57.6，pytest 9.2.0；CPU执行。
