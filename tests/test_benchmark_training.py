import unittest
from dormant_kv.benchmark_training import R1_GROUPS,logical_batches,lr_multiplier


class MatchedTrainingTests(unittest.TestCase):
    def test_six_groups_share_every_wake_row_and_seed_rank_exactly_once(self):
        reference=None
        for group in R1_GROUPS:
            batches=list(logical_batches(group,183))
            wake=[(step,rank,index) for step,batch in enumerate(batches,1) for rank,stream,index in batch if stream=='wake_r1']
            if reference is None:reference=wake
            self.assertEqual(wake,reference)
            self.assertEqual(sorted(x[-1] for x in wake),list(range(183)))
            self.assertEqual(len(batches),46)
            self.assertTrue(all(len(batch)==(4 if group.startswith('unanchored') else 8) for batch in batches[:-1]))
            dorm=[index for batch in batches for _,stream,index in batch if stream=='dorm_r1']
            self.assertEqual(sorted(dorm),[] if group.startswith('unanchored') else list(range(183)))

    def test_m2_keeps_2_2_4_without_old_40_step_minimum(self):
        batches=list(logical_batches('m2',182,40))
        self.assertEqual(len(batches),22)
        for batch in batches:
            self.assertEqual([stream for _,stream,_ in batch],['wake_r2']*2+['wake_r1']*2+['dorm_r1']*2+['dorm_r2']*2)
            self.assertEqual([rank for rank,_,_ in batch],list(range(8)))
        first_epoch=[index for batch in batches[:20] for _,stream,index in batch if stream=='wake_r2']
        self.assertEqual(sorted(first_epoch),list(range(40)))

    def test_fixed_warmup_and_final_cosine_floor(self):
        self.assertEqual(lr_multiplier(1,46),.25)
        self.assertEqual(lr_multiplier(4,46),1)
        self.assertEqual(lr_multiplier(46,46),.1)

    def test_offline_CE_scores_full_completion_and_only_carrier_gets_gradients(self):
        import torch
        from transformers import Qwen3Config,Qwen3ForCausalLM
        from trace_base.lora import FrozenLoRA
        from dormant_kv.residual_kv import ResidualKVPrefix
        from dormant_kv.online_distill import PrefixLogits
        from dormant_kv.benchmark_training import completion_cross_entropy
        from torch.nn import functional as F
        for carrier in ['kv','lora']:
            torch.manual_seed(17)
            model=Qwen3ForCausalLM(Qwen3Config(vocab_size=40,hidden_size=32,intermediate_size=64,
                num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,head_dim=8,
                max_position_embeddings=128)).eval()
            if carrier=='kv':
                adapter=ResidualKVPrefix(model,torch.tensor([[1,2,3]]));student=PrefixLogits(adapter)
            else:adapter=FrozenLoRA(model,rank=4,alpha=8);student=model
            adapter.enable_gradient_checkpointing()
            prompt=torch.tensor([1,2,3,4]);completion=torch.tensor([8,9,10,2])
            loss=completion_cross_entropy(student,prompt,completion)
            ids=torch.cat((prompt,completion[:-1]))[None]
            if carrier=='kv':full=model.lm_head(adapter.hidden_states(ids,torch.ones_like(ids)))
            else:full=model(input_ids=ids,use_cache=False).logits
            expected=F.cross_entropy(full[0,len(prompt)-1:],completion)
            torch.testing.assert_close(loss,expected)
            loss.backward()
            params=list(adapter.adapter_state().values())
            self.assertTrue(all(p.grad is not None for p in params))
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in params),0)
            adapted={id(p) for p in params}
            self.assertTrue(all(p.grad is None for p in model.parameters() if id(p) not in adapted))
