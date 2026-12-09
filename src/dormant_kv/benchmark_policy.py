"""One resident local Qwen policy for benchmark actions and self-reflection."""
import copy
from pathlib import Path


class LocalBenchmarkPolicy:
    def __init__(self,model,*,thinking=False,max_new_tokens=256):
        import torch
        from transformers import AutoModelForCausalLM,AutoTokenizer
        self.torch=torch;self.thinking=thinking;self.max_new_tokens=max_new_tokens
        self.prefix=None;self.playbook=''
        if not Path(model).is_dir():raise FileNotFoundError('Existing offline model cache required')
        self.model=AutoModelForCausalLM.from_pretrained(model,dtype=torch.bfloat16,
            attn_implementation='sdpa',local_files_only=True).to('cuda').eval().requires_grad_(False)
        self.tokenizer=AutoTokenizer.from_pretrained(model,local_files_only=True)

    def encode(self,messages,tools=None):
        messages=copy.deepcopy(messages)
        if self.playbook:
            if messages and messages[0]['role']=='system':messages[0]['content']+='\n'+self.playbook
            else:messages.insert(0,{'role':'system','content':self.playbook})
        return self.tokenizer.apply_chat_template(messages,tools=tools,tokenize=True,
            enable_thinking=self.thinking,add_generation_prompt=True,return_dict=True,
            return_tensors='pt').to('cuda')

    def generate(self,messages,tools=None,*,seed=17,sample=False,max_new_tokens=None,temperature=None,training_sample=False):
        from dormant_kv.generation import generate_with_cache,prepare_generation_inputs
        torch=self.torch;inputs=self.encode(messages,tools)
        maximum=max_new_tokens or (1536 if self.thinking else self.max_new_tokens)
        if training_sample:
            config={'do_sample':True,'temperature':1.,'top_p':1.,'top_k':0}
        elif self.thinking:
            config={'do_sample':True,'temperature':.6,'top_p':.95,'top_k':20}
        elif sample:
            config={'do_sample':True,'temperature':.7,'top_p':.95,'top_k':0}
        else:config={'do_sample':False}
        if temperature is not None:config.update(do_sample=True,temperature=temperature)
        prepared=prepare_generation_inputs(inputs.input_ids,inputs.attention_mask,prefix=self.prefix)
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(seed)
            output=generate_with_cache(self.model,**prepared,**config,max_new_tokens=maximum)
        tokens=output[0,inputs.input_ids.shape[1]:].tolist()
        text=self.tokenizer.decode(tokens,skip_special_tokens=False)
        return {'text':text,'thinking':self.thinking,'think_closed':not self.thinking or '</think>' in text,'token_ids':tokens,
                'prompt_token_ids':inputs.input_ids[0].tolist(),'truncated':len(tokens)==maximum}
