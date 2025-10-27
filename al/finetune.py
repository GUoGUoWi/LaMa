from dataclasses import dataclass, field
from typing import Optional
import torch
from torch.utils.data import Dataset
from deepspeed import zero
from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus
import transformers
from peft import LoraConfig, get_peft_model
import copy
import json
import parameter as para
import os
IGNORE_TOKEN_ID = transformers.trainer_pt_utils.LabelSmoother.ignore_index

@dataclass
class ModelArguments:
    model_name_or_path: Optional[str] = field(default="./qwen0.6b")
    
@dataclass
class TrainingArguments(transformers.TrainingArguments):
    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    model_max_length: int = field(
        default=8192,
        metadata={
            "help": "Maximum sequence length. Sequences will be right padded (and possibly truncated)."
        },
    )
    use_lora: bool = False
    cur_round: int = 0
    # order : int = 0
    # second_ft : int = 0
    # end : str = None
    # label_names = ['labels','weights'],
    # remove_unused_columns = False,
    # include_inputs_for_metrics= True # compute metrics 时需要原始输出来计算评价指标
@dataclass
class DataArguments:
    data_path: str = field(
        default=None, metadata={"help": "Path to the training data."}
    )
@dataclass
class LoraArguments:
    lora_r: int = 16
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_bias: str = "none"
    q_lora: bool = False
def maybe_zero_3(param):
    if hasattr(param, "ds_id"):
        assert param.ds_status == ZeroParamStatus.NOT_AVAILABLE
        with zero.GatheredParameters([param]):
            param = param.data.detach().cpu().clone()
    else:
        param = param.detach().cpu().clone()
    return param
def get_peft_state_maybe_zero_3(named_params, bias):
    if bias == "none":
        to_return = {k: t for k, t in named_params if "lora_" in k}
    elif bias == "all":
        to_return = {k: t for k, t in named_params if "lora_" in k or "bias" in k}
    elif bias == "lora_only":
        to_return = {}
        maybe_lora_bias = {}
        lora_bias_names = set()
        for k, t in named_params:
            if "lora_" in k:
                to_return[k] = t
                bias_name = k.split("lora_")[0] + "bias"
                lora_bias_names.add(bias_name)
            elif "bias" in k:
                maybe_lora_bias[k] = t
        for k, t in maybe_lora_bias:
            if bias_name in lora_bias_names:
                to_return[bias_name] = t
    else:
        raise NotImplementedError
    to_return = {k: maybe_zero_3(v) for k, v in to_return.items()}
    return to_return
local_rank = None
def rank0_print(*args):
    if local_rank == 0:
        print(*args)
def _tokenize_fn(strings, tokenizer):
    """Tokenize a list of strings."""
    tokenized_list = [
        tokenizer(
            text,
            return_tensors="pt",
            padding="longest",
            max_length=tokenizer.model_max_length,
            truncation=True,
        )
        for text in strings
    ]
    input_ids = labels = [tokenized.input_ids[0] for tokenized in tokenized_list]
    input_ids_lens = labels_lens = [
        tokenized.input_ids.ne(tokenizer.pad_token_id).sum().item() for tokenized in tokenized_list
    ]
    return dict(
        input_ids=input_ids,
        labels=labels,
        input_ids_lens=input_ids_lens,
        labels_lens=labels_lens,
    )
def preprocess(sources,targets,tokenizer,):
    """Preprocess the data by tokenizing."""
    examples = [s + t for s, t in zip(sources, targets)]
    examples_tokenized, sources_tokenized = [_tokenize_fn(strings, tokenizer) for strings in (examples, sources)]
    input_ids = examples_tokenized["input_ids"]
    labels = copy.deepcopy(input_ids)
    for label, source_len in zip(labels, sources_tokenized["input_ids_lens"]):
        label[:source_len] = IGNORE_TOKEN_ID
    return dict(input_ids=input_ids, labels=labels)
class SupervisedDataset(Dataset):
    """Dataset for supervised fine-tuning."""
    def __init__(self, raw_data,  tokenizer,  max_len: int):
        super(SupervisedDataset, self).__init__()
        prompt_input = para.PROMPT_TEMPLATE
        sources= [prompt_input.format_map(example) for example in raw_data]
        targets = [f"{example['answer']}{tokenizer.eos_token}" for example in raw_data]
        if 'score' in raw_data[0]:
            weights = [example['score'] for example in raw_data]
            self.weights = weights
        else:
            self.weights = None
        self.sources = sources
        self.targets = targets
    def __len__(self):
        return len(self.sources)
    def __getitem__(self, i):
        if self.weights is None:
            return dict(input_ids=self.sources[i], labels=self.targets[i])
        else:
            return dict(input_ids=self.sources[i], labels=self.targets[i], weights=self.weights[i])
  
@dataclass
class DataCollatorForSupervisedDataset(object):
    """Collate examples for supervised fine-tuning."""
    def __init__(self,tokenizer):
        self.tokenizer = tokenizer
    def __call__(self, instances):
        sources = []
        targets = []
        for instance in instances:
            # print(instance.keys()) # dict_keys(['input_ids', 'labels'])
            source = instance['input_ids']
            target = instance['labels']
            sources.append(source)
            targets.append(target)
        data_dict = preprocess(sources, targets, self.tokenizer)
        input_ids, labels = data_dict['input_ids'], data_dict['labels']
        input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id
        )
        labels = torch.nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=IGNORE_TOKEN_ID)
        if 'weights' in instances[0]:
            weights = [instance['weights'] for instance in instances]
            return dict(input_ids=input_ids, labels=labels, weights=weights,
                attention_mask=input_ids.ne(self.tokenizer.pad_token_id),)
        else:
            return dict(input_ids=input_ids, labels=labels,
                attention_mask=input_ids.ne(self.tokenizer.pad_token_id),)

def make_supervised_data_module(tokenizer, data_args, max_len,):
    train_json = json.load(open(data_args.data_path, "r"))
    train_dataset = SupervisedDataset(train_json, tokenizer=tokenizer, max_len=max_len)
    data_collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer)
    return dict(train_dataset=train_dataset, eval_dataset=None, data_collator=data_collator)

def train():
    global local_rank
    parser = transformers.HfArgumentParser(
        (ModelArguments, DataArguments,  TrainingArguments, LoraArguments)
    )
    (
        model_args, data_args, training_args, lora_args,
    ) = parser.parse_args_into_dataclasses()
    local_rank = training_args.local_rank

    model = transformers.AutoModelForCausalLM.from_pretrained(  
        model_args.model_name_or_path,
        cache_dir=training_args.cache_dir,
        torch_dtype=torch.bfloat16,
        use_cache=False,  
        trust_remote_code=True
    )
    tokenizer = transformers.AutoTokenizer.from_pretrained(  
        model_args.model_name_or_path,
        cache_dir=training_args.cache_dir,
        model_max_length=training_args.model_max_length,
        padding_side="right",
        use_fast=False,
        trust_remote_code=True,
    )
    tokenizer.pad_token_id = tokenizer.eos_token_id
    if training_args.use_lora:
        def find_all_linear_names(model):
            cls = torch.nn.Linear
            lora_module_names = set()
            for name, module in model.named_modules():
                if isinstance(module, cls):
                    names = name.split('.')
                    lora_module_names.add(names[0] if len(names) == 1 else names[-1])
            if 'lm_head' in lora_module_names:  # needed for 16-bit
                lora_module_names.remove('lm_head')
            return list(lora_module_names)
        lora_config = LoraConfig(  
            r=lora_args.lora_r,
            lora_alpha=lora_args.lora_alpha,
            target_modules=find_all_linear_names(model),
            lora_dropout=lora_args.lora_dropout,
            bias=lora_args.lora_bias,
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config) 
    model_name=model_args.model_name_or_path.split('/')[-1]
    if training_args.cur_round==1:
        if os.path.exists(f"{para.temp_dir}lora_file_{model_name}_ref"):
            model.load_state_dict(torch.load(f"{para.temp_dir}lora_file_{model_name}_ref"), strict=False)
        else:
            model.load_state_dict(torch.load(f"{para.temp_dir}lora_file_{model_name}_sft"), strict=False)
    elif training_args.cur_round>1:
        model.load_state_dict(torch.load(f"{para.temp_dir}lora_file_{model_name}_sft"), strict=False)
        
    if training_args.gradient_checkpointing:
        model.enable_input_require_grads()
    data_module = make_supervised_data_module(  
        tokenizer=tokenizer, data_args=data_args, max_len=training_args.model_max_length
    )
    
    for param in model.lm_head.parameters():
        with zero.GatheredParameters([param], modifier_rank=0):
            param.requires_grad=True
            
    
    trainer = transformers.Trainer(model=model, tokenizer=tokenizer, args=training_args, **data_module)
    trainer.train()
    
    # trainer.save_state()
    is_z3=False
    if transformers.integrations.deepspeed.is_deepspeed_zero3_enabled():
        state_dict = trainer.model_wrapped._zero3_consolidated_16bit_state_dict()
        is_z3=True
    else:
        if trainer.args.use_lora:
            state_dict = get_peft_state_maybe_zero_3(trainer.model.named_parameters(), lora_args.lora_bias)
        else:
            state_dict = trainer.model.state_dict()
    
    for param in model.lm_head.parameters():
        with zero.GatheredParameters([param], modifier_rank=0):
            lm_head_param=param.clone()
            
    if model_name==para.server_model['name']:
        is_server=True
    else:
        is_server=False
    if trainer.args.should_save and trainer.args.local_rank == 0:
        if is_z3:
            if training_args.cur_round>0 or is_server:
                trainer._save(f"{para.temp_dir}{model_name}_sft", state_dict=state_dict)
            else:
                trainer._save(f"{para.temp_dir}{model_name}_ref", state_dict=state_dict)
            if training_args.use_lora:
                state_dict = {k:v for k,v in state_dict.items() if 'lora' in k}
        else:
            if training_args.cur_round>0 or is_server:
                trainer.save_model(f"{para.temp_dir}{model_name}_sft")
            else:
                trainer.save_model(f"{para.temp_dir}{model_name}_ref")
        print("start save model")
        if training_args.cur_round>0 or is_server:
            torch.save(state_dict,f"{para.temp_dir}lora_file_{model_name}_sft")
            print(f"saved lora_file_{model_name}_sft")
            torch.save(lm_head_param,f"{para.temp_dir}lm_head_{model_name}_sft")
            print(f"saved lm_head_{model_name}_sft")
        else:
            torch.save(state_dict,f"{para.temp_dir}lora_file_{model_name}_ref")
            print(f"saved lora_file_{model_name}_ref")
            torch.save(lm_head_param,f"{para.temp_dir}lm_head_{model_name}_ref")
            print(f"saved lm_head_{model_name}_ref")

if __name__ == "__main__":
    train()
    # os.system('rm -rf ./checkpoint*/')