import os
import json
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from vllm import LLM
from vllm.lora.request import LoRARequest
from concurrent.futures import ThreadPoolExecutor,as_completed
from tqdm import tqdm
import generate
import parameter as para
import transformers

class Dataset_net_p_q(Dataset):
    def __init__(self, data,y):
        super().__init__()
        self.data = data
        self.label = y

    def __len__(self):
        return len(self.label)
    
    def __getitem__(self, index):
        x = self.data[index]
        y = self.label[index]
        return x,y

def min_max_normalization(tensor):
    min_val, _ = torch.min(tensor,dim=-1,keepdim=True)
    max_val, _ = torch.max(tensor,dim=-1,keepdim=True)
    return (tensor - min_val) / (max_val - min_val)

def yb(sft_a,ref_a,sft_b,ref_b,lm_sft_b,lm_ref_b):
    sft_a = sft_a.to(torch.bfloat16).to(para.device) 
    sft_b = sft_b.to(torch.bfloat16).to(para.device)
    cat_input=torch.cat([sft_a, sft_b], dim=-1)
    sft_a = sft_a @ lm_sft_b
    sft_b = sft_b @ lm_sft_b
    ref_a = ref_a.to(torch.bfloat16).to(para.device) @ lm_ref_b
    ref_b = ref_b.to(torch.bfloat16).to(para.device) @ lm_ref_b
    sft_a = torch.log_softmax(sft_a,dim=-1)
    sft_b = torch.log_softmax(sft_b,dim=-1)
    ref_a = torch.log_softmax(ref_a,dim=-1)
    ref_b = torch.log_softmax(ref_b,dim=-1)
    logits=para.beta_value * ((sft_a-ref_a) - (sft_b-ref_b))
    if para.abl_mpd:
        loss = -torch.log(torch.softmax(logits,dim=-1)).mean()
    else:
        loss = -F.logsigmoid(logits).mean()
    r_sample = torch.mean(min_max_normalization(logits) + 1 - min_max_normalization(sft_b))
    return cat_input, loss, r_sample

def get_first_round_loss():
    loss_all_clients = {}
    loss_all_server = {}
    # generate.cot_generate(0)
    
    generate.hs_generate(1)
    load_model = transformers.AutoModelForCausalLM.from_pretrained(para.server_model['base_model_path'],cache_dir=None,
                                                                            torch_dtype=torch.bfloat16,use_cache=False,trust_remote_code=True)
    ser_ref_model_lm_head=load_model.lm_head.weight.data.t().to(para.device)
    ser_sft_model_lm_head = torch.load(para.server_model['sft_lm_head']).t().to(para.device)
    for i_client,model in enumerate(para.client_model):
        ser_sft_hidden_states,cli_sft_hidden_states,ser_ref_hidden_states,cli_ref_hidden_states=torch.load(para.server_model['hs_path'])[i_client]
        server_loss = []
        # 
        with ThreadPoolExecutor(max_workers=para.max_workers) as executor:
            res=[executor.submit(yb,
                                 cli_sft_hidden_states[i],
                                 cli_ref_hidden_states[i],
                                 ser_sft_hidden_states[i],
                                 ser_ref_hidden_states[i],
                                 ser_ref_model_lm_head,
                                 ser_sft_model_lm_head,) for i in range(ser_sft_hidden_states.shape[0])]
            for ress in tqdm(as_completed(res)):
                server_loss.append(ress.result()[1])
        loss_all_server[model['name']] = torch.Tensor(server_loss)
        
        ser_sft_hidden_states,cli_sft_hidden_states,ser_ref_hidden_states,cli_ref_hidden_states=torch.load(model['hs_path'])
        cli_sft_model_lm_head=torch.load(model['ref_lm_head']).t().to(para.device)
        load_model = transformers.AutoModelForCausalLM.from_pretrained(model['base_model_path'],cache_dir=None,
                                                                            torch_dtype=torch.bfloat16,use_cache=False,trust_remote_code=True)
        cli_ref_model_lm_head=load_model.lm_head.weight.data.t().to(para.device)
        del load_model
        torch.cuda.empty_cache()
        
        client_loss = []
        with ThreadPoolExecutor(max_workers=para.max_workers) as executor:
            res=[executor.submit(yb,
                                 ser_sft_hidden_states[i],
                                 ser_ref_hidden_states[i],
                                 cli_sft_hidden_states[i],
                                 cli_ref_hidden_states[i],
                                 cli_sft_model_lm_head,
                                 cli_ref_model_lm_head,) for i in range(cli_sft_hidden_states.shape[0])]
            for ress in tqdm(as_completed(res)):
                client_loss.append(ress.result()[1])
        loss_all_clients[model['name']] = torch.Tensor(client_loss)
    
    torch.save(loss_all_server,para.loss_all_server_path)
    torch.save(loss_all_clients,para.loss_all_clients_path)
    del ser_ref_model_lm_head,ser_sft_model_lm_head,cli_sft_model_lm_head,cli_ref_model_lm_head
    del ser_sft_hidden_states,cli_sft_hidden_states,ser_ref_hidden_states,cli_ref_hidden_states
    del loss_all_clients,loss_all_server
    torch.cuda.empty_cache()

class BatchDatasetLoader:
    def __init__(self, dataset: str, batch_size: int):
        self.inputs, self.outputs =[],[]
        for data in json.load(open(dataset, "r")):
            self.inputs.append(data['qestion'])
            self.outputs.append(data['answer'])
        self.index = 0
        self.batch_size = batch_size
        self.length = len(self.inputs)
    def __len__(self):
        if self.batch_size == -1:
            return 1
        else:
            return self.length // self.batch_size
    def __getitem__(self, index):
        if self.batch_size == -1:
            if index >= self.__len__():
                raise StopIteration
            else:
                return self.inputs, self.outputs
        else:
            if self.length % self.batch_size == 0:
                if index >= self.__len__():
                    raise StopIteration
                else:
                    tmp_inputs, tmp_outputs = [], []
                    for i in range(index * self.batch_size, min((index + 1) * self.batch_size, self.length)):
                        tmp_inputs.append(self.inputs[i])
                        tmp_outputs.append(self.outputs[i])
                    return tmp_inputs, tmp_outputs
            else:
                if index > self.__len__():
                    raise StopIteration
                else:
                    tmp_inputs, tmp_outputs = [], []
                    for i in range(index * self.batch_size, min((index + 1) * self.batch_size, self.length)):
                        tmp_inputs.append(self.inputs[i])
                        tmp_outputs.append(self.outputs[i])
                    return tmp_inputs, tmp_outputs

if __name__=="__main__":
    get_first_round_loss()