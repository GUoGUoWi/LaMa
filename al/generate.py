import json
import torch
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
import parameter as para
import os
import utils
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor,as_completed
import pickle

def cot_generate(cur_round):
    sampling_params = SamplingParams(temperature=0, top_p=1, max_tokens=256, stop=para.stop_tokens)
    cli_model=[]
    os.environ['CUDA_VISIBLE_DEVICES'] = para.server_model['vllm_device']
    if cur_round==0:  #server ref
        if para.server_model['name']=='qwen72b':
            ser_model = LLM(model=para.server_model['base_model_path'], dtype=torch.bfloat16,tensor_parallel_size=len(para.server_model['vllm_device'].split(',')), trust_remote_code=True, gpu_memory_utilization=0.8,max_model_len=8192)
        else:
            ser_model = LLM(model=para.server_model['base_model_path'], dtype=torch.bfloat16,tensor_parallel_size=len(para.server_model['vllm_device'].split(',')), trust_remote_code=True,max_model_len=8192)
    elif cur_round>0:  #server sft
        if para.server_model['name']=='qwen72b':
            ser_model = LLM(model=para.server_model['base_model_path'], dtype=torch.bfloat16,tensor_parallel_size=len(para.server_model['vllm_device'].split(',')), trust_remote_code=True, enable_lora=True,max_lora_rank=para.server_model['ft_lora_r'], gpu_memory_utilization=0.8,max_model_len=8192)
        else:
            ser_model = LLM(model=para.server_model['base_model_path'], dtype=torch.bfloat16,tensor_parallel_size=len(para.server_model['vllm_device'].split(',')), trust_remote_code=True, enable_lora=True,max_lora_rank=para.server_model['ft_lora_r'],max_model_len=8192)
    for c_m in para.client_model:
        os.environ['CUDA_VISIBLE_DEVICES'] = c_m['vllm_device']
        cli_model.append(LLM(model=c_m['base_model_path'],dtype=torch.bfloat16,tensor_parallel_size=len(c_m['vllm_device'].split(',')), trust_remote_code=True, enable_lora=True,max_lora_rank=c_m['ft_lora_r'],max_model_len=8192))
        
    questions, _ = utils.BatchDatasetLoader(para.public_data_path, -1)[0]
    if para.is_zero_shot:
        tmp = "You are supposed to give an answer to a given problem."
    else:
        tmp ="You are supposed to give an answer to a given problem.\n\n\nProblem:\n{qestion}\nSolution:\n{answer}\n"
        tmp=tmp.format_map(para.few_shot)
    prefix = "\nProblem:\n{qestion}\nSolution:\n"
    input_strs=[tmp+prefix.format(qestion=q) for q in questions]
    
    cli_outputs = []
    if cur_round==0:
        with ThreadPoolExecutor(max_workers=len(para.client_model)+1) as executor:
            res=[executor.submit(ser_model.generate, input_strs, sampling_params)]
            for i,c_m in enumerate(para.client_model):
                res.append(executor.submit(cli_model[i].generate, input_strs, sampling_params, lora_request=LoRARequest("2950"+str(i),1,c_m['ref_model_path'])))
            for ress in tqdm(as_completed(res)):
                cli_outputs.append(ress.result())
    elif cur_round>0: # for train_step_1
        with ThreadPoolExecutor(max_workers=len(para.client_model)+1) as executor:
            res=[executor.submit(ser_model.generate, input_strs, sampling_params, lora_request=LoRARequest("29500",1,para.server_model['sft_model_path']))]
            for i,c_m in enumerate(para.client_model):
                res.append(executor.submit(cli_model[i].generate, input_strs, sampling_params, lora_request=LoRARequest("2950"+str(i),1,c_m['sft_model_path'])))
            for ress in tqdm(as_completed(res)):
                cli_outputs.append(ress.result())
    ser_outputs = cli_outputs.pop(0)
    
    ser_generation = []
    for i,output in enumerate(ser_outputs):
        ser_generation.append({'qestion':output.prompt,'answer':output.outputs[0].text,'id':i})
    
    cli_generations = []
    for cli_output in cli_outputs:
        cli_generation=[]
        for i,output in enumerate(cli_output):
            cli_generation.append({'qestion':output.prompt,'answer':output.outputs[0].text,'id':i})
        cli_generations.append(cli_generation)
    
    del ser_model,cli_model
    torch.cuda.empty_cache()
    torch.save([ser_generation,cli_generations],para.cot_cli_ser)
    total_MB = len(pickle.dumps(ser_generation))*3 + len(pickle.dumps(cli_generations))
    para.write_log_info(f"communication cost : {total_MB/1024**2} MB\n")
    

def batch_encode(model,batch_size,text,lora_request=None):
    outputs=[]
    for i in range(0,len(text),batch_size):
        if lora_request is not None:
            output=model.encode(text[i:i+batch_size], lora_request=lora_request)
        else:
            output=model.encode(text[i:i+batch_size])
        for j in output:
            outputs.append(j.outputs.data)
    return torch.stack(outputs,dim=0)

def hs_generate(cur_round):
    # generate hidden states
    server_cot,client_cot=torch.load(para.cot_cli_ser)
    # if cur_round==1:
    os.environ['CUDA_VISIBLE_DEVICES'] = para.server_model['vllm_device']
    if para.server_model['name']=='qwen72b':
        ser_model=LLM(model=para.server_model['base_model_path'],dtype=torch.bfloat16, tensor_parallel_size=len(para.server_model['vllm_device'].split(',')), trust_remote_code=True, task="embed",enable_lora=True,max_lora_rank=para.server_model['ft_lora_r'], gpu_memory_utilization=0.8,max_model_len=8192)
    else:
        ser_model=LLM(model=para.server_model['base_model_path'],dtype=torch.bfloat16, tensor_parallel_size=len(para.server_model['vllm_device'].split(',')), trust_remote_code=True, task="embed",enable_lora=True,max_lora_rank=para.server_model['ft_lora_r'],max_model_len=8192)
    os.environ['CUDA_VISIBLE_DEVICES'] = para.server_model['base_vllm_device']
    if para.server_model['name']=='qwen72b':
        ser_model_base=LLM(model=para.server_model['base_model_path'],dtype=torch.bfloat16, tensor_parallel_size=len(para.server_model['base_vllm_device'].split(',')), trust_remote_code=True, task="embed", gpu_memory_utilization=0.8,max_model_len=8192)
    else:
        ser_model_base=LLM(model=para.server_model['base_model_path'],dtype=torch.bfloat16, tensor_parallel_size=len(para.server_model['base_vllm_device'].split(',')), trust_remote_code=True, task="embed",max_model_len=8192)
    tokenizer = ser_model.get_tokenizer()
    ser_cot = [tmp['answer'] for tmp in server_cot]
    saved_hs=[]
    for i_client,model in enumerate(para.client_model):
        cli_cot = [tmp['answer'] for tmp in client_cot[i_client]]
        input_ser = tokenizer.batch_encode_plus(ser_cot)['input_ids']
        input_cli = tokenizer.batch_encode_plus(cli_cot)['input_ids']
        for i in range(len(input_ser)):
            if len(input_ser[i]) < len(input_cli[i]):
                input_ser[i] = input_ser[i] + [tokenizer.eos_token_id] * (len(input_cli[i]) - len(input_ser[i]))
            elif len(input_ser[i]) > len(input_cli[i]):
                input_cli[i] = input_cli[i] + [tokenizer.eos_token_id] * (len(input_ser[i]) - len(input_cli[i]))
        input_ser = tokenizer.batch_decode(input_ser)
        input_cli = tokenizer.batch_decode(input_cli)
        ser_sft_hidden_states = batch_encode(ser_model,25,input_ser,LoRARequest("29500",1,para.server_model['sft_model_path']))
        cli_sft_hidden_states = batch_encode(ser_model,25,input_cli,LoRARequest("29500",1,para.server_model['sft_model_path']))
        ser_ref_hidden_states = batch_encode(ser_model_base,25,input_ser)
        cli_ref_hidden_states = batch_encode(ser_model_base,25,input_cli)
        saved_hs.append([ser_sft_hidden_states,cli_sft_hidden_states,ser_ref_hidden_states,cli_ref_hidden_states])
    torch.save(saved_hs,para.server_model['hs_path'])
    del ser_model
    del ser_model_base
    torch.cuda.empty_cache()
    for i_client,model in enumerate(para.client_model):
        os.environ['CUDA_VISIBLE_DEVICES'] = model['vllm_device']
        cli_model = LLM(model=model['base_model_path'],dtype=torch.bfloat16, tensor_parallel_size=len(model['vllm_device'].split(',')), trust_remote_code=True, task="embed",enable_lora=True,max_lora_rank=model['ft_lora_r'],max_model_len=8192)
        if cur_round==1:
            os.environ['CUDA_VISIBLE_DEVICES'] = model['base_vllm_device']
            cli_model_base = LLM(model=model['base_model_path'],dtype=torch.bfloat16, tensor_parallel_size=len(model['base_vllm_device'].split(',')), trust_remote_code=True, task="embed",max_model_len=8192)
        tokenizer = cli_model.get_tokenizer()
        cli_cot = [tmp['answer'] for tmp in client_cot[i_client]]
        input_ser = tokenizer.batch_encode_plus(ser_cot)['input_ids']
        input_cli = tokenizer.batch_encode_plus(cli_cot)['input_ids']
        for i in range(len(input_cli)):
            if len(input_ser[i]) < len(input_cli[i]):
                input_ser[i] = input_ser[i] + [tokenizer.eos_token_id] * (len(input_cli[i]) - len(input_ser[i]))
            elif len(input_ser[i]) > len(input_cli[i]):
                input_cli[i] = input_cli[i] + [tokenizer.eos_token_id] * (len(input_ser[i]) - len(input_cli[i]))
        input_ser = tokenizer.batch_decode(input_ser)
        input_cli = tokenizer.batch_decode(input_cli)
        if cur_round==1:
            ser_sft_hidden_states = batch_encode(cli_model,25,input_ser,LoRARequest("29500",1,model['ref_model_path']))
            cli_sft_hidden_states = batch_encode(cli_model,25,input_cli,LoRARequest("29500",1,model['ref_model_path']))
            ser_ref_hidden_states = batch_encode(cli_model_base,25,input_ser)
            cli_ref_hidden_states = batch_encode(cli_model_base,25,input_cli)
        elif cur_round>1:
            ser_sft_hidden_states = batch_encode(cli_model,25,input_ser,LoRARequest("29500",1,model['sft_model_path']))
            cli_sft_hidden_states = batch_encode(cli_model,25,input_cli,LoRARequest("29500",1,model['sft_model_path']))
            ser_ref_hidden_states = batch_encode(cli_model,25,input_ser,LoRARequest("29500",1,model['ref_model_path']))
            cli_ref_hidden_states = batch_encode(cli_model,25,input_cli,LoRARequest("29500",1,model['ref_model_path']))
        torch.save([ser_sft_hidden_states,cli_sft_hidden_states,ser_ref_hidden_states,cli_ref_hidden_states],para.client_model[i_client]['hs_path'])
        del cli_model
        if cur_round==1:
            del cli_model_base
        torch.cuda.empty_cache()
    

if __name__=="__main__":
    cot_generate(3)
    # hs_generate(3)
    