import parameter as para
import os
from concurrent.futures import ThreadPoolExecutor,as_completed
import torch
from vllm import LLM,SamplingParams
from eval import eval_model
import time
import utils
from tqdm import tqdm
from vllm.lora.request import LoRARequest
import pickle
import random
import json

para.write_log_info(f"----------------------------------\n")
para.write_log_info("FedMKT start\n")
para.write_log_info(f"time : {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())}\n")
para.write_log_info(f"task : {para.task}\n")
para.write_log_info(f"server : {para.server_model['name']}\n")
para.write_log_info(f"client : ")
for c in para.client_model:
    para.write_log_info(f"{c['name']}, ")
para.write_log_info(f"\n")
def finetune(model_args,data_path,cur_round):
    os.system(f"CUDA_VISIBLE_DEVICES={model_args['ft_device']} sh ./finetune.sh "+\
                            f"{model_args['ft_port']} "+\
                            f"{data_path} "+\
                            f"{model_args['base_model_path']} "+\
                            f"{model_args['ft_epoch']} "+\
                            f"{model_args['ft_batch']} "+\
                            f"{model_args['ft_lr']} "+\
                            f"{model_args['ds_cz_version']} "+\
                            f"{cur_round}")
    
def generate_client_server(cur_round,is_server):
    sampling_params = SamplingParams(temperature=0, top_p=1, max_tokens=512, stop=para.stop_tokens)
    model=[]
    if is_server:
        os.environ['CUDA_VISIBLE_DEVICES'] = para.server_model['vllm_device']
        if cur_round==0:  #server ref
            if para.server_model['name']=='qwen72b':
                model = LLM(model=para.server_model['base_model_path'], dtype=torch.bfloat16,tensor_parallel_size=len(para.server_model['vllm_device'].split(',')), trust_remote_code=True,gpu_memory_utilization=0.8,max_model_len=10240)
            else:
                model = LLM(model=para.server_model['base_model_path'], dtype=torch.bfloat16,tensor_parallel_size=len(para.server_model['vllm_device'].split(',')), trust_remote_code=True)
        elif cur_round>0:  #server sft
            if para.server_model['name']=='qwen72b':
                model = LLM(model=para.server_model['base_model_path'], dtype=torch.bfloat16,tensor_parallel_size=len(para.server_model['vllm_device'].split(',')), trust_remote_code=True, enable_lora=True,max_lora_rank=para.server_model['ft_lora_r'],gpu_memory_utilization=0.8,max_model_len=10240)
            else:
                model = LLM(model=para.server_model['base_model_path'], dtype=torch.bfloat16,tensor_parallel_size=len(para.server_model['vllm_device'].split(',')), trust_remote_code=True, enable_lora=True,max_lora_rank=para.server_model['ft_lora_r'])
    else:
        for c_m in para.client_model:
            os.environ['CUDA_VISIBLE_DEVICES'] = c_m['vllm_device']
            model.append(LLM(model=c_m['base_model_path'],dtype=torch.bfloat16,tensor_parallel_size=len(c_m['vllm_device'].split(',')), trust_remote_code=True, enable_lora=True,max_lora_rank=c_m['ft_lora_r']))
    questions, _ = utils.BatchDatasetLoader(para.public_data_path, -1)[0]
    if para.is_zero_shot:
        tmp = "You are supposed to give an answer to a given problem."
    else:
        tmp ="You are supposed to give an answer to a given problem.\n\n\nProblem:\n{qestion}\nSolution:\n{answer}\n"
        tmp=tmp.format_map(para.few_shot)
    prefix = "\nProblem:\n{qestion}\nSolution:\n"
    input_strs=[tmp+prefix.format(qestion=q) for q in questions]
    outputs = []
    if is_server:
        if cur_round==0:
            outputs.append(model.generate(input_strs, sampling_params))
        elif cur_round>0:
            outputs.append(model.generate(input_strs, sampling_params, lora_request=LoRARequest("29500",1,para.server_model['sft_model_path'])))
    else:
        if cur_round==0:
            with ThreadPoolExecutor(max_workers=len(para.client_model)+1) as executor:
                res=[]
                for i,c_m in enumerate(para.client_model):
                    res.append(executor.submit(model[i].generate, input_strs, sampling_params, lora_request=LoRARequest("2950"+str(i),1,c_m['ref_model_path'])))
                for ress in tqdm(as_completed(res)):
                    outputs.append(ress.result())
        elif cur_round>0: # for train_step_1
            with ThreadPoolExecutor(max_workers=len(para.client_model)+1) as executor:
                res=[]
                for i,c_m in enumerate(para.client_model):
                    res.append(executor.submit(model[i].generate, input_strs, sampling_params, lora_request=LoRARequest("2950"+str(i),1,c_m['sft_model_path'])))
                for ress in tqdm(as_completed(res)):
                    outputs.append(ress.result())
    generations = []
    for output in outputs:
        generation=[]
        for i,output in enumerate(output):
            generation.append({'qestion':output.prompt,'answer':output.outputs[0].text,'id':i})
        generations.append(generation)
    del model
    torch.cuda.empty_cache()
    return generations
    
para.rounds=2
for r in range(para.rounds+1):
    start_time = time.time()
    para.write_log_info(f"[round : {r}]\n")
    para.write_log_info(f"client finetune start\n")
    if r==0:
        with ThreadPoolExecutor(max_workers=len(para.client_model)) as executor:
            [executor.submit(finetune,c_m,para.client_model[i_c_m]['ft_data_path'],0) for i_c_m,c_m in enumerate(para.client_model)]
    else:
        with ThreadPoolExecutor(max_workers=len(para.client_model)) as executor:
            [executor.submit(finetune,c_m,para.client_model[i_c_m]['cot_path'],r) for i_c_m,c_m in enumerate(para.client_model)]
    para.write_log_info(f"client finetune end\n")

    para.write_log_info(f"client eval start\n")
    llms=[]
    for i_c_m,c_m in enumerate(para.client_model):
        os.environ['CUDA_VISIBLE_DEVICES'] = c_m['vllm_device']
        llms.append(LLM(model=c_m['base_model_path'], tensor_parallel_size=len(c_m['vllm_device'].split(',')), dtype=torch.bfloat16, max_num_seqs=256,
                trust_remote_code=True, enable_lora=True,max_lora_rank=16, gpu_memory_utilization=0.8))
    with ThreadPoolExecutor(max_workers=len(para.client_model)+1) as executor:
        if r==0:
            results=[executor.submit(eval_model,c_m['name'],llms[i_c_m],c_m['eval_data_path'],c_m['ref_model_path']) for i_c_m,c_m in enumerate(para.client_model)]
        else:
            results=[executor.submit(eval_model,c_m['name'],llms[i_c_m],c_m['eval_data_path'],c_m['sft_model_path']) for i_c_m,c_m in enumerate(para.client_model)]
        for res in as_completed(results):
            model_name,score = res.result()
            para.write_log_info(f"{model_name}; result:{score}\n")
    para.write_log_info(f"client eval end\n")
    del llms
    torch.cuda.empty_cache()
    if r==para.rounds:
        break
    
    para.write_log_info(f"client generate start\n")
    client_cot=generate_client_server(r,False)
    cat_client_cot=[]
    for d in range(len(client_cot[0])):
        cat_client_cot.append(random.choice([cc[d] for cc in client_cot]))
    c_cost=len(pickle.dumps(cat_client_cot))
    with open(para.server_model['cot_path'],'w',encoding='utf-8') as f:
        json.dump(cat_client_cot,f,ensure_ascii=False,indent=2)
    para.write_log_info(f"client generate start\n")
    
    para.write_log_info(f"server finetune start\n")
    finetune(para.server_model,para.server_model['cot_path'],r)
    para.write_log_info(f"server finetune end\n")
    
    para.write_log_info(f"server eval start\n")
    os.environ['CUDA_VISIBLE_DEVICES'] = para.server_model['vllm_device']
    if para.server_model['name']=='qwen72b':
        ser_llm=LLM(model=para.server_model['base_model_path'], tensor_parallel_size=torch.cuda.device_count(), dtype=torch.bfloat16, max_num_seqs=256,
                trust_remote_code=True, enable_lora=True,max_lora_rank=16,gpu_memory_utilization=0.8,max_model_len=10240)
    else:
        ser_llm=LLM(model=para.server_model['base_model_path'], tensor_parallel_size=torch.cuda.device_count(), dtype=torch.bfloat16, max_num_seqs=256,
                trust_remote_code=True, enable_lora=True,max_lora_rank=16)
    results=eval_model(para.server_model['name'],ser_llm,para.server_model['eval_data_path'],para.server_model['sft_model_path'])
    para.write_log_info(f"{results[0]}; result:{results[1]}\n")
    para.write_log_info(f"server eval end\n")
    del ser_llm
    torch.cuda.empty_cache()
    
    para.write_log_info(f"server generate start\n")
    server_cot=generate_client_server(r,True)
    c_cost+=len(pickle.dumps(server_cot))
    for c_m in para.client_model:
        with open(c_m['cot_path'],'w',encoding='utf-8') as f:
            json.dump(server_cot[0],f,ensure_ascii=False,indent=2)
    para.write_log_info(f"communication cost : {c_cost/1024**2} MB\n")
    para.write_log_info(f"server generate end\n")
    end_time = time.time()
    para.write_log_info(f"time : {end_time - start_time}s\n")

para.write_log_info("FedMKT end\n")
para.write_log_info(f"----------------------------------\n")
