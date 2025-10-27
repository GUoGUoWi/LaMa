import parameter as para
import os
from concurrent.futures import ThreadPoolExecutor,as_completed
import generate
import torch
from vllm import LLM
from eval import eval_model
import time
import pickle
import random
import json
para.write_log_info(f"----------------------------------\n")
para.write_log_info("FedKD started\n")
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

para.write_log_info(f"client finetune start\n")
with ThreadPoolExecutor(max_workers=len(para.client_model)) as executor:
    [executor.submit(finetune,c_m,para.client_model[i_c_m]['ft_data_path'],0) for i_c_m,c_m in enumerate(para.client_model)]
para.write_log_info(f"client finetune end\n")

para.write_log_info(f"base eval start\n")
llms=[]
for i_c_m,c_m in enumerate(para.client_model):
    os.environ['CUDA_VISIBLE_DEVICES'] = c_m['vllm_device']
    llms.append(LLM(model=c_m['base_model_path'], tensor_parallel_size=torch.cuda.device_count(), dtype=torch.bfloat16, max_num_seqs=256,
            trust_remote_code=True, enable_lora=True,max_lora_rank=16, gpu_memory_utilization=0.8))
os.environ['CUDA_VISIBLE_DEVICES'] = para.server_model['vllm_device']
llms.append(LLM(model=para.server_model['base_model_path'], tensor_parallel_size=torch.cuda.device_count(), dtype=torch.bfloat16, max_num_seqs=256,
            trust_remote_code=True,))
with ThreadPoolExecutor(max_workers=len(para.client_model)+1) as executor:
    results=[executor.submit(eval_model,c_m['name'],llms[i_c_m],c_m['eval_data_path'],c_m['ref_model_path']) for i_c_m,c_m in enumerate(para.client_model)]
    results.append(executor.submit(eval_model,para.server_model['name'],llms[-1],para.server_model['eval_data_path']))
    for res in as_completed(results):
        model_name,score = res.result()
        para.write_log_info(f"{model_name}; result:{score}\n")
para.write_log_info(f"base eval end\n")
del llms
torch.cuda.empty_cache()

start_time=time.time()

para.write_log_info(f"cot generate start\n")
generate.cot_generate(0)
para.write_log_info(f"cot generate end\n")

server_cot,client_cot=torch.load(para.cot_cli_ser)
cat_client_cot=[]
for d in range(len(server_cot)):
    cat_client_cot.append(random.choice([server_cot[d]]+[cc[d] for cc in client_cot]))
c_cost=len(pickle.dumps(cat_client_cot))+len(pickle.dumps(server_cot))*3
para.write_log_info(f"communication cost : {c_cost/1024**2} MB\n")
with open(para.server_model['cot_path'],'w',encoding='utf-8') as f:
    json.dump(cat_client_cot,f,ensure_ascii=False,indent=2)
for c_m in para.client_model:
    with open(c_m['cot_path'],'w',encoding='utf-8') as f:
        json.dump(server_cot,f,ensure_ascii=False,indent=2)
del cat_client_cot,server_cot
torch.cuda.empty_cache()

para.write_log_info(f"server&client finetune start\n")
with ThreadPoolExecutor(max_workers=len(para.client_model)+1) as executor:
    executor.submit(finetune,para.server_model,para.server_model['cot_path'],0)
    [executor.submit(finetune,c_m,c_m['cot_path'],1) for c_m in para.client_model]
para.write_log_info(f"server&client finetune end\n")

para.write_log_info(f"sft eval start\n")
llms=[]
for i_c_m,c_m in enumerate(para.client_model):
    os.environ['CUDA_VISIBLE_DEVICES'] = c_m['vllm_device']
    llms.append(LLM(model=c_m['base_model_path'], tensor_parallel_size=torch.cuda.device_count(), dtype=torch.bfloat16, max_num_seqs=256,
            trust_remote_code=True, enable_lora=True,max_lora_rank=16, gpu_memory_utilization=0.8))
os.environ['CUDA_VISIBLE_DEVICES'] = para.server_model['vllm_device']
llms.append(LLM(model=para.server_model['base_model_path'], tensor_parallel_size=torch.cuda.device_count(), dtype=torch.bfloat16, max_num_seqs=256,
            trust_remote_code=True, enable_lora=True,max_lora_rank=16, gpu_memory_utilization=0.8))
with ThreadPoolExecutor(max_workers=len(para.client_model)+1) as executor:
    results=[executor.submit(eval_model,c_m['name'],llms[i_c_m],c_m['eval_data_path'],c_m['sft_model_path']) for i_c_m,c_m in enumerate(para.client_model)]
    results.append(executor.submit(eval_model,para.server_model['name'],llms[-1],para.server_model['eval_data_path'],para.server_model['sft_model_path']))
    for res in as_completed(results):
        model_name,score = res.result()
        para.write_log_info(f"{model_name}; result:{score}\n")
del llms
torch.cuda.empty_cache()
para.write_log_info(f"sft eval end\n")

end_time=time.time()
para.write_log_info(f"total time : {end_time-start_time} s\n")
para.write_log_info(f"FedKD end\n")
para.write_log_info(f"----------------------------------\n")