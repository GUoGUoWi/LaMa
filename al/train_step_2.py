import os
import parameter as para
from concurrent.futures import ThreadPoolExecutor,as_completed
from eval import eval_model
import argparse
from vllm import LLM
import torch
import generate
import json
import random
def train(model_args,data_path,cur_round):
    os.system(f"CUDA_VISIBLE_DEVICES={model_args['ft_device']} sh ./finetune.sh "+\
                            f"{model_args['ft_port']} "+\
                            f"{data_path} "+\
                            f"{model_args['base_model_path']} "+\
                            f"{model_args['ft_epoch']} "+\
                            f"{model_args['ft_batch']} "+\
                            f"{model_args['ft_lr']} "+\
                            f"{model_args['ds_cz_version']} "+\
                            f"{cur_round}")
    
if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--round", type=int, default=0)
    args = parser.parse_args()
    
    with ThreadPoolExecutor(max_workers=len(para.client_model)+1) as executor:
        if args.round>1:
            executor.submit(train,para.server_model,para.server_model['cot_path'],args.round)
        
        for c_m in para.client_model:
            if args.round>1:
                executor.submit(train,c_m,c_m['cot_path'],args.round)
            else:
                executor.submit(train,c_m,c_m['ft_data_path'],args.round)
    
    if args.round<=1:
        generate.cot_generate(args.round)
        server_cot,client_cot=torch.load(para.cot_cli_ser)
        cat_client_cot=[]
        for d in range(len(server_cot)):
            cat_client_cot.append(random.choice([server_cot[d]]+[cc[d] for cc in client_cot]))
        with open(para.server_model['cot_path'], 'w') as f:
            json.dump(cat_client_cot, f, indent=4)
        train(para.server_model,para.server_model['cot_path'],args.round)
    llms=[]
    for i_c_m,c_m in enumerate(para.client_model):
        os.environ['CUDA_VISIBLE_DEVICES'] = c_m['vllm_device']
        llms.append(LLM(model=c_m['base_model_path'], tensor_parallel_size=len(c_m['vllm_device'].split(',')), dtype=torch.bfloat16, max_num_seqs=256,
                trust_remote_code=True, enable_lora=True,max_lora_rank=16,max_model_len=8192))
    os.environ['CUDA_VISIBLE_DEVICES'] = para.server_model['vllm_device']
    if para.server_model['name']=='qwen72b':
        llms.append(LLM(model=para.server_model['base_model_path'], tensor_parallel_size=len(para.server_model['vllm_device'].split(',')), dtype=torch.bfloat16, max_num_seqs=256,
                trust_remote_code=True, enable_lora=True,max_lora_rank=16, gpu_memory_utilization=0.8,max_model_len=8192))
    else:
        llms.append(LLM(model=para.server_model['base_model_path'], tensor_parallel_size=len(para.server_model['vllm_device'].split(',')), dtype=torch.bfloat16, max_num_seqs=256,
                    trust_remote_code=True, enable_lora=True,max_lora_rank=16,max_model_len=8192))
    with ThreadPoolExecutor(max_workers=len(para.client_model)) as executor:
        if args.round>0:
            result=[executor.submit(eval_model,para.client_model[i_c_m]['name'],llms[i_c_m],para.client_model[i_c_m]['eval_data_path'],para.client_model[i_c_m]['sft_model_path']) for i_c_m in range(len(para.client_model))]
        else:
            result=[executor.submit(eval_model,para.client_model[i_c_m]['name'],llms[i_c_m],para.client_model[i_c_m]['eval_data_path'],para.client_model[i_c_m]['ref_model_path']) for i_c_m in range(len(para.client_model))]
        result.append(executor.submit(eval_model,para.server_model['name'],llms[-1],para.server_model['eval_data_path'],para.server_model['sft_model_path']))
        #这里注意 finetune.py保存的时候server在round 0也是sft
        for res in as_completed(result):
            model_name,score = res.result()
            para.write_log_info(f"{model_name}; result:{score}\n")
    
    del llms
    torch.cuda.empty_cache()
    
    # if args.round==0:
    #     generate.cot_generate(0)