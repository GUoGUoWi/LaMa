from turtle import pos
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
import json
import transformers

para.write_log_info(f"----------------------------------\n")
para.write_log_info("WASP start\n")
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

def generate_client_server(cur_round):
    sampling_params = SamplingParams(temperature=0, top_p=1, max_tokens=512, stop=para.stop_tokens)
    model=[]
    for c_m in para.client_model:
        os.environ['CUDA_VISIBLE_DEVICES'] = c_m['vllm_device']
        model.append(LLM(model=c_m['base_model_path'],dtype=torch.bfloat16,tensor_parallel_size=len(c_m['vllm_device'].split(',')), trust_remote_code=True, enable_lora=True,max_lora_rank=c_m['ft_lora_r']))
    os.environ['CUDA_VISIBLE_DEVICES'] = para.server_model['vllm_device']
    if cur_round==0: 
        model.append(LLM(model=para.server_model['base_model_path'], dtype=torch.bfloat16,tensor_parallel_size=len(para.server_model['vllm_device'].split(',')), trust_remote_code=True))
    elif cur_round>0:  
        model.append(LLM(model=para.server_model['base_model_path'], dtype=torch.bfloat16,tensor_parallel_size=len(para.server_model['vllm_device'].split(',')), trust_remote_code=True, enable_lora=True,max_lora_rank=para.server_model['ft_lora_r']))
    questions, _ = utils.BatchDatasetLoader(para.public_data_path, -1)[0]
    if para.is_zero_shot:
        tmp = "You are supposed to give an answer to a given problem."
    else:
        tmp ="You are supposed to give an answer to a given problem.\n\n\nProblem:\n{qestion}\nSolution:\n{answer}\n"
        tmp=tmp.format_map(para.few_shot)
    prefix = "\nProblem:\n{qestion}\nSolution:\n"
    input_strs=[tmp+prefix.format(qestion=q) for q in questions]
    outputs = []
    if cur_round==0:
        with ThreadPoolExecutor(max_workers=len(para.client_model)+1) as executor:
            res=[]
            for i,c_m in enumerate(para.client_model):
                res.append(executor.submit(model[i].generate, input_strs, sampling_params, lora_request=LoRARequest("2950"+str(i),1,c_m['ref_model_path'])))
            res.append(executor.submit(model[-1].generate, input_strs, sampling_params))
            for ress in tqdm(as_completed(res)):
                outputs.append(ress.result())
    elif cur_round>0: 
        with ThreadPoolExecutor(max_workers=len(para.client_model)+1) as executor:
            res=[]
            for i,c_m in enumerate(para.client_model):
                res.append(executor.submit(model[i].generate, input_strs, sampling_params, lora_request=LoRARequest("2950"+str(i),1,c_m['sft_model_path'])))
            res.append(executor.submit(model[-1].generate, input_strs, sampling_params, lora_request=LoRARequest("2950",1,para.server_model['sft_model_path'])))
            for ress in tqdm(as_completed(res)):
                outputs.append(ress.result())
    del model
    torch.cuda.empty_cache()
    generations = []
    for output in outputs:
        generation=[]
        for i,output in enumerate(output):
            generation.append({'qestion':output.prompt,'answer':output.outputs[0].text,'id':i})
        generations.append(generation)
    torch.save(generations,para.cot_cli_ser)

top_q=250
para.rounds=3
for r in range(para.rounds):
    start_time = time.time()
    para.write_log_info(f"[round : {r}]\n")
    para.write_log_info(f"finetune start\n")
    with ThreadPoolExecutor(max_workers=len(para.client_model)+1) as executor:
        if r==0:
            [executor.submit(finetune,c_m,para.client_model[i_c_m]['ft_data_path'],0) for i_c_m,c_m in enumerate(para.client_model)]
        else:
            [executor.submit(finetune,c_m,para.client_model[i_c_m]['cot_path'],r) for i_c_m,c_m in enumerate(para.client_model)]
        if r>0:
            executor.submit(finetune,para.server_model,para.server_model['cot_path'],0)
    para.write_log_info(f"finetune end\n")

    para.write_log_info(f"eval start\n")
    llms=[]
    for i_c_m,c_m in enumerate(para.client_model):
        os.environ['CUDA_VISIBLE_DEVICES'] = c_m['vllm_device']
        llms.append(LLM(model=c_m['base_model_path'], tensor_parallel_size=len(c_m['vllm_device'].split(',')), dtype=torch.bfloat16, max_num_seqs=256,
                trust_remote_code=True, enable_lora=True,max_lora_rank=16, gpu_memory_utilization=0.8,max_model_len=8192))
    os.environ['CUDA_VISIBLE_DEVICES'] = para.server_model['vllm_device']
    if r>0:
        llms.append(LLM(model=para.server_model['base_model_path'], tensor_parallel_size=len(para.server_model['vllm_device'].split(',')), dtype=torch.bfloat16, max_num_seqs=256,
                        trust_remote_code=True, enable_lora=True,max_lora_rank=16, gpu_memory_utilization=0.8,max_model_len=8192))
    else:
        llms.append(LLM(model=para.server_model['base_model_path'], tensor_parallel_size=len(para.server_model['vllm_device'].split(',')), dtype=torch.bfloat16, max_num_seqs=256,
                        trust_remote_code=True, gpu_memory_utilization=0.8,max_model_len=8192))
    with ThreadPoolExecutor(max_workers=len(para.client_model)+1) as executor:
        if r==0:
            results=[executor.submit(eval_model,c_m['name'],llms[i_c_m],c_m['eval_data_path'],c_m['ref_model_path']) for i_c_m,c_m in enumerate(para.client_model)]
        else:
            results=[executor.submit(eval_model,c_m['name'],llms[i_c_m],c_m['eval_data_path'],c_m['sft_model_path']) for i_c_m,c_m in enumerate(para.client_model)]
        if r>0:
            results.append(executor.submit(eval_model,para.server_model['name'],llms[-1],para.server_model['eval_data_path'],para.server_model['sft_model_path']))
        else:
            results.append(executor.submit(eval_model,para.server_model['name'],llms[-1],para.server_model['eval_data_path']))
        for res in as_completed(results):
            model_name,score = res.result()
            para.write_log_info(f"{model_name}; result:{score}\n")
    para.write_log_info(f"eval end\n")
    del llms
    torch.cuda.empty_cache()
    
    para.write_log_info(f"generate start\n")
    generate_client_server(r)
    client_server_cot=torch.load(para.cot_cli_ser)
    score_cs=[]
    tokenizer_cs=[transformers.AutoTokenizer.from_pretrained(para.client_model[0]['base_model_path'],trust_remote_code=True),
                  transformers.AutoTokenizer.from_pretrained(para.client_model[1]['base_model_path'],trust_remote_code=True),
                  transformers.AutoTokenizer.from_pretrained(para.client_model[2]['base_model_path'],trust_remote_code=True),
                  transformers.AutoTokenizer.from_pretrained(para.server_model['base_model_path'],trust_remote_code=True)]
    len_cs=len(tokenizer_cs)
    len_cot=len(client_server_cot[0])
    idx_cs={k: [i for i in range(len_cs) if i != k] for k in range(len_cs)}
    score_cs=[[] for _ in range(len_cs)]
    for d in tqdm(range(len_cot)):
        cs_cot=[]
        for i_tr,tr in enumerate(tokenizer_cs):
            cs_cot.append(client_server_cot[i_tr][d]['qestion']+client_server_cot[i_tr][d]['answer'])
        for i_cs_key in idx_cs:
            cur_tc_cot=[]
            cur_max_tc_cot=[]
            cur_score_cs=[]
            for i_v in idx_cs:
                cur_tc_cot.append(tokenizer_cs[i_cs_key].encode(cs_cot[i_v]))
                cur_max_tc_cot.append(len(cur_tc_cot[-1]))
            max_tc_cot=max(cur_max_tc_cot)
            for i_v in range(len(cur_tc_cot)):
                cur_tc_cot[i_v]=cur_tc_cot[i_v]+[tokenizer_cs[i_cs_key].eos_token_id]*(max_tc_cot-len(cur_tc_cot[i_v]))
            for i_v in idx_cs[i_cs_key]:
                cur_score_cs.append(torch.cosine_similarity(torch.tensor(cur_tc_cot[i_cs_key]).float(),torch.tensor(cur_tc_cot[i_v]).float(),dim=0))
            score_cs[i_cs_key].append(cur_score_cs)
    for idx_s_cs,value_s_cs in enumerate(score_cs):
        value_s_cs=torch.tensor(value_s_cs).float()
        value_s_cs=torch.cat([value_s_cs[:,i_v] for i_v in range(value_s_cs.shape[-1])],dim=0)
        value_s_cs=(value_s_cs-value_s_cs.min())/(value_s_cs.max()-value_s_cs.min())
        _,pos_s_cs_top_k=torch.topk(value_s_cs,top_q)
        _,neg_s_cs_top_k=torch.topk(-value_s_cs,top_q)
        save_s_cs=[]
        for idx in pos_s_cs_top_k:
            cot_idx=idx.item()
            cot_idx_data=cot_idx%len_cot
            cot_idx_client=cot_idx//len_cot
            save_s_cs.append({'qestion':client_server_cot[cot_idx_client][cot_idx_data]['qestion'],'answer':"this is a positive sample answer\n"+client_server_cot[cot_idx_client][cot_idx_data]['answer'],'id':client_server_cot[cot_idx_client][cot_idx_data]['id']})

        for idx in neg_s_cs_top_k:
            cot_idx=idx.item()
            cot_idx_data=cot_idx%len_cot
            cot_idx_client=cot_idx//len_cot
            save_s_cs.append({'qestion':client_server_cot[cot_idx_client][cot_idx_data]['qestion'],'answer':"this is a negative sample answer\n"+client_server_cot[cot_idx_client][cot_idx_data]['answer'],'id':client_server_cot[cot_idx_client][cot_idx_data]['id']})
        if idx_s_cs==len_cs-1:
            with open(para.server_model['cot_path'],'w',encoding='utf-8') as f:
                json.dump(save_s_cs,f,ensure_ascii=False,indent=2)
        else:
            with open(para.client_model[idx_s_cs]['cot_path'],'w',encoding='utf-8') as f:
                json.dump(save_s_cs,f,ensure_ascii=False,indent=2)
        

    c_cost=len(pickle.dumps(client_server_cot))
    para.write_log_info(f"communication cost : {c_cost/1024**2} MB\n")
    para.write_log_info(f"generate end\n")
    
    end_time = time.time()
    para.write_log_info(f"time : {end_time - start_time} seconds\n")

para.write_log_info("WASP end\n")
para.write_log_info(f"----------------------------------\n")
            
