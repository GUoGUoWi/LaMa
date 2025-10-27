task='choice'
public_data_path=f'/data/data/{task}_public_data_1k.json'
is_zero_shot=True   # False一个结果，True一个结果
beta_value=0.1
alpha_value=0.33
gamma_value=0.33
batch_sample=1   #2,4,8
device='cuda'
max_workers=64
net_p_q_epoch=10
net_p_q_lr=0.0003
rounds=5
score_threshold=0.5
log_file="./log_info.txt"
temp_dir="/data/temp_weight_rxd/"  # 临时权重存储路径

# 消融实验
abl_mpd=False
abl_sw=False
# 服务端config parameter
server_model={'name':'qwen32b'}  # 服务端模型文件名
server_model['ref_lm_head']=f'{temp_dir}lm_head_{server_model["name"]}_ref' #no
server_model['sft_lm_head']=f'{temp_dir}lm_head_{server_model["name"]}_sft' #no
server_model['hs_path']=f'{temp_dir}{server_model["name"]}_hs' #no
server_model['base_model_path']=f'/data/{server_model["name"]}'    # 服务端base模型路径
server_model['sft_model_path']=f'{temp_dir}{server_model["name"]}_sft' #no
server_model['ref_model_path']=f'{temp_dir}{server_model["name"]}_ref' #no
server_model['ref_lora_file']=f'{temp_dir}lora_file_{server_model["name"]}_ref' #no
server_model['sft_lora_file']=f'{temp_dir}lora_file_{server_model["name"]}_sft' #no
server_model['net_p_weights_path']=f'{temp_dir}net_p_weights_{server_model["name"]}' #no
server_model['net_q_weights_path']=f'{temp_dir}net_q_weights_{server_model["name"]}' #no
server_model['vllm_device']='4,5,6,7'     # 推理设备
server_model['base_vllm_device']='0,1,2,3'   #not same as vllm_device
server_model['ft_device']='4,5,6,7'       # 微调设备
server_model['cot_path']=f'{temp_dir}server_cot_{server_model["name"]}.json'
server_model['eval_data_path']=f'/data/data/{task}_test_data_1500.json'   # 评估数据路径 test
server_model['ft_epoch']=1   # 可调轮数
server_model['ft_port']=29500  # no
server_model['ft_batch']=1   # 可调批大小
server_model['ft_lora_r']=16  # no
server_model['ft_lr']=2e-6   # 可调学习率
server_model['ds_cz_version']=3   # 如果单卡放不下，就设置3，放得下就设2

client_model=[{'name':'gemma2b' }, # 客户端模型文件名
              {'name':'qwen32b' }, # 客户端模型文件名
              {'name':'llama8b' }] # 客户端模型文件名

# 客户端config parameter
for i_c_m,c_m in enumerate(client_model):
    c_m['ref_lm_head']=f'{temp_dir}lm_head_{c_m["name"]}_ref' #no
    c_m['sft_lm_head']=f'{temp_dir}lm_head_{c_m["name"]}_sft' #no
    c_m['hs_path']=f'{temp_dir}{c_m["name"]}_hs' #no
    c_m['base_model_path']=f'/data/{c_m["name"]}'   #客户端base模型路径
    c_m['sft_model_path']=f'{temp_dir}{c_m["name"]}_sft' #no
    c_m['ref_model_path']=f'{temp_dir}{c_m["name"]}_ref' #no
    c_m['ref_lora_file']=f'{temp_dir}lora_file_{c_m["name"]}_ref' #no
    c_m['sft_lora_file']=f'{temp_dir}lora_file_{c_m["name"]}_sft' #no
    c_m['net_p_weights_path']=f'{temp_dir}net_p_weights_{c_m["name"]}' #no
    c_m['net_q_weights_path']=f'{temp_dir}net_q_weights_{c_m["name"]}' #no
    c_m['cot_path']=f'{temp_dir}client_cot_{c_m["name"]}.json' #no
    c_m['server_cot_path']=f'{temp_dir}server_cot_{c_m["name"]}.json' #no
    c_m['eval_data_path']=f'/data/data/{task}_test_data_500_{i_c_m+1}.json'   # 评估数据路径 test
    c_m['ft_epoch']=1   # 可调轮数
    c_m['ft_batch']=1   # 可调批大小
    c_m['ft_data_path']=f'/data/data/{task}_train_data_1k_{i_c_m+1}.json'   # 微调数据路径 train
    c_m['ft_lora_r']=16   # no
    c_m['ft_lr']=2e-6   # 可调学习率
    c_m['ft_port']=29501+i_c_m   # no
    c_m['ds_cz_version']=3   # 如果单卡放不下，就设置3，放得下就设2

client_model[0]['vllm_device']='0'   # 推理设备
client_model[0]['base_vllm_device']='5'   # 不与推理设备相同
client_model[0]['ft_device']='0'       # 微调设备
client_model[0]['ft_lr']='9e-7' 
# client_model[0]['ft_batch']='2'
client_model[1]['vllm_device']='1,2'   # 推理设备
client_model[1]['base_vllm_device']='4'   # 不与推理设备相同  
client_model[1]['ft_device']='1,2'       # 微调设备
client_model[1]['ft_lr']='2e-6'  
# client_model[1]['ft_batch']='3'
client_model[2]['vllm_device']='3'   # 推理设备
client_model[2]['base_vllm_device']='5'   # 不与推理设备相同
client_model[2]['ft_device']='3'       # 微调设备
client_model[2]['ft_lr']='2e-6' 
# client_model[2]['ft_batch']='3' 
compute_device='3'   # 计算设备

loss_all_clients_path=f'{temp_dir}loss_all_clients'
loss_all_server_path=f'{temp_dir}loss_all_server'
cot_cli_ser=f'{temp_dir}cot_cli_ser'

# lora_parameter_path='./temp_res/'

_PROMPT_TEMPLATE = {'choice':
    (
        "You are supposed to follow an instruction to generate proper response."
        "### Instruction:\n{qestion}\n\n### Response:"
    ),
    'quail':
    (
        "You are supposed to follow an instruction to generate proper response."
        "### Instruction:\n{qestion}\n\n### Response:"
    )
}
PROMPT_TEMPLATE=_PROMPT_TEMPLATE[task]
_few_shot={
        'blank_fill':
        {'qestion':"Trent caught 180 tadpoles then let 75% of them go. How many did he keep?",
        'answer':"He released 180 x 75% = 135 tadpoles\nHe keeps 180 - 135 = 45 tadpoles\nThe answer is 45"},
        'choice':
        {'qestion':"5020−(502÷100.4)=?\nAnswer Choices: (A) 15 (B) 20 (C) 5015 (D) 25 (E) 35",
        'answer':"Let's think about the multi-choice question.\n=5020−(502/1004×10)\n=5020−5=5015\nThe answer is C",
        'choice':"C"},
        'quail':
        {'qestion':"5020−(502÷100.4)=?\nAnswer Quails: (A) 15 (B) 20 (C) 5015 (D) 25 (E) 35",
        'answer':"Let's think about the multi-quail question.\n=5020−(502/1004×10)\n=5020−5=5015\nThe answer is C",
        'quail':"C"},
        'program':
        {'qestion':"1 / 0.08 is equal to ? Let's write a program.",
        'answer':"n0 = 1.0\nn1 = 0.08\n\nanswer = n0 / n1\nprint(answer)"},
        'ssc':
        {'qestion':"Analyze the sentiment of the following movie review, answer with Positive or Negative\nReview: entirely stale concept.",
        'answer':"Negative"},
        'spc':
        {'qestion':"Determine whether the following two questions ask the same thing, answer with yes or no.\nQuestion1 : How do I divide my time between physics and chemistry for NEET?\nQuestion2 : How do I divide my time between physics, chemistry and biology for NEET?",
        'answer':"No"},
        'nli':
        {'qestion':"Determine whether the given text contains the answer to a question, answering with yes or no.\nQuestion : Who wrote Argonautica?\nSentence : Another poet, Apollonius of Rhodes, attempted to revive the epic for the Hellenistic world with his Argonautica.",
        'answer':"Yes"}
    }
few_shot=_few_shot[task]
triggers = ['The answer is:', 'The answer is', 'the answer is']   
stop_tokens = ["USER:", "ASSISTANT:",  "### Instruction:", "Response:",
                "\n\nProblem", "\nProblem", "Problem:", "<|eot_id|>", "####"]


def write_log_info(text):
    with open(log_file,"a") as f:
        f.write(text)
