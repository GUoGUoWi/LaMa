import os
import parameter as para
import time

def train():
    if not os.path.exists(para.temp_dir): os.makedirs(para.temp_dir)
    para.write_log_info(f"----------------------------------\n")
    para.write_log_info(f"time : {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())}\n")
    para.write_log_info(f"task : {para.task}\n")
    para.write_log_info(f"server : {para.server_model['name']}\n")
    para.write_log_info(f"client : ")
    for c in para.client_model:
        para.write_log_info(f"{c['name']}, ")
    para.write_log_info(f"\n")
    for r in range(para.rounds):
        start_time = time.time()
        para.write_log_info(f"[round : {r}]\n")
        if r>1:
            para.write_log_info(f"---culculate loss---\n")
            os.system(f"python train_step_1.py --round {r}")
            para.write_log_info(f"---finetune---\n")
            os.system(f"python train_step_2.py --round {r}")         
        elif r==1:
            para.write_log_info(f"---culculate loss---\n")
            os.system(f"python utils.py")
            para.write_log_info(f"---finetune---\n")
            os.system(f"python train_step_2.py --round {r}")
        else:
            para.write_log_info(f"---finetune---\n")
            os.system(f"python train_step_2.py --round {r}")
        end_time = time.time()
        para.write_log_info(f"time : {end_time - start_time}s\n")
    para.write_log_info(f"----------------------------------\n")
if __name__=="__main__":
    train()