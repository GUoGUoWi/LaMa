import os
import argparse
import json
import torch 
from torch.utils.data import DataLoader
from tqdm import tqdm
import transformers
from concurrent.futures import ThreadPoolExecutor,as_completed
import generate
from utils import yb,Dataset_net_p_q
from sample_scheduler import Residual_Network_exploitation, Residual_Network_exploration,train_net_p,train_net_q
import parameter as para

def train(args):
    loss_all_clients = torch.load(para.loss_all_clients_path)
    loss_all_server = torch.load(para.loss_all_server_path)
    generate.cot_generate(args.round)
    generate.hs_generate(args.round)
    server_cot,client_cot=torch.load(para.cot_cli_ser)
    ser_ref_model_lm_head = transformers.AutoModelForCausalLM.from_pretrained(para.server_model['base_model_path'],cache_dir=None,
                                                                            torch_dtype=torch.bfloat16,use_cache=False,trust_remote_code=True).lm_head.weight.data.t().to(para.device)
    ser_sft_model_lm_head = torch.load(para.server_model['sft_lm_head']).t().to(para.device)
    cur_round_loss_client = {}
    cur_round_loss_server = {}
    sample_server_cot = []
    
    total_MB = 0
    for i_client,model in enumerate(para.client_model): 
        ser_hidden_states = []
        server_loss = []
        server_r_sample = []
        ser_sft_hidden_states,cli_sft_hidden_states,ser_ref_hidden_states,cli_ref_hidden_states=torch.load(para.server_model['hs_path'])[i_client]
        with ThreadPoolExecutor(max_workers=para.max_workers) as executor:
            res=[executor.submit(yb,
                                cli_sft_hidden_states[i],
                                cli_ref_hidden_states[i],
                                ser_sft_hidden_states[i],
                                ser_ref_hidden_states[i],
                                ser_ref_model_lm_head,
                                ser_sft_model_lm_head,) for i in range(ser_sft_hidden_states.shape[0])]
            for ress in tqdm(as_completed(res)):
                a12, loss, r_sample=ress.result()
                ser_hidden_states.append(a12)
                server_loss.append(loss)
                server_r_sample.append(r_sample)
        server_hidden_states = torch.stack(ser_hidden_states,dim=0)
        server_loss = torch.Tensor(server_loss).to(para.device)
        cur_round_loss_server[model['name']] = server_loss
        server_r_sample = torch.Tensor(server_r_sample).to(para.device)
        server_r_batch = []
        for start in range(0, server_loss.shape[0], para.batch_sample):
            if start==0:
                cur_b=torch.sum(torch.exp(server_loss[:para.batch_sample]))
                b_0=cur_b
            elif start + para.batch_sample >= server_loss.shape[0]:
                pad_sample=torch.cat([server_loss[start:],torch.zeros(para.batch_sample-len(server_r_sample[start:]),device=para.device)],dim=0)
                cur_b=torch.sum(torch.exp(pad_sample))
                server_r_batch+=[(pre_b - cur_b) / max(pre_b, cur_b)]*para.batch_sample
                server_r_batch=[(cur_b - b_0) / max(cur_b, b_0)]*para.batch_sample+server_r_batch
            else:
                cur_b=torch.sum(torch.exp(server_loss[start:start+para.batch_sample]))
                server_r_batch+=[(pre_b - cur_b) / max(pre_b, cur_b)]*para.batch_sample
            pre_b=cur_b
        server_r_batch = torch.Tensor(server_r_batch).to(para.device)
        pre_r = torch.sum(torch.exp(loss_all_server[model['name']].to(para.device)))
        cur_r = torch.sum(torch.exp(server_loss))
        server_r_round =torch.Tensor( [(pre_r - cur_r) / max(pre_r, cur_r)]*server_loss.shape[0]).to(para.device)
        model_preference = para.alpha_value * torch.sigmoid(server_r_sample) + para.gamma_value * torch.sigmoid(server_r_batch)  + (1- para.alpha_value - para.gamma_value) * torch.sigmoid(server_r_round)
        train_data = Dataset_net_p_q(server_hidden_states, model_preference)
        train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
        net_p = Residual_Network_exploitation(dim=server_hidden_states.shape[-1]).to(para.device).to(torch.bfloat16)
        net_q = Residual_Network_exploration().to(para.device).to(torch.bfloat16)
        if args.round>2 or i_client>0:
            net_p.load_state_dict(torch.load(para.server_model['net_p_weights_path']))
            net_q.load_state_dict(torch.load(para.server_model['net_q_weights_path']))
        hidden_states = train_net_p(net_p, train_loader, para.net_p_q_epoch, para.net_p_q_lr)
        hidden_states = hidden_states.detach()
        train_data = Dataset_net_p_q(hidden_states, model_preference)
        train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
        _ = train_net_q(net_q, train_loader, para.net_p_q_epoch, para.net_p_q_lr)
        torch.save(net_p.state_dict(), para.server_model['net_p_weights_path'])
        torch.save(net_q.state_dict(), para.server_model['net_q_weights_path'])
        scores = net_q(net_p(server_hidden_states.to(para.device))[1])
        scores = (scores-torch.min(scores))/(torch.max(scores)-torch.min(scores))
        for i,score in enumerate(scores):
            if score>para.score_threshold:
                client_cot[i_client][i]['score'] = score.item()
                sample_server_cot.append(client_cot[i_client][i])  

        cli_hidden_states = []
        client_loss = []
        client_r_sample = []
        ser_sft_hidden_states,cli_sft_hidden_states,ser_ref_hidden_states,cli_ref_hidden_states=torch.load(model['hs_path'])
        cli_ref_model_lm_head = torch.load(model['ref_lm_head']).t().to(para.device)
        cli_sft_model_lm_head = torch.load(model['sft_lm_head']).t().to(para.device)
        with ThreadPoolExecutor(max_workers=para.max_workers) as executor:
            res=[executor.submit(yb,
                                 ser_sft_hidden_states[i],
                                 ser_ref_hidden_states[i],
                                 cli_sft_hidden_states[i],
                                 cli_ref_hidden_states[i],
                                 cli_sft_model_lm_head,
                                 cli_ref_model_lm_head,) for i in range(cli_sft_hidden_states.shape[0])]
            for ress in tqdm(as_completed(res)):
                hs, loss, r_sample=ress.result()
                cli_hidden_states.append(hs)
                client_loss.append(loss)
                client_r_sample.append(r_sample)
        client_hidden_states = torch.stack(cli_hidden_states,dim=0)
        client_loss = torch.Tensor(client_loss).to(para.device)
        cur_round_loss_client[model['name']] = client_loss
        client_r_sample = torch.Tensor(client_r_sample).to(para.device)
        client_r_batch = []        
        for start in range(0, client_loss.shape[0], para.batch_sample):
            if start==0:
                cur_b=torch.sum(torch.exp(client_loss[:para.batch_sample]))
                b_0=cur_b
            elif start + para.batch_sample >= client_loss.shape[0]:
                pad_sample=torch.cat([client_loss[start:],torch.zeros(para.batch_sample-len(client_r_sample[start:]),device=para.device)],dim=0)
                cur_b=torch.sum(torch.exp(pad_sample))
                client_r_batch+=[(pre_b - cur_b) / max(pre_b, cur_b)]*para.batch_sample
                client_r_batch=[(cur_b - b_0) / max(cur_b, b_0)]*para.batch_sample+client_r_batch
            else:
                cur_b=torch.sum(torch.exp(client_loss[start:start+para.batch_sample]))
                client_r_batch+=[(pre_b - cur_b) / max(pre_b, cur_b)]*para.batch_sample
            pre_b=cur_b
        client_r_batch = torch.Tensor(client_r_batch).to(para.device)   
        pre_r = torch.sum(torch.exp(loss_all_clients[model['name']].to(para.device)))
        cur_r = torch.sum(torch.exp(client_loss))
        client_r_round = torch.Tensor( [(pre_r - cur_r) / max(pre_r, cur_r)]*client_loss.shape[0]).to(para.device)   
        model_preference = para.alpha_value * torch.sigmoid(client_r_sample) + para.gamma_value * torch.sigmoid(client_r_batch) + (1- para.alpha_value - para.gamma_value) * torch.sigmoid(client_r_round)          
        train_data = Dataset_net_p_q(client_hidden_states, model_preference)
        train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
        net_p = Residual_Network_exploitation(dim=client_hidden_states.shape[-1]).to(para.device).to(torch.bfloat16)
        net_q = Residual_Network_exploration().to(para.device).to(torch.bfloat16)
        if args.round>2:
            net_p.load_state_dict(torch.load(model['net_p_weights_path']))
            net_q.load_state_dict(torch.load(model['net_q_weights_path']))
        hidden_states = train_net_p(net_p, train_loader, para.net_p_q_epoch, para.net_p_q_lr).detach()
        train_data = Dataset_net_p_q(hidden_states, model_preference)
        train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
        _ = train_net_q(net_q, train_loader, para.net_p_q_epoch, para.net_p_q_lr)
        torch.save(net_p.state_dict(), model['net_p_weights_path'])
        torch.save(net_q.state_dict(), model['net_q_weights_path'])    
        scores = net_q(net_p(client_hidden_states.to(para.device))[1]).squeeze()
        scores = (scores-torch.min(scores))/(torch.max(scores)-torch.min(scores))
        sample_client_cot = []
        for i,score in enumerate(scores):
            if score>para.score_threshold:
                if para.abl_sw:
                    server_cot[i]['score'] = 1
                else:
                    server_cot[i]['score'] = score.item()
                sample_client_cot.append(server_cot[i])
        with open(model['cot_path'], 'w') as f:
            json.dump(sample_client_cot, f, indent=4)
    with open(para.server_model['cot_path'], 'w') as f:
        json.dump(sample_server_cot, f, indent=4)  
    torch.save(cur_round_loss_client,para.loss_all_clients_path)
    torch.save(cur_round_loss_server,para.loss_all_server_path)

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--round", type=int, default=0)
    args = parser.parse_args()
    train(args)
