#!/bin/bash
# export NCCL_P2P_DISABLE=1
# export NCCL_IB_DISABLE=1
port=${1}
dataset=${2}
model_path=${3}
epoch=${4}
batch=${5}
learn_rate=${6}
ds_cz_version=${7}
round=${8}
GPUS_PER_NODE=$(python -c 'import torch; print(torch.cuda.device_count())')
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-localhost}
torchrun \
--nproc_per_node $GPUS_PER_NODE \
--nnodes $NNODES \
--node_rank $NODE_RANK \
--master_addr $MASTER_ADDR \
--master_port ${port} \
./finetune.py \
--model_name_or_path ${model_path} \
--data_path ${dataset} \
--bf16 True \
--output_dir ./ \
--num_train_epochs ${epoch} \
--per_device_train_batch_size ${batch} \
--gradient_accumulation_steps 8 \
--save_strategy "no" \
--save_steps 10 \
--save_total_limit 1 \
--learning_rate ${learn_rate} \
--weight_decay 0.1 \
--adam_beta2 0.95 \
--warmup_ratio 0.01 \
--lr_scheduler_type "cosine" \
--logging_steps 1 \
--report_to "none" \
--model_max_length 512 \
--gradient_checkpointing False \
--deepspeed ./ds_config_zero${ds_cz_version}.json \
--use_lora True \
--cur_round ${round}