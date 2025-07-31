#!/bin/bash

ds_config=data/ds_config/d3_offload_ori.json
base_model_path=/home/s00929845/base_llm_models
gpu_ids=2,3,4,5

export CUDA_VISIBLE_DEVICES=$gpu_ids

model_name=Qwen2.5-Coder-7B-Instruct
model_nickname=QC7b
model_name_or_path=${base_model_path}/${model_name}
output_dir=ckpt/${model_nickname}-cce_scalar
llamafactory-cli train \
  --template llama2 \
  --deepspeed $ds_config \
  --model_name_or_path $model_name_or_path \
  --stage pt \
  --packing False \
  --do_train \
  --finetuning_type full \
  --dataset MAIN_SCALAR \
  --cutoff_len 8192 \
  --max_samples 100000000000 \
  --overwrite_cache \
  --preprocessing_num_workers 16 \
  --output_dir $output_dir \
  --logging_steps 10 \
  --save_strategy epoch \
  --plot_loss \
  --overwrite_output_dir \
  --save_only_model \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 16 \
  --learning_rate 2.0e-5 \
  --num_train_epochs 2.0 \
  --lr_scheduler_type cosine \
  --warmup_ratio 0.1 \
  --bf16
