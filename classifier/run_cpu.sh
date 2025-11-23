#!/bin/bash
DATE=$(date +%Y_%m_%d)/$(date +%H_%M_%S)
MODEL=/root/autodl-tmp/models/t5-large
LLM_NAME=flan_t5_xl
DATASET_NAME=musique_hotpot_wiki2_nq_tqa_sqd

# 强制不看显卡，使用 CPU
export CUDA_VISIBLE_DEVICES=""

for EPOCH in 20
do
    echo "Start CPU Training for Epoch ${EPOCH}..."
    
    TRAIN_OUTPUT_DIR=./outputs/${DATASET_NAME}/model/t5-large/${LLM_NAME}/epoch/${EPOCH}/${DATE}
    mkdir -p ${TRAIN_OUTPUT_DIR}

    # 注意：我去掉了 --fp16 等不支持的参数
    # 加了一个 --no_cuda 参数 (如果有的话，没有也不影响，因为上面屏蔽了显卡)
    python run_classifier.py \
        --model_name_or_path ${MODEL} \
        --train_file ./data/musique_hotpot_wiki2_nq_tqa_sqd/${LLM_NAME}/binary_silver/train.json \
        --question_column question \
        --answer_column answer \
        --learning_rate 3e-5 \
        --max_seq_length 128 \
        --doc_stride 128 \
        --per_device_train_batch_size 16 \
        --output_dir ${TRAIN_OUTPUT_DIR} \
        --overwrite_cache \
        --train_column 'train' \
        --do_train \
        --num_train_epochs ${EPOCH}

    echo "Training finished. Starting Validation..."

    VALID_OUTPUT_DIR=./outputs/${DATASET_NAME}/model/t5-large/${LLM_NAME}/epoch/${EPOCH}/${DATE}/valid/
    mkdir -p ${VALID_OUTPUT_DIR}

    python run_classifier.py \
        --model_name_or_path ${TRAIN_OUTPUT_DIR} \
        --validation_file ./data/musique_hotpot_wiki2_nq_tqa_sqd/${LLM_NAME}/silver/valid.json \
        --question_column question \
        --answer_column answer \
        --max_seq_length 128 \
        --doc_stride 128 \
        --per_device_eval_batch_size 16 \
        --output_dir ${VALID_OUTPUT_DIR} \
        --overwrite_cache \
        --val_column 'validation' \
        --do_eval
        
    echo "Validation finished."
done
