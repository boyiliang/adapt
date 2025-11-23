#!/bin/bash
DATE=$(date +%Y_%m_%d)/$(date +%H_%M_%S)

MODEL=/root/autodl-tmp/models/t5-large

LLM_NAME=flan_t5_xl
DATASET_NAME=musique_hotpot_wiki2_nq_tqa_sqd
GPU=0

for EPOCH in 20
do
    echo "Start Training for Epoch ${EPOCH}..."

    # Train
    TRAIN_OUTPUT_DIR=./outputs/${DATASET_NAME}/model/t5-large/${LLM_NAME}/epoch/${EPOCH}/${DATE}
    mkdir -p ${TRAIN_OUTPUT_DIR}

    CUDA_VISIBLE_DEVICES=${GPU} python run_classifier.py \
        --model_name_or_path ${MODEL} \
        --train_file ./data/musique_hotpot_wiki2_nq_tqa_sqd/${LLM_NAME}/binary_silver/train.json \
        --question_column question \
        --answer_column answer \
        --learning_rate 3e-5 \
        --max_seq_length 128 \
        --doc_stride 128 \
        --per_device_train_batch_size 8 \
        --output_dir ${TRAIN_OUTPUT_DIR} \
        --overwrite_cache \
        --train_column 'train' \
        --do_train --fp16 False --bf16 False \
        --num_train_epochs ${EPOCH}

    echo "Training finished. Starting Validation..."

    # Valid
    VALID_OUTPUT_DIR=./outputs/${DATASET_NAME}/model/t5-large/${LLM_NAME}/epoch/${EPOCH}/${DATE}/valid/
    mkdir -p ${VALID_OUTPUT_DIR}

    CUDA_VISIBLE_DEVICES=${GPU} python run_classifier.py \
        --model_name_or_path ${TRAIN_OUTPUT_DIR} \
        --validation_file ./data/musique_hotpot_wiki2_nq_tqa_sqd/${LLM_NAME}/silver/valid.json \
        --question_column question \
        --answer_column answer \
        --max_seq_length 128 \
        --doc_stride 128 \
        --per_device_eval_batch_size 100 \
        --output_dir ${VALID_OUTPUT_DIR} \
        --overwrite_cache \
        --val_column 'validation' \
        --do_eval

    echo "Validation finished."
done