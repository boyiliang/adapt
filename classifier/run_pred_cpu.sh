#!/bin/bash
# 设置路径
MODEL_PATH="./outputs/musique_hotpot_wiki2_nq_tqa_sqd/model/t5-large/flan_t5_xl/epoch/20/2025_11_23/15_30_42"
DATASET_NAME="musique_hotpot_wiki2_nq_tqa_sqd"
LLM_NAME="flan_t5_xl"
EPOCH="20"
# 使用训练完成的时间戳目录作为输出基础
DATE="2025_11_23/15_30_42" 

# 强制使用 CPU
export CUDA_VISIBLE_DEVICES=""

echo "Start Prediction using model: $MODEL_PATH"

# 预测结果输出目录
PREDICT_OUTPUT_DIR="./outputs/${DATASET_NAME}/model/t5-large/${LLM_NAME}/epoch/${EPOCH}/${DATE}/predict"
mkdir -p ${PREDICT_OUTPUT_DIR}

python run_classifier.py     --model_name_or_path ${MODEL_PATH}     --validation_file ./data/musique_hotpot_wiki2_nq_tqa_sqd/predict.json     --question_column question     --answer_column answer     --max_seq_length 128     --doc_stride 128     --per_device_eval_batch_size 16     --output_dir ${PREDICT_OUTPUT_DIR}     --overwrite_cache     --val_column 'validation'     --do_eval

echo "Prediction Finished!"
