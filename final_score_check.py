import json
import os
import re
import string
from collections import Counter

def normalize_answer(s):
    """标准答案标准化函数"""
    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)
    def white_space_fix(text):
        return ' '.join(text.split())
    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)
    def lower(text):
        return text.lower()
    return white_space_fix(remove_articles(remove_punc(lower(s))))

def f1_score(prediction, ground_truth):
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0: return 0
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    return (2 * precision * recall) / (precision + recall)

def exact_match_score(prediction, ground_truth):
    return (normalize_answer(prediction) == normalize_answer(ground_truth))

def evaluate_dataset(name, gt_path, pred_path):
    print(f"--- Evaluating {name} ---")
    
    # 1. 读取预测 (字典格式 {id: answer})
    if not os.path.exists(pred_path):
        print(f"Prediction file not found: {pred_path}")
        return
        
    with open(pred_path, 'r') as f:
        preds = json.load(f)
        # 处理可能的嵌套 {"answer": {...}}
        if "answer" in preds and isinstance(preds["answer"], dict):
            preds = preds["answer"]

    # 2. 读取真值 (JSONL格式)
    ground_truths = []
    with open(gt_path, 'r') as f:
        for line in f:
            ground_truths.append(json.loads(line))

    # 3. 计算分数
    f1_total = 0
    em_total = 0
    count = 0
    
    for gt in ground_truths:
        uid = gt.get("question_id") or gt.get("_id") or gt.get("id")
        
        # 提取标准答案
        if "answers_objects" in gt:
            gold = gt["answers_objects"][0]["spans"][0]
        elif "answer" in gt:
            gold = gt["answer"]
        else:
            continue
            
        if uid not in preds:
            continue
            
        count += 1
        pred = preds[uid]
        
        # 处理 list 类型的预测
        if isinstance(pred, list): pred = pred[0]
        
        f1_total += f1_score(pred, gold)
        em_total += exact_match_score(pred, gold)

    if count == 0:
        print("No matching IDs found!")
        return

    f1 = 100.0 * f1_total / count
    em = 100.0 * em_total / count
    print(f"Count: {count}")
    print(f"EM: {em:.2f}")
    print(f"F1: {f1:.2f}")
    print(f"-----------------------")

# 你的路径配置
base_pred = "./predictions/classifier/t5-large/flan_t5_xl/epoch/20/2025_11_23/15_30_42"

# 2WikiMultiHopQA
evaluate_dataset(
    "2WikiMultiHopQA", 
    "processed_data/2wikimultihopqa/test_subsampled.jsonl",
    os.path.join(base_pred, "2wikimultihopqa/2wikimultihopqa.json")
)

# MuSiQue (顺便把 EM 算出来)
evaluate_dataset(
    "MuSiQue", 
    "processed_data/musique/test_subsampled.jsonl",
    os.path.join(base_pred, "musique/musique.json")
)
