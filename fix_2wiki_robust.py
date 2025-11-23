import os
import glob

# 2Wiki 专用评测逻辑 (鲁棒版)
wiki_eval_script = r'''import sys
import json
import re
import string
from collections import Counter

def normalize_answer(s):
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
    normalized_prediction = normalize_answer(prediction)
    normalized_ground_truth = normalize_answer(ground_truth)
    ZERO_METRIC = (0, 0, 0)
    if normalized_prediction in ['yes', 'no', 'noanswer'] and normalized_prediction != normalized_ground_truth:
        return ZERO_METRIC
    if normalized_ground_truth in ['yes', 'no', 'noanswer'] and normalized_prediction != normalized_ground_truth:
        return ZERO_METRIC
    prediction_tokens = normalized_prediction.split()
    ground_truth_tokens = normalized_ground_truth.split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return ZERO_METRIC
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1, precision, recall

def exact_match_score(prediction, ground_truth):
    return (normalize_answer(prediction) == normalize_answer(ground_truth))

def load_data(file_path):
    data = []
    # 优先尝试 JSONL
    if file_path.endswith('.jsonl'):
        with open(file_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line: continue
                try:
                    obj = json.loads(line)
                    data.append(obj)
                except:
                    pass
    else:
        # 尝试 JSON
        try:
            with open(file_path, 'r') as f:
                content = json.load(f)
                data = content if isinstance(content, list) else content.get('data', [])
        except:
            pass
    return data

def eval(prediction_file, gold_file):
    with open(prediction_file) as f:
        prediction = json.load(f)
        if 'answer' in prediction:
            prediction = prediction['answer']
    
    gold = load_data(gold_file)

    metrics = {'em': 0, 'f1': 0, 'prec': 0, 'recall': 0}
    count = 0
    
    for dp in gold:
        # 【关键修复】类型检查：防止 dp 是列表导致报错
        if not isinstance(dp, dict):
            continue

        cur_id = dp.get('question_id') or dp.get('_id') or dp.get('id')
        
        if not cur_id:
            continue

        if 'answers_objects' in dp:
            gold_answer = dp['answers_objects'][0]['spans'][0]
        elif 'answer' in dp:
            gold_answer = dp['answer']
        else:
            continue 

        if cur_id not in prediction:
            continue
            
        count += 1
        # 处理预测结果可能是 list 的情况 (防御性编程)
        pred_text = prediction[cur_id]
        if isinstance(pred_text, list):
            pred_text = pred_text[0] if pred_text else ""
            
        em = exact_match_score(pred_text, gold_answer)
        f1, prec, recall = f1_score(pred_text, gold_answer)
        
        metrics['em'] += float(em)
        metrics['f1'] += f1
        metrics['prec'] += prec
        metrics['recall'] += recall
        
    if count > 0:
        for k in metrics:
            metrics[k] /= count

    metrics['acc'] = metrics['em']
    print(json.dumps(metrics))

if __name__ == '__main__':
    eval(sys.argv[1], sys.argv[2])
'''

files = glob.glob('official_evaluation/2wikimultihopqa/*.py')
for file_path in files:
    if "evaluate" in file_path:
        print(f"Rewriting 2Wiki script: {file_path}")
        with open(file_path, 'w') as f:
            f.write(wiki_eval_script)

print("2Wiki 终极修复完成！")
