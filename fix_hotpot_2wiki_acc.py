import os
import glob

# 包含 'acc' 键名的完美脚本
clean_eval_script = r'''import sys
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

def eval(prediction_file, gold_file):
    with open(prediction_file) as f:
        prediction = json.load(f)
    
    gold = []
    try:
        with open(gold_file) as f:
            content = json.load(f)
            if isinstance(content, list): gold = content
            elif isinstance(content, dict) and 'data' in content: gold = content['data']
    except:
        with open(gold_file) as f:
            for line in f:
                if line.strip(): gold.append(json.loads(line))

    metrics = {'em': 0, 'f1': 0, 'prec': 0, 'recall': 0}
    count = 0
    
    for dp in gold:
        cur_id = dp.get('question_id') or dp.get('_id') or dp.get('id')
        
        if 'answers_objects' in dp:
            gold_answer = dp['answers_objects'][0]['spans'][0]
        elif 'answer' in dp:
            gold_answer = dp['answer']
        else:
            continue 

        if cur_id not in prediction['answer']:
            continue
            
        count += 1
        em = exact_match_score(prediction['answer'][cur_id], gold_answer)
        f1, prec, recall = f1_score(prediction['answer'][cur_id], gold_answer)
        
        metrics['em'] += float(em)
        metrics['f1'] += f1
        metrics['prec'] += prec
        metrics['recall'] += recall
        
    if count > 0:
        for k in metrics:
            metrics[k] /= count

    # 【关键修复】添加 acc 键 (等于 em)
    metrics['acc'] = metrics['em']

    print(json.dumps(metrics))

if __name__ == '__main__':
    eval(sys.argv[1], sys.argv[2])
'''

# 覆盖 HotpotQA 脚本
files = glob.glob('official_evaluation/hotpotqa/*.py')
for file_path in files:
    if "evaluate" in file_path:
        print(f"Overwriting HotpotQA script: {file_path}")
        with open(file_path, 'w') as f:
            f.write(clean_eval_script)

# 覆盖 2WikiMultiHopQA 脚本
files = glob.glob('official_evaluation/2wikimultihopqa/*.py')
for file_path in files:
    if "evaluate" in file_path:
        print(f"Overwriting 2Wiki script: {file_path}")
        with open(file_path, 'w') as f:
            f.write(clean_eval_script)

print("修复完成！")
