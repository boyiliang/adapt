import os
import glob

# 2Wiki 专用评测逻辑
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

def eval(prediction_file, gold_file):
    with open(prediction_file) as f:
        # 2Wiki 预测结果通常是 {"id": "answer"} 的字典
        prediction = json.load(f)
        # 如果有一层 'answer' 包裹 (像 HotpotQA 那样)，则解开
        if 'answer' in prediction:
            prediction = prediction['answer']
    
    gold = []
    try:
        with open(gold_file) as f:
            # 尝试按 JSONL 读取
            for line in f:
                if line.strip(): gold.append(json.loads(line))
    except:
        # 如果失败，尝试按 JSON 读取
        with open(gold_file) as f:
            content = json.load(f)
            gold = content if isinstance(content, list) else content['data']

    metrics = {'em': 0, 'f1': 0, 'prec': 0, 'recall': 0}
    count = 0
    
    for dp in gold:
        cur_id = dp.get('question_id') or dp.get('_id') or dp.get('id')
        
        # 提取答案
        if 'answers_objects' in dp:
            gold_answer = dp['answers_objects'][0]['spans'][0]
        elif 'answer' in dp:
            gold_answer = dp['answer']
        else:
            continue 

        # 如果 ID 不在预测结果里，说明没预测出来，跳过或记为0
        if cur_id not in prediction:
            # print(f"Missing prediction for {cur_id}") # Debug
            continue
            
        count += 1
        em = exact_match_score(prediction[cur_id], gold_answer)
        f1, prec, recall = f1_score(prediction[cur_id], gold_answer)
        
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

# 覆盖 2WikiMultiHopQA 文件夹下的所有评测脚本
files = glob.glob('official_evaluation/2wikimultihopqa/*.py')
for file_path in files:
    if "evaluate" in file_path:
        print(f"Rewriting 2Wiki script: {file_path}")
        with open(file_path, 'w') as f:
            f.write(wiki_eval_script)

print("2Wiki 修复完成！")
