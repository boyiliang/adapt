import json
import os

print('\n' + '='*55)
print('            Adaptive-RAG 复现成绩单            ')
print('='*55)
print("{:<20} | {:<8} | {:<8} | {:<8}".format('Dataset', 'EM', 'F1', 'Acc'))
print('-'*55)

base_path = './predictions/classifier/t5-large/flan_t5_xl/epoch/20/2025_11_23/15_30_42'
datasets = ['nq', 'trivia', 'squad', 'musique', 'hotpotqa', '2wikimultihopqa']

for ds in datasets:
    file_path = os.path.join(base_path, ds, 'eval_metic_result_acc.json')
    
    em, f1, acc = "N/A", "N/A", "N/A"
    
    if os.path.exists(file_path):
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
                
                # 安全获取分数
                v_em = data.get('exact_match') or data.get('em')
                v_f1 = data.get('f1')
                v_acc = data.get('acc') or data.get('answer_acc')

                # 格式化 (如果不是 None)
                em = f"{float(v_em):.2f}" if v_em is not None else "None"
                f1 = f"{float(v_f1):.2f}" if v_f1 is not None else "None"
                acc = f"{float(v_acc):.2f}" if v_acc is not None else "None"
        except Exception as e:
            em = "Error"
    else:
        em = "Missing"

    print("{:<20} | {:<8} | {:<8} | {:<8}".format(ds, em, f1, acc))

print('='*55 + '\n')
