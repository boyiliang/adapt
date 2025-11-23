import os
import glob
import re

# 找到所有的 evaluate_v1.0.py
files = glob.glob('**/evaluate_v1.0.py', recursive=True)

for file_path in files:
    print(f"Processing {file_path}...")
    with open(file_path, 'r') as f:
        lines = f.readlines()
    
    new_lines = []
    for line in lines:
        # 寻找包含 ground_truth_answers 的行
        if 'ground_truth_answers =' in line and 'answers_objects' in line:
            # 保留前面的缩进 (whitespace)
            indent = line[:line.find('ground_truth_answers')]
            # 强制替换为正确逻辑 (去掉任何可能的方括号)
            new_line = f'{indent}ground_truth_answers = ground_truth_instance["answers_objects"][0]["spans"]\n'
            print(f"  -> Replaced line: {line.strip()} \n  -> With:          {new_line.strip()}")
            new_lines.append(new_line)
        else:
            new_lines.append(line)
            
    with open(file_path, 'w') as f:
        f.writelines(new_lines)

print("修复完成！")
