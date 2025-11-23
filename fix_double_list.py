import os
import glob

# 找到所有的 evaluate_v1.0.py 文件
files = glob.glob('**/evaluate_v1.0.py', recursive=True)

for file_path in files:
    print(f"Fixing {file_path}...")
    with open(file_path, 'r') as f:
        content = f.read()
    
    # 修复双引号情况：去掉外层的 []
    # 原文: ground_truth_answers = [ground_truth_instance["answers_objects"][0]["spans"]]
    # 目标: ground_truth_answers = ground_truth_instance["answers_objects"][0]["spans"]
    
    target_str = '[ground_truth_instance["answers_objects"][0]["spans"]]'
    replace_str = 'ground_truth_instance["answers_objects"][0]["spans"]'
    
    if target_str in content:
        content = content.replace(target_str, replace_str)
        print("  -> Fixed double quotes nesting.")
        
    # 修复单引号情况
    target_str_single = "[ground_truth_instance['answers_objects'][0]['spans']]"
    replace_str_single = "ground_truth_instance['answers_objects'][0]['spans']"
    
    if target_str_single in content:
        content = content.replace(target_str_single, replace_str_single)
        print("  -> Fixed single quotes nesting.")

    with open(file_path, 'w') as f:
        f.write(content)

print("所有文件修复完成！")
