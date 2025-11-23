import os
import glob

# 找到所有的评测脚本
files = glob.glob('official_evaluation/**/*.py', recursive=True)

for file_path in files:
    with open(file_path, 'r') as f:
        content = f.read()
    
    # 标记是否修改
    modified = False
    
    # 1. 修复读取答案的逻辑 (针对 HotpotQA 和 2Wiki)
    # 原代码: dp['answer'] 或 dp["answer"]
    # 新代码: dp['answers_objects'][0]['spans'][0] (取第一个答案字符串)
    
    if "dp['answer']" in content:
        content = content.replace("dp['answer']", "dp['answers_objects'][0]['spans'][0]")
        modified = True
        print(f"Fixed single quotes in {file_path}")
        
    if 'dp["answer"]' in content:
        content = content.replace('dp["answer"]', 'dp["answers_objects"][0]["spans"][0]')
        modified = True
        print(f"Fixed double quotes in {file_path}")

    # 2. 顺手修复 sp_fact (支撑事实) 的读取，以防万一
    # 原始: dp['supporting_facts']
    # 有些版本可能没有这个字段，或者叫其他名字，但先修答案最重要

    if modified:
        with open(file_path, 'w') as f:
            f.write(content)

print("所有脚本修复完成！")
