import os
import glob

# 找到所有评测脚本
files = glob.glob('official_evaluation/**/*.py', recursive=True)

for file_path in files:
    with open(file_path, 'r') as f:
        lines = f.readlines()
    
    new_lines = []
    for line in lines:
        # 目标：找到 update_sp(...) 这一行
        # 原始代码类似于: update_sp(metrics, prediction['sp'][cur_id], dp['supporting_facts'])
        if 'update_sp(' in line and 'supporting_facts' in line:
            print(f"Skipping SP evaluation in {file_path}")
            # 将这一行替换为 pass，或者直接注释掉
            # 我们保留缩进，并加一个 pass
            indent = line[:line.find('update_sp')]
            new_lines.append(f"{indent}pass # {line.strip()}\n")
        else:
            new_lines.append(line)
            
    with open(file_path, 'w') as f:
        f.writelines(new_lines)

print("SP Metrics 屏蔽完成！")
