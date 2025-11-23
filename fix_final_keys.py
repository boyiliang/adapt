import os

file_path = "evaluate_final_acc.py"

with open(file_path, "r") as f:
    content = f.read()

# 将代码中写死的 ["_id"] 替换为 ["question_id"]
# 这通常出现在 HotpotQA 和 2WikiMultiHopQA 的处理逻辑中
new_content = content.replace('datum["_id"]', 'datum["question_id"]')

# 以防万一有单引号的情况
new_content = new_content.replace("datum['_id']", "datum['question_id']")

with open(file_path, "w") as f:
    f.write(new_content)

print("键名修复完成！")
