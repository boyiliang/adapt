import os

file_path = "evaluate_final_acc.py"

with open(file_path, "r") as f:
    content = f.read()

# 1. 修复 HotpotQA: read_json(...) -> read_jsonl(...)
# 因为我们之前把路径改成 .jsonl 了，所以函数也要跟着变
content = content.replace(
    'read_json("processed_data/hotpotqa/test_subsampled.jsonl")', 
    'read_jsonl("processed_data/hotpotqa/test_subsampled.jsonl")'
)

# 2. 修复 2WikiMultiHopQA: read_json(...) -> read_jsonl(...)
content = content.replace(
    'read_json("processed_data/2wikimultihopqa/test_subsampled.jsonl")', 
    'read_jsonl("processed_data/2wikimultihopqa/test_subsampled.jsonl")'
)

with open(file_path, "w") as f:
    f.write(content)

print("读取函数修复完成！")
