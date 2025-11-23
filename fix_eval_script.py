import os

file_path = "evaluate_final_acc.py"

with open(file_path, "r") as f:
    content = f.read()

# 1. 修复 Musique (路径替换)
# 原代码: read_jsonl(os.path.join("raw_data", "musique", "musique_ans_v1.0_dev.jsonl"))
content = content.replace(
    'os.path.join("raw_data", "musique", "musique_ans_v1.0_dev.jsonl")', 
    '"processed_data/musique/test_subsampled.jsonl"'
)

# 2. 修复 HotpotQA (路径 + 加载方式替换)
# 原代码可能是 json.load(...)，我们需要改成 read_jsonl(...)
# 我们先尝试直接替换整个调用片段
content = content.replace(
    'json.load(open(os.path.join("raw_data", "hotpotqa", "hotpot_dev_distractor_v1.json")))',
    'read_jsonl("processed_data/hotpotqa/test_subsampled.jsonl")'
)
# 备份方案：如果是 open(...) as f 这种写法，上面的替换可能不生效，但一般这种简单的评测脚本都是单行写的。
# 我们再加一个针对 split 写的兼容替换
content = content.replace(
    'os.path.join("raw_data", "hotpotqa", "hotpot_dev_distractor_v1.json")',
    '"processed_data/hotpotqa/test_subsampled.jsonl"'
)

# 3. 修复 2WikiMultiHopQA (路径 + 加载方式替换)
content = content.replace(
    'json.load(open(os.path.join("raw_data", "2wikimultihopqa", "dev.json")))',
    'read_jsonl("processed_data/2wikimultihopqa/test_subsampled.jsonl")'
)
content = content.replace(
    'os.path.join("raw_data", "2wikimultihopqa", "dev.json")',
    '"processed_data/2wikimultihopqa/test_subsampled.jsonl"'
)

# 4. 暴力修正：如果上面的 json.load 替换没生效（因为代码格式不同），
# 我们手动把 load_json 改成 read_jsonl，防止报错。
# (这步风险较大，先依靠上面的精确替换)

with open(file_path, "w") as f:
    f.write(content)

print("修复完成！")
