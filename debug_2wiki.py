import json
import os

# 1. 读取 Ground Truth (测试集)
gt_path = "processed_data/2wikimultihopqa/test_subsampled.jsonl"
gt_ids = set()
with open(gt_path, 'r') as f:
    for line in f:
        data = json.loads(line)
        # 获取所有可能的 ID 字段
        uid = data.get("question_id") or data.get("_id") or data.get("id")
        if uid:
            gt_ids.add(str(uid))

print(f"Ground Truth IDs (Total): {len(gt_ids)}")
print(f"Example GT ID: {list(gt_ids)[0] if gt_ids else 'None'}")

# 2. 读取 Prediction (模型预测)
# 自动找到你的预测文件路径
base_path = "./predictions/classifier/t5-large/flan_t5_xl/epoch/20/2025_11_23/15_30_42"
pred_path = os.path.join(base_path, "2wikimultihopqa", "2wikimultihopqa.json")

pred_ids = set()
if os.path.exists(pred_path):
    with open(pred_path, 'r') as f:
        data = json.load(f)
        # 2Wiki 预测通常是 {id: answer} 字典
        # 也有可能是 {"answer": {id: answer}}
        if "answer" in data and isinstance(data["answer"], dict):
            data = data["answer"]
        
        for k in data.keys():
            pred_ids.add(str(k))
            
    print(f"Prediction IDs (Total): {len(pred_ids)}")
    print(f"Example Pred ID: {list(pred_ids)[0] if pred_ids else 'None'}")
else:
    print(f"Prediction file not found at {pred_path}")

# 3. 检查交集
overlap = gt_ids.intersection(pred_ids)
print(f"Overlapping IDs: {len(overlap)}")

if len(overlap) == 0:
    print("\n[诊断结果] ID 完全不匹配！这可能是因为：")
    print("1. 预测文件是用 Dev 集跑的，而我们在评测 Test 集。")
    print("2. 或者 ID 格式被哈希化了。")
else:
    print(f"\n[诊断结果] 有 {len(overlap)} 个 ID 匹配。分数不应该是 0。")
