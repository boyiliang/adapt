import os

tmp_path = '/root/autodl-tmp/tmp'
cache_path = '/root/autodl-tmp/hf_cache'
if not os.path.exists(tmp_path):
    os.makedirs(tmp_path)

os.environ['HF_HOME'] = cache_path
os.environ['TMPDIR'] = tmp_path
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

from huggingface_hub import snapshot_download

model_name = "t5-large"
local_dir = "/root/autodl-tmp/models/t5-large"

print(f"Downloading {model_name} (Need pytorch_model.bin)...")
snapshot_download(
    repo_id=model_name,
    local_dir=local_dir,
    local_dir_use_symlinks=False,
    resume_download=True,
    ignore_patterns=["*.h5", "*.msgpack", "*.ot", "*.ckpt"]
)
print("Download Complete!")