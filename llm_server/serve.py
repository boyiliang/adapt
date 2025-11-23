import os
import time
from functools import lru_cache
from fastapi import FastAPI
import torch
from transformers.generation.stopping_criteria import StoppingCriteria, StoppingCriteriaList
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

app = FastAPI()

@lru_cache(maxsize=None)
def get_model_and_tokenizer():
    model_path = os.environ.get("MODEL_NAME")
    if not model_path:
        raise ValueError("MODEL_NAME environment variable is not set.")

    print(f"Loading model from: {model_path}")

    # Determine dtype
    if torch.cuda.is_bf16_supported():
        dtype = torch.bfloat16
        print("Using bfloat16 for acceleration.")
    else:
        dtype = torch.float32
        print("Using float32.")

    # Load Model & Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_path,
        low_cpu_mem_usage=True,
        torch_dtype=dtype,
        device_map="auto"
    )
    print("Model loaded successfully!")
    return model, tokenizer

class EOSReachedCriteria(StoppingCriteria):
    def __init__(self, tokenizer: AutoTokenizer, eos_text: str):
        self.tokenizer = tokenizer
        self.eos_text = eos_text

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        decoded_text = self.tokenizer.decode(input_ids[0][-10:])
        return decoded_text.endswith(self.eos_text) or decoded_text.strip().endswith(self.eos_text.strip())

@app.get("/")
async def index():
    return {"message": "LLM Server is running."}

@app.get("/generate/")
async def generate(
    prompt: str,
    max_input: int = None,
    max_length: int = 200,
    min_length: int = 1,
    do_sample: bool = False,
    temperature: float = 1.0,
    top_k: int = 50,
    top_p: float = 1.0,
    num_return_sequences: int = 1,
    repetition_penalty: float = None,
    length_penalty: float = None,
    eos_text: str = None,
    keep_prompt: bool = False,
):
    start_time = time.time()
    model, tokenizer = get_model_and_tokenizer()

    # Encode
    if max_input:
        inputs = tokenizer.encode(prompt, return_tensors="pt", max_length=max_input, truncation=True).cuda()
    else:
        inputs = tokenizer.encode(prompt, return_tensors="pt").cuda()

    stopping_criteria_list = StoppingCriteriaList()
    if eos_text:
        stopping_criteria_list.append(EOSReachedCriteria(tokenizer, eos_text))

    generated_output = model.generate(
        inputs,
        max_new_tokens=max_length,
        min_length=min_length,
        do_sample=do_sample,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        num_return_sequences=num_return_sequences,
        return_dict_in_generate=True,
        repetition_penalty=repetition_penalty,
        length_penalty=length_penalty,
        stopping_criteria=stopping_criteria_list
    )

    generated_ids = generated_output["sequences"]
    generated_texts = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)

    end_time = time.time()
    
    # FIX: Extract short name from path to satisfy client validation
    # e.g., /root/.../flan-t5-xl -> flan-t5-xl
    full_path = os.environ.get("MODEL_NAME")
    short_name = os.path.basename(full_path.rstrip('/'))

    return {
        "generated_texts": generated_texts,
        "run_time_in_seconds": end_time - start_time,
        "model_name": short_name 
    }

print("Initializing model...")
get_model_and_tokenizer()
print("Initialization complete.")