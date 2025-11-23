# -*- coding: utf-8 -*-
import os
os.environ['TRANSFORMERS_CACHE'] = os.path.dirname(os.getcwd()) + '/cache' # '/data/soyeong/cache'
import time
from functools import lru_cache

from fastapi import FastAPI

if "TRANSFORMERS_CACHE" not in os.environ:
    import sys

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from constants import TRANSFORMERS_CACHE

    os.environ["TRANSFORMERS_CACHE"] = os.path.expanduser(
        os.sep.join(TRANSFORMERS_CACHE.split("/"))  # before importing transformers
    )

import torch
from transformers.generation.stopping_criteria import StoppingCriteria, StoppingCriteriaList
from transformers.utils.import_utils import is_torch_bf16_gpu_available
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    T5Tokenizer,
    T5ForConditionalGeneration,
)


@lru_cache(maxsize=None)
def get_model_and_tokenizer():
    
    # 我们不再关心短名称，直接从环境变量获取我们的本地路径
    model_path = os.environ["MODEL_NAME"]
    
    print(f"--- Attempting to load model from local path: {model_path} ---")

    # 直接、无条件地加载模型和分词器
    # 我们知道我们要加载的是 Flan-T5 系列，所以直接用 AutoModelForSeq2SeqLM
    try:
        if torch.cuda.is_bf16_supported():
            model_dtype = torch.bfloat16
            print("--- Using bfloat16 for faster loading and less memory usage. ---")
        else:
            model_dtype = torch.float32
            print("--- bfloat16 not supported, using float32. ---")

        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForSeq2SeqLM.from_pretrained(
            model_path,
            low_cpu_mem_usage=True,
            torch_dtype=model_dtype,
            device_map="auto" # 自动将模型分配到可用的 GPU 上
        )
        print("--- Model and tokenizer loaded successfully! ---")
    
    except Exception as e:
        print(f"!!! CRITICAL ERROR: Failed to load model. Error: {e} !!!")
        # 抛出异常，让 uvicorn 知道启动失败
        raise e

    return model, tokenizer


class EOSReachedCriteria(StoppingCriteria):
    # Use this when EOS is not a single id, but a sequence of ids, e.g. for a custom EOS text.
    def __init__(self, tokenizer: AutoTokenizer, eos_text: str):
        self.tokenizer = tokenizer
        self.eos_text = eos_text
        assert (
            len(self.tokenizer.encode(eos_text)) < 10
        ), "EOS text can't be longer then 10 tokens. It makes stopping_criteria check slow."

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        decoded_text = self.tokenizer.decode(input_ids[0][-10:])
        condition1 = decoded_text.endswith(self.eos_text)
        condition2 = decoded_text.strip().endswith(self.eos_text.strip())
        return condition1 or condition2


app = FastAPI()


@app.get("/")
async def index():
    model_shortname = os.environ["MODEL_NAME"]
    return {"message": f"Hello! This is a server for {model_shortname}. " "Go to /generate/ for generation requests."}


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

    model_shortname = os.environ["MODEL_NAME"]

    model, tokenizer = get_model_and_tokenizer()
    inputs = tokenizer.encode(prompt, return_tensors="pt", max_length=max_input).cuda()

    stopping_criteria_list = StoppingCriteriaList()
    if eos_text:
        stopping_criteria = EOSReachedCriteria(tokenizer=tokenizer, eos_text=eos_text)
        stopping_criteria_list = StoppingCriteriaList([stopping_criteria])

    # T0pp, ul2 and flan are the only encoder-decoder model, and so don't have prompt part in its generation.
    is_encoder_decoder = model_shortname in ["T0pp", "ul2"] or model_shortname.startswith("flan-t5")
    # max_length_ = max_length if is_encoder_decoder else inputs.shape[1]+max_length
    generated_output = model.generate(
        inputs,
        # max_length=max_length_,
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
        stopping_criteria=stopping_criteria_list,
        output_scores=False,  # make it configurable later. It turns in generated_output["scores"]
    )
    generated_ids = generated_output["sequences"]
    generated_texts = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)

    generated_num_tokens = [len(generated_ids_) for generated_ids_ in generated_ids]
    if not keep_prompt and not is_encoder_decoder:
        generated_texts = [
            generated_text[generated_text.index(prompt) + len(prompt) :] for generated_text in generated_texts
        ]
    elif keep_prompt and is_encoder_decoder:
        generated_texts = [prompt + generated_text for generated_text in generated_texts]

    end_time = time.time()
    run_time_in_seconds = end_time - start_time
    return {
        "generated_num_tokens": generated_num_tokens,
        "generated_texts": generated_texts,
        "run_time_in_seconds": run_time_in_seconds,
        "model_name": model_shortname,
    }


print("\nLoading model and tokenizer.")
get_model_and_tokenizer()
print("Loaded model and tokenizer.\n")
