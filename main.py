"""EXAONE-4.0-1.2B 경량화"""

import os
import sys
import torch
import shutil
from pathlib import Path

from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import GPTQModifier
except ImportError:
    print("ERROR: llm-compressor 설치 필요")
    sys.exit(1)

from config import *


def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,  # torch_dtype → dtype 변경
        device_map="auto",
        trust_remote_code=True
    )
    return model, tokenizer


def prepare_data(tokenizer):
    ds = load_dataset(DATASET_ID, split=f"train[:{NUM_SAMPLES}]")
    
    def preprocess(x):
        return {
            "text": tokenizer.apply_chat_template(
                x["conversations"],
                add_generation_prompt=True,
                tokenize=False
            )
        }
    
    return ds.map(preprocess).filter(lambda x: len(x["text"]) > 0)


def quantize(model, dataset):
    recipe = [
        GPTQModifier(
            scheme=SCHEME,
            targets=TARGETS,
            ignore=IGNORE
        )
    ]
    
    oneshot(
        model=model,
        dataset=dataset,
        recipe=recipe,
        max_seq_length=MAX_LENGTH,
        num_calibration_samples=NUM_SAMPLES
    )
    return model


def save_model(model, tokenizer):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model.save_pretrained(OUTPUT_DIR, save_compressed=True, safe_serialization=True)
    tokenizer.save_pretrained(OUTPUT_DIR)


def verify():
    try:
        test_tok = AutoTokenizer.from_pretrained(OUTPUT_DIR, trust_remote_code=True, local_files_only=True)
        test_model = AutoModelForCausalLM.from_pretrained(OUTPUT_DIR, trust_remote_code=True, device_map="auto", local_files_only=True)
        
        msgs = [{"role": "user", "content": "안녕"}]
        ids = test_tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(test_model.device)
        
        with torch.no_grad():
            out = test_model.generate(ids, max_new_tokens=50, do_sample=False, pad_token_id=test_tok.pad_token_id)
        
        print("검증 성공:", test_tok.decode(out[0], skip_special_tokens=True)[:100])
        
        del test_model, test_tok
        torch.cuda.empty_cache()
        return True
    except Exception as e:
        print(f"검증 실패: {e}")
        return False


def create_zip():
    shutil.make_archive("submit", "zip", ".", "model")
    size_gb = os.path.getsize("submit.zip") / (1024**3)
    print(f"submit.zip 생성 완료: {size_gb:.2f} GB")
    return size_gb <= 10


def main():
    print("=== EXAONE 경량화 시작 ===\n")
    
    model, tokenizer = load_model()
    print("모델 로드 완료")
    
    dataset = prepare_data(tokenizer)
    print(f"데이터 준비 완료: {len(dataset)} 샘플")
    
    model = quantize(model, dataset)
    print("양자화 완료")
    
    save_model(model, tokenizer)
    print(f"저장 완료: {OUTPUT_DIR}")
    
    del model
    torch.cuda.empty_cache()
    
    if not verify():
        print("오류: 검증 실패")
        sys.exit(1)
    
    if not create_zip():
        print("오류: 파일 크기 초과")
        sys.exit(1)
    
    print("\n=== 완료 ===")
    print("제출: submit.zip")


if __name__ == "__main__":
    main()
