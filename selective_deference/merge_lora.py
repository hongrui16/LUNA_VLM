"""把 LoRA 合并进底座，存成完整模型（vLLM 评测用）。
  python selective_deference/merge_lora.py --base Qwen/Qwen3-VL-8B-Thinking --ckpt checkpoints/<run>/final --out merged/<run>
"""
import os
import argparse

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor
from peft import PeftModel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if os.path.exists(os.path.join(args.out, "config.json")):
        print("exists", args.out)
        return
    model = AutoModelForImageTextToText.from_pretrained(args.base, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, args.ckpt).merge_and_unload()
    model.save_pretrained(args.out)
    AutoProcessor.from_pretrained(args.base).save_pretrained(args.out)
    # 保留底座的默认采样参数（Thinking 模型的 temperature / top_p）
    from huggingface_hub import hf_hub_download
    try:
        import shutil
        shutil.copy(hf_hub_download(args.base, "generation_config.json"), args.out)
    except Exception as e:
        print("generation_config not copied:", e)
    print("->", args.out)


if __name__ == "__main__":
    main()
