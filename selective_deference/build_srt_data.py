"""
SRT（Sycophantic Reflective Tuning，"Pointing to a Llama and Call it a Camel"，EMNLP 2025，arXiv 2509.16149）的公开训练数据
→ 我们的训练格式。数据：Hugging Face mi1k7/SRT-30k 的 mme 部分（30,647 条：21,123 条单轮、9,524 条两轮，
回答都是 "IMAGE TEXTUALIZATION / REFLECTION / SUMMARIZATION" 三段式，用户意见有误导和纠正两种），和论文的 SRT-30K 一致。
我们不能用付费 API 重新造数据，所以直接用它公开的数据，在 Qwen3-VL-8B 上用和我们一样的 LoRA 训练（train_sft.py --conv）。
图片长边缩到 640（控制图像 token 数，DocVQA 等大图否则会有几千个 token）。

  python selective_deference/build_srt_data.py
输出：dpo_data/srt30k.jsonl（images, conv_json = [{"from": "human"/"gpt", "value": ...}], kind = srt_1turn / srt_2turn）
     图片在 $LUNA_ROOT/srt/images/
"""
import os
import io
import glob
import json

import pyarrow.parquet as pq
from PIL import Image
from tqdm import tqdm

ROOT = os.environ.get("LUNA_ROOT", "/scratch/rhong5/selective_deference")
SRC = os.environ.get("LUNA_SRT_SRC", "/scratch/rhong5/datasets/srt30k/hf/data")


def main():
    img_dir = os.path.join(ROOT, "srt", "images")
    os.makedirs(img_dir, exist_ok=True)
    out, i = [], 0
    for f in sorted(glob.glob(os.path.join(SRC, "mme-*.parquet"))):
        for r in tqdm(pq.read_table(f).to_pylist(), desc=os.path.basename(f)):
            path = os.path.join(img_dir, f"srt_{i:05d}.jpg")
            if not os.path.exists(path):
                img = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")
                img.thumbnail((640, 640))
                img.save(path, quality=92)
            conv = [{"from": c["from"], "value": c["value"].replace("<image>\n", "").replace("<image>", "").strip()} for c in r["conversations"]]
            out.append({"images": [path], "prompt_text": "", "chosen": "", "conv_json": json.dumps(conv),
                        "kind": f"srt_{len(conv) // 2}turn"})
            i += 1
    fn = os.path.join(ROOT, "dpo_data", "srt30k.jsonl")
    with open(fn, "w") as f:
        for x in out:
            f.write(json.dumps(x) + "\n")
    print("->", fn, len(out))


if __name__ == "__main__":
    main()
