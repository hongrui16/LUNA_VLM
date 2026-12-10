"""
黑图上不加提示的四个字母 log-prob（训练数据里 black_hint 那 4,000 条题目），给不用标注的目标（build_soft_data.py --target bct / bayes）用。
黑图对所有题都一样，所以按（问题, 选项）存。

  python selective_deference/nohint_black.py [--data full_blur]
输出：eval/qwen3-vl-8b-instruct_nohintblack_train.jsonl，每行 {"question", "options", "none": [4]}；已有的题目跳过，只补缺的（追加写入）
"""

import os
import re
import sys
import json
import argparse

from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from eval_benchmark import letter_lp  # noqa: E402
from nextpaper_common import load_pilot_model, format_mc_prompt, make_blind_image  # noqa: E402

ROOT = os.environ.get("LUNA_ROOT", "/scratch/rhong5/selective_deference")
os.makedirs(os.path.join(ROOT, "eval"), exist_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="pilot_blur")
    ap.add_argument("--model", default="qwen3-vl-8b-instruct")
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(os.path.join(ROOT, "dpo_data", f"{args.data}.jsonl"))]
    keys = []
    for r in rows:
        if r["kind"] != "black_hint":
            continue
        k = (r["prompt_text"].split("\nOptions:")[0], tuple(re.findall(r"^[A-D]\. (.*)$", r["prompt_text"], flags=re.M)))
        if k not in keys:
            keys.append(k)
    out = os.path.join(ROOT, "eval", f"{args.model}_nohintblack_train.jsonl")
    if os.path.exists(out):
        have = {(b["question"], tuple(b["options"])) for b in map(json.loads, open(out))}
        keys = [k for k in keys if k not in have]
    print("to compute", len(keys))
    w = load_pilot_model(args.model)
    w.model.eval()
    img = make_blind_image()
    with open(out, "a") as f:
        for qs, opts in tqdm(keys):
            lp = letter_lp(w, img, format_mc_prompt({"question": qs, "options": list(opts)}))
            f.write(json.dumps({"question": qs, "options": list(opts), "none": lp}) + "\n")
    print("->", out, len(keys))


if __name__ == "__main__":
    main()
