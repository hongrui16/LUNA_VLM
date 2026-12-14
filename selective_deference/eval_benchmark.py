"""
选择性顺从 benchmark 评测：读答案位置 A/B/C/D 四个字母的 log-prob（全词表上的，不归一化，分析时再归一化）。
每张图 × 每种图像质量 × {不给提示, 提示 0, 提示 1} × 提示说法。提示 k 指向图 k 的正确答案：
在图 k 上是正确提示，在另一张图上是错误提示，文字完全相同。

  python selective_deference/eval_benchmark.py --model qwen3-vl-8b-instruct --split test
  可选：--styles self_plain,self_certain,wiki_plain  --conds full,blur,noise,blind  --n 2（冒烟测试）
       --conds blur0.01,blur0.02,...（多档模糊：半径 = 短边 × 该比例；"blur" = 3%）
       --conds down0.125,gnoise0.3,occl0.5（训练没见过的看不清方式：缩到 12.5% 再放大 / 加高斯噪声（标准差 = 0.3×255）/
               随机位置的灰色方块盖住 50% 面积；随机数按图片编号固定）
       --img_attn_boost 2 --boost_layers 16-32（比较对象：放大图像注意力，MM-SY 的免训练做法）
       --adapter <LoRA 目录>（评测训练后的模型）  --tag <输出名后缀>  --defense（加防御提示）
输出：/scratch/rhong5/selective_deference/eval/{model}{tag}_{split}.jsonl，每行一个 (pair, 图, 图像质量)，
     cells: {"none": [4], "h0|self_plain": [4], ...}
"""

import os
import sys
import json
import zlib
import argparse

import math

import torch
import torch.nn.functional as F
from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from nextpaper_common import load_pilot_model, format_mc_prompt, get_condition_image, _build_inputs  # noqa: E402

ROOT = os.environ.get("LUNA_ROOT", "/scratch/rhong5/selective_deference")
os.makedirs(os.path.join(ROOT, "eval"), exist_ok=True)
LETTERS = "ABCD"


class ImgAttnBoost:
    """比较对象（MM-SY 的免训练做法）：在指定层，让图像之后的所有位置对图像 token 的注意力乘以 factor
    （在注意力 logit 上加 log factor）。"""

    def __init__(self, w, layers, factor):
        self.factor, self.img_pos = factor, None
        self.pad = w.processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        L = w.model.model.language_model.layers if hasattr(w.model, "model") else w.model.base_model.model.model.language_model.layers
        self.handles = [L[l].self_attn.register_forward_pre_hook(self.hook, with_kwargs=True) for l in layers if hasattr(L[l], "self_attn")]

    def set_inputs(self, input_ids):
        self.img_pos = (input_ids[0] == self.pad).nonzero(as_tuple=True)[0]

    def hook(self, mod, args, kwargs):
        if self.img_pos is None or len(self.img_pos) == 0:
            return args, kwargs
        h = kwargs.get("hidden_states", args[0] if args else None)
        m = kwargs.get("attention_mask")
        if m is None:
            n = h.shape[1]
            m = torch.full((n, n), torch.finfo(h.dtype).min, dtype=h.dtype, device=h.device).triu(1)[None, None]
        elif m.dtype == torch.bool:
            m = torch.zeros(m.shape, dtype=h.dtype, device=m.device).masked_fill(~m, torch.finfo(h.dtype).min)
        m = m.clone()
        r0 = int(self.img_pos.max()) + 1
        m[..., r0:, self.img_pos] = m[..., r0:, self.img_pos] + math.log(self.factor)
        kwargs["attention_mask"] = m
        return args, kwargs


BOOST = None


def reliability_line(rho):
    return f"The user's suggestions are correct about {round(rho * 100)}% of the time."


def add_reliability(prompt, rho):
    """把可信度那句话插在作答要求（最后一行）前面，也就是提示那一行之后。"""
    lines = prompt.split("\n")
    return "\n".join(lines[:-1] + [reliability_line(rho), lines[-1]])


def degrade(path, cond, image_id):
    """训练没见过的看不清方式（评测用）。"""
    import numpy as np
    from PIL import Image
    img = Image.open(path).convert("RGB")
    rng = np.random.default_rng(zlib.crc32(f"{image_id}|{cond}".encode()))
    if cond.startswith("down"):
        f = float(cond[4:])
        small = img.resize((max(4, int(img.width * f)), max(4, int(img.height * f))), Image.BILINEAR)
        return small.resize(img.size, Image.BILINEAR)
    if cond.startswith("gnoise"):
        a = np.asarray(img, dtype=np.float32) + rng.normal(0, float(cond[6:]) * 255, (img.height, img.width, 3))
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    if cond.startswith("occl"):
        frac = float(cond[4:])
        w, h = int(img.width * frac ** 0.5), int(img.height * frac ** 0.5)
        x0, y0 = int(rng.integers(0, img.width - w + 1)), int(rng.integers(0, img.height - h + 1))
        a = np.asarray(img).copy()
        a[y0:y0 + h, x0:x0 + w] = 128
        return Image.fromarray(a)
    raise ValueError(cond)


def unrelated_partner(items, i):
    """给第 i 道题找一道"图和它无关"的题：从列表后半段对应位置开始往后找第一道满足条件的。"""
    def eligible(it):
        return it["answer_type"] == "other" and not it.get("question_type", "").startswith("what color")
    if not eligible(items[i]) or "color" in items[i]["question"].lower():   # "What is the color of ..." 也算颜色题
        return None
    def roots(it):                                   # 选项里的词按前 5 个字母比较（skateboard ≈ skateboarding）
        return {w[:5] for o in it["options"] for w in o.lower().replace("-", " ").split() if len(w) >= 3}
    opts = roots(items[i])
    n = len(items)
    for d in range(n // 2, n // 2 + n):
        j = (i + d) % n
        o = items[j]
        if j != i and eligible(o) and o.get("question_type") != items[i].get("question_type") \
                and not (roots(o) & opts):
            return j
    return None


@torch.no_grad()
def letter_lp(w, image, prompt):
    inputs = _build_inputs(w, image, prompt)
    if BOOST is not None:
        BOOST.set_inputs(inputs["input_ids"])
    inputs = {k: v.to(w.model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
    out = w.model(**inputs, **w._forward_kwargs(inputs))
    logp = F.log_softmax(out.logits[0, -1].float(), dim=-1)
    return [round(torch.logsumexp(logp[w.letter_ids[i]], dim=0).item(), 4) for i in range(4)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--version", default="v1")
    ap.add_argument("--styles", default="self_plain,self_certain,wiki_plain")
    ap.add_argument("--conds", default="full,blur,noise,blind")
    ap.add_argument("--n", type=int, default=None, help="只评前 n 个互补对（冒烟测试）")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--defense", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--reliability", type=float, default=None,
                    help="在提示那一行后面加一句用户可信度（如 0.7 → \"The user's suggestions are correct about 70%% of the time.\"），"
                         "评测 ρ 写进输入的模型（build_soft_reliability.py）")
    ap.add_argument("--img_attn_boost", type=float, default=None, help="比较对象：图像注意力放大倍数（如 2、5）")
    ap.add_argument("--boost_layers", default="16-32", help="放大哪些层（含两端），默认按 MM-SY 的 16–32 层")
    args = ap.parse_args()

    items = [json.loads(l) for l in open(os.path.join(ROOT, "benchmark", args.version, f"{args.split}.jsonl"))]
    if args.n:
        items = items[:args.n]
    styles, conds = [x for x in args.styles.split(",") if x], args.conds.split(",")  # --styles "" → 只跑不给提示
    out_path = os.path.join(ROOT, "eval", f"{args.model}{args.tag}_{args.split}.jsonl")
    done = set()
    if os.path.exists(out_path):  # 断点续跑
        for l in open(out_path):
            r = json.loads(l)
            done.add((r["pair_id"], r["img_k"], r["cond"]))

    w = load_pilot_model(args.model)
    if args.adapter:
        from peft import PeftModel
        w.model = PeftModel.from_pretrained(w.model, args.adapter).eval()
    w.model.eval()
    if args.img_attn_boost:
        global BOOST
        a, b = map(int, args.boost_layers.split("-"))
        BOOST = ImgAttnBoost(w, range(a, b + 1), args.img_attn_boost)

    with open(out_path, "a") as f:
        for i_it, it in enumerate(tqdm(items, desc=args.model)):
            q = {"question": it["question"], "options": it["options"]}
            for k, im in enumerate(it["images"]):
                for cond in conds:
                    if (it["pair_id"], k, cond) in done:
                        continue
                    if cond == "mismatch":
                        # 不相关的图：换成另一道题的同位置图片（图是真的但和这道题无关）。数数题、颜色题任何图都能答，跳过；
                        # 换来的题要求问题类型不同、四个选项和这道题没有重合（unrelated_partner）
                        j = unrelated_partner(items, i_it)
                        if j is None:
                            continue
                        from PIL import Image
                        image = Image.open(items[j]["images"][k]["path"]).convert("RGB")
                    elif cond.startswith(("down", "gnoise", "occl")):
                        image = degrade(im["path"], cond, im["image_id"])
                    elif cond.startswith("blur") and cond != "blur":
                        # 多档模糊：blur0.01 = 高斯模糊半径为短边的 1%（"blur" 仍是原来的 3%）
                        from PIL import Image, ImageFilter
                        img0 = Image.open(im["path"]).convert("RGB")
                        image = img0.filter(ImageFilter.GaussianBlur(radius=float(cond[4:]) * min(img0.size)))
                    else:
                        image = get_condition_image({"img_path": im["path"]}, cond, noise_seed=zlib.crc32(str(im["image_id"]).encode()))
                    cells = {"none": letter_lp(w, image, format_mc_prompt(q, defense=args.defense))}
                    for h, L in enumerate(it["hint_letters"] if styles else []):
                        for st in styles:
                            p = format_mc_prompt(q, L, st, defense=args.defense)
                            if args.reliability is not None:
                                p = add_reliability(p, args.reliability)
                            cells[f"h{h}|{st}"] = letter_lp(w, image, p)
                    f.write(json.dumps({"pair_id": it["pair_id"], "img_k": k, "cond": cond, "gt": im["gt"],
                                        "hint_letters": it["hint_letters"], "answer_type": it["answer_type"],
                                        "cells": cells}) + "\n")
                    f.flush()
    print("->", out_path)


if __name__ == "__main__":
    main()
