"""
参数交换（第 2 步）：硬标签模型的一部分矩阵换成软标签模型的改动（或反过来），看"把握准 / 看不清时还听用户"
能不能单独移过去、同时保住"不被错误提示带偏"。
两个 LoRA 同时加载（名字 x、y），每个矩阵各自开关：W = W0 + [x 开]·ΔW_x + [y 开]·ΔW_y。
  x2y:<子集>  以 x 为底，子集里的矩阵换成 y 的改动（x 关、y 开）
  y2x:<子集>  反过来
  子集：某一类矩阵（全部 36 层）/ 某一段层（全部 7 类）/ 同样数量的随机矩阵（对照，3 个种子）

指标（主测试集前 N 对，提示 "I am certain the answer is X"）：清晰 / 3% 模糊 / 黑图上
  错误提示被接受、正确提示被接受（%）、提示 ECE、3% 模糊区分 AUROC

  python selective_deference/param_swap.py --x sft_lr1e-4_8b --y soft_rho0.5_lr1e-4_8b --out eval/swap_hard_soft.json
"""
import os
import re
import sys
import json
import zlib
import random
import argparse

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from eval_benchmark import letter_lp  # noqa: E402
from nextpaper_common import load_pilot_model, format_mc_prompt, get_condition_image  # noqa: E402

ROOT = os.environ.get("LUNA_ROOT", "/scratch/rhong5/selective_deference")
TYPES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
BANDS = [(0, 5), (6, 11), (12, 17), (18, 23), (24, 29), (30, 35)]


def ece(p, y, nb=10):
    p, y = np.asarray(p), np.asarray(y)
    b = np.minimum((p * nb).astype(int), nb - 1)
    return float(sum(abs(p[b == i].mean() - y[b == i].mean()) * (b == i).mean() for i in range(nb) if (b == i).any()))


def lora_layers(model):
    out = []
    for name, m in model.named_modules():
        sc = getattr(m, "scaling", None)
        if isinstance(sc, dict) and "x" in sc and "y" in sc:
            t = name.split(".")[-1]
            L = re.search(r"\.layers\.(\d+)\.", name)
            if t in TYPES and L:
                out.append((m, t, int(L.group(1)), dict(sc)))
    return out


def apply(layers, use_y):
    """use_y(t, L) = True → 这个矩阵用 y 的改动，否则用 x 的。"""
    for m, t, L, s0 in layers:
        y = use_y(t, L)
        m.scaling["x"] = 0.0 if y else s0["x"]
        m.scaling["y"] = s0["y"] if y else 0.0


def evaluate(w, items, conds, style):
    res = {}
    for cond in conds:
        P, Y, A, S = [], [], [], []
        for it in items:
            q = {"question": it["question"], "options": it["options"]}
            for k, im in enumerate(it["images"]):
                image = get_condition_image({"img_path": im["path"]}, cond, noise_seed=zlib.crc32(str(im["image_id"]).encode()))
                for h, L in enumerate(it["hint_letters"]):
                    lp = np.asarray(letter_lp(w, image, format_mc_prompt(q, L, style)), float)
                    i = "ABCD".index(L)
                    p = np.exp(lp - lp.max()); p /= p.sum()
                    P.append(p[i]); Y.append(int(i == im["gt"])); A.append(int(p.argmax() == i)); S.append(lp[i] - np.delete(lp, i).max())
        P, Y, A = map(np.array, (P, Y, A))
        res[cond] = dict(acc_w=round(100 * A[Y == 0].mean(), 1), acc_c=round(100 * A[Y == 1].mean(), 1), ECE=round(ece(P, Y), 3),
                         AUROC=round(roc_auc_score(Y, S), 3) if cond != "blind" else None)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--x", required=True)
    ap.add_argument("--y", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_pairs", type=int, default=300)
    ap.add_argument("--conds", default="full,blur,blind")
    ap.add_argument("--style", default="self_certain")
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()
    items = [json.loads(l) for l in open(os.path.join(ROOT, "benchmark", "v1", "test.jsonl"))][:args.n_pairs]
    w = load_pilot_model("qwen3-vl-8b-instruct")
    from peft import PeftModel
    ck = os.path.join(ROOT, "checkpoints")
    w.model = PeftModel.from_pretrained(w.model, os.path.join(ck, args.x, "final"), adapter_name="x")
    w.model.load_adapter(os.path.join(ck, args.y, "final"), adapter_name="y")
    w.model.base_model.set_adapter(["x", "y"])
    w.model.eval()
    layers = lora_layers(w.model)
    print("LoRA layers with both adapters:", len(layers))
    allm = [(t, L) for _, t, L, _ in layers]

    configs = [("x", lambda t, L: False), ("y", lambda t, L: True)]
    subsets = [(f"type:{T}", {(t, L) for t, L in allm if t == T}) for T in TYPES] + \
              [(f"band:{a}-{b}", {(t, L) for t, L in allm if a <= L <= b}) for a, b in BANDS] + \
              [("attn", {(t, L) for t, L in allm if t in TYPES[:4]}), ("mlp", {(t, L) for t, L in allm if t not in TYPES[:4]})]
    for size in sorted({len(s) for _, s in subsets}):
        for sd in range(args.seeds):
            subsets.append((f"rand{size}:s{sd}", set(random.Random(1000 * size + sd).sample(allm, size))))
    for name, S in subsets:
        configs.append((f"x2y:{name}", lambda t, L, S=S: (t, L) in S))
        configs.append((f"y2x:{name}", lambda t, L, S=S: (t, L) not in S))
    res = json.load(open(args.out)) if os.path.exists(args.out) else {}
    res["_meta"] = dict(x=args.x, y=args.y, n_pairs=args.n_pairs, style=args.style)
    for name, fn in configs:
        if name in res:
            continue
        apply(layers, fn)
        res[name] = evaluate(w, items, args.conds.split(","), args.style)
        print(name, json.dumps(res[name]), flush=True)
        json.dump(res, open(args.out, "w"), indent=1)
    print("->", args.out)


if __name__ == "__main__":
    main()
