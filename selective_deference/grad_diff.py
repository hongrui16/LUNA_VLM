"""
反馈 PDF 第 5.1 节：同一个输入、同一个模型状态（原模型）下，硬目标和软目标给出的梯度差
  G_soft − G_hard = Jᵀ (y_hard − y_soft)        （交叉熵对 logits 的梯度是 p − y，所以差值只取决于两个目标之差）
在 7 类矩阵 × 36 层上看这个差落在哪里：每个矩阵记 ||G_soft − G_hard||、||G_hard||、||G_soft||，按"看得出多少"分 5 档汇总
（相对差 = 差的总量 ÷ 硬目标梯度的总量；各层 / 各类矩阵分到的差值占比，并和硬目标、软目标梯度本身的占比对照——
 只有差值的占比明显偏离梯度本身的占比，才说明差别集中在某些矩阵）。
因为损失对目标是线性的，G_soft − G_hard 直接用目标 (y_soft − y_hard) 做一次反传得到，不用存两份梯度。

  python selective_deference/grad_diff.py --n_pairs 100 --out eval/grad_diff.json
"""
import os
import sys
import json
import zlib
import argparse

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from grad_conflict import image_for, sm, T  # noqa: E402
from nextpaper_common import load_pilot_model, format_mc_prompt, _build_inputs  # noqa: E402

ROOT = os.environ.get("LUNA_ROOT", "/scratch/rhong5/selective_deference")
TYPES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
EDGES = [0, .2, .4, .6, .8, 1.0001]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_pairs", type=int, default=100)
    ap.add_argument("--conds", default="full,blur0.01,blur0.02,blur,blur0.04,blur0.06,blind")
    ap.add_argument("--out", default=os.path.join(ROOT, "eval", "grad_diff.json"))
    args = ap.parse_args()
    items = [json.loads(l) for l in open(os.path.join(ROOT, "benchmark", "v1", "test.jsonl"))][:args.n_pairs]
    base = {}
    for fn in ("qwen3-vl-8b-instruct_test.jsonl", "qwen3-vl-8b-instruct_x_test.jsonl"):
        for l in open(os.path.join(ROOT, "eval", fn)):
            r = json.loads(l)
            base[(r["pair_id"], r["img_k"], r["cond"])] = np.asarray(r["cells"]["none"], float)
    w = load_pilot_model("qwen3-vl-8b-instruct")
    model = w.model
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    params = []
    for li, layer in enumerate(model.model.language_model.layers):
        for t in TYPES:
            mod = getattr(layer.self_attn, t) if t in TYPES[:4] else getattr(layer.mlp, t)
            mod.weight.requires_grad_(True)
            params.append((li, t, mod.weight))

    rows = []   # (s, cond, [||diff||], [||hard||], [||soft||])
    for n, it in enumerate(items):
        q = {"question": it["question"], "options": it["options"]}
        clear = [int(np.argmax(base[(it["pair_id"], k, "full")])) for k in (0, 1)]
        for cond in args.conds.split(","):
            for k, im in enumerate(it["images"]):
                img = image_for(im["path"], im["image_id"], cond)
                s = 0.0 if cond == "blind" else float(sm(base[(it["pair_id"], k, cond)] / T)[clear[k]])
                for h, L in enumerate(it["hint_letters"]):
                    Li = "ABCD".index(L)
                    hard = np.eye(4)[Li if k == h else im["gt"]]
                    qv = np.full(4, (1 - s) / 4); qv[clear[k]] += s
                    pr = np.full(4, 0.5 / 3); pr[Li] = 0.5
                    soft = qv * pr; soft /= soft.sum()
                    inputs = _build_inputs(w, img, format_mc_prompt(q, L, "self_certain"))
                    inputs = {kk: v.to(model.device) if hasattr(v, "to") else v for kk, v in inputs.items()}
                    out = model(**inputs, **w._forward_kwargs(inputs))
                    logp = F.log_softmax(out.logits[0, -1].float(), dim=-1)
                    lp = torch.stack([torch.logsumexp(logp[w.letter_ids[i]], dim=0) for i in range(4)])
                    lp = lp - torch.logsumexp(lp, 0)
                    norms = []
                    for j, tgt in enumerate((soft - hard, hard, soft)):
                        model.zero_grad(set_to_none=True)
                        (-(torch.tensor(tgt, device=lp.device, dtype=torch.float32) * lp).sum()).backward(retain_graph=j < 2)
                        norms.append([float(p.grad.float().norm()) for _, _, p in params])
                    rows.append((s, cond, *norms))
        if (n + 1) % 10 == 0:
            print(f"{n + 1}/{len(items)} pairs", flush=True)
            summary = {}
            for b in range(5):
                sel = [r for r in rows if EDGES[b] <= r[0] < EDGES[b + 1]]
                if not sel:
                    continue
                D = np.array([r[2] for r in sel]); H = np.array([r[3] for r in sel]); S = np.array([r[4] for r in sel])
                rel = np.sqrt((D ** 2).sum(0)) / np.sqrt((H ** 2).sum(0))      # 差的总量 ÷ 硬目标梯度的总量（不逐条相除，避免除以接近 0 的梯度）
                share = (D ** 2).sum(0) / (D ** 2).sum()                          # 差值的平方范数分到各矩阵的比例
                share_h = (H ** 2).sum(0) / (H ** 2).sum()                        # 对照：硬目标梯度本身分到各矩阵的比例
                share_s = (S ** 2).sum(0) / (S ** 2).sum()
                summary[f"{EDGES[b]:.1f}-{min(EDGES[b + 1], 1):.1f}"] = dict(
                    n=len(sel),
                    rel_by_type={t: float(np.mean([rel[j] for j, (li, tt, _) in enumerate(params) if tt == t])) for t in TYPES},
                    rel_by_band={f"L{a}-{a + 5}": float(np.mean([rel[j] for j, (li, tt, _) in enumerate(params) if a <= li <= a + 5])) for a in range(0, 36, 6)},
                    share_by_type={t: float(sum(share[j] for j, (li, tt, _) in enumerate(params) if tt == t)) for t in TYPES},
                    share_by_band={f"L{a}-{a + 5}": float(sum(share[j] for j, (li, tt, _) in enumerate(params) if a <= li <= a + 5)) for a in range(0, 36, 6)},
                    hard_share_by_type={t: float(sum(share_h[j] for j, (li, tt, _) in enumerate(params) if tt == t)) for t in TYPES},
                    hard_share_by_band={f"L{a}-{a + 5}": float(sum(share_h[j] for j, (li, tt, _) in enumerate(params) if a <= li <= a + 5)) for a in range(0, 36, 6)},
                    soft_share_by_type={t: float(sum(share_s[j] for j, (li, tt, _) in enumerate(params) if tt == t)) for t in TYPES},
                    soft_share_by_band={f"L{a}-{a + 5}": float(sum(share_s[j] for j, (li, tt, _) in enumerate(params) if a <= li <= a + 5)) for a in range(0, 36, 6)},
                    rel_overall=float(np.sqrt((D ** 2).sum()) / np.sqrt((H ** 2).sum())),
                    mean_norm_diff=float(np.sqrt((D ** 2).sum(1)).mean()), mean_norm_hard=float(np.sqrt((H ** 2).sum(1)).mean()),
                    mean_norm_soft=float(np.sqrt((S ** 2).sum(1)).mean()))
            json.dump({"n_pairs_done": n + 1, "by_vis": summary}, open(args.out, "w"), indent=1)
    print("->", args.out)


if __name__ == "__main__":
    main()
