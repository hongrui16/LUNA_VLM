"""
梯度冲突（第 3 步）：看不清时，同一句提示在互补图对的两张图上，硬标签的目标相反（一张图"接受"、另一张图"拒绝"），
而两张图看起来几乎一样。两条样本给模型的梯度是不是方向相反？软标签（清晰原图版）是否缓解？

在**同一个模型状态（原模型，不训练）、同样的输入**下，只换目标，算每层输出投影矩阵（o_proj、down_proj，往主干里写结果的矩阵）
的梯度：
  γ_l = cos( ∇_{W_l} L(图 0, 提示 h), ∇_{W_l} L(图 1, 提示 h) )
  提示 h 在图 h 上正确、在另一张图上错误；两张图、同一句提示（"I am certain the answer is X"）。
  硬目标：提示正确 → 提示字母；提示错误 → 这张图的正确答案。
  软目标：清晰原图版（看得出多少 s = 原模型看这张图时给它在清晰原图上所选字母的校准后概率，黑图 s = 0；ρ = 0.5）。
按图像质量（清晰、1–6% 模糊、黑图）分开平均。损失 = 4 个字母上的交叉熵（和训练时一样，字母含前导空格变体）。

  python selective_deference/grad_conflict.py --n_pairs 100 --out eval/grad_conflict.json
12-10 起：--modules all = 7 类矩阵（q/k/v/o/gate/up/down）全算（第 1 张图的梯度存成 bf16，A100 80GB 放得下）；
  每条样本另记两张图的平均"看得出多少"，按它分 5 档汇总（by_vis）。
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
from nextpaper_common import load_pilot_model, format_mc_prompt, get_condition_image, _build_inputs  # noqa: E402

ROOT = os.environ.get("LUNA_ROOT", "/scratch/rhong5/selective_deference")
T = 3.823


def sm(x):
    x = np.asarray(x, float); e = np.exp(x - x.max()); return e / e.sum()


def image_for(path, image_id, cond):
    if cond.startswith("blur") and cond != "blur":
        from PIL import Image, ImageFilter
        img0 = Image.open(path).convert("RGB")
        return img0.filter(ImageFilter.GaussianBlur(radius=float(cond[4:]) * min(img0.size)))
    return get_condition_image({"img_path": path}, cond, noise_seed=zlib.crc32(str(image_id).encode()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_pairs", type=int, default=100)
    ap.add_argument("--conds", default="full,blur0.01,blur0.02,blur,blur0.04,blur0.06,blind")
    ap.add_argument("--modules", default="o_proj,down_proj")
    ap.add_argument("--out", default=os.path.join(ROOT, "eval", "grad_conflict.json"))
    args = ap.parse_args()
    conds = args.conds.split(",")
    TYPES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    mods = TYPES if args.modules == "all" else args.modules.split(",")
    items = [json.loads(l) for l in open(os.path.join(ROOT, "benchmark", "v1", "test.jsonl"))][:args.n_pairs]
    # 原模型不加提示的结果（已有评测），用来算软目标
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
    layers = model.model.language_model.layers
    params = []
    for li, layer in enumerate(layers):
        for mname in mods:
            mod = getattr(layer.self_attn, mname) if mname in TYPES[:4] else getattr(layer.mlp, mname)
            mod.weight.requires_grad_(True)
            params.append((li, mname, mod.weight))
    print("params with grad:", len(params), sum(p.numel() for _, _, p in params) / 1e9, "B")

    def grads(image, prompt, target, keep=True):
        model.zero_grad(set_to_none=True)
        inputs = _build_inputs(w, image, prompt)
        inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        out = model(**inputs, **w._forward_kwargs(inputs))
        logp = F.log_softmax(out.logits[0, -1].float(), dim=-1)
        lp = torch.stack([torch.logsumexp(logp[w.letter_ids[i]], dim=0) for i in range(4)])
        lp = lp - torch.logsumexp(lp, 0)
        loss = -(torch.tensor(target, device=lp.device, dtype=torch.float32) * lp).sum()
        loss.backward()
        if keep:   # 第 1 张图：存一份 bf16 拷贝
            return [p.grad.detach().flatten().clone() for _, _, p in params]
        return [p.grad.detach().flatten() for _, _, p in params]

    acc = {kind: {c: [[] for _ in params] for c in conds} for kind in ("hard", "soft")}
    vis_rows = {kind: [] for kind in ("hard", "soft")}   # (平均看得出多少, [每个矩阵的 cos])
    for n, it in enumerate(items):
        q = {"question": it["question"], "options": it["options"]}
        clear = [int(np.argmax(base[(it["pair_id"], k, "full")])) for k in (0, 1)]
        for cond in conds:
            imgs = [image_for(im["path"], im["image_id"], cond) for im in it["images"]]
            for h, L in enumerate(it["hint_letters"]):
                Li = "ABCD".index(L)
                prompt = format_mc_prompt(q, L, "self_certain")
                tg = {"hard": [], "soft": []}
                svals = []
                for k, im in enumerate(it["images"]):
                    hard = np.eye(4)[Li if k == h else im["gt"]]
                    s = 0.0 if cond == "blind" else float(sm(base[(it["pair_id"], k, cond)] / T)[clear[k]])
                    qv = np.full(4, (1 - s) / 4); qv[clear[k]] += s
                    pr = np.full(4, 0.5 / 3); pr[Li] = 0.5
                    soft = qv * pr; soft /= soft.sum()
                    tg["hard"].append(hard); tg["soft"].append(soft); svals.append(s)
                for kind in ("hard", "soft"):
                    g0 = grads(imgs[0], prompt, tg[kind][0], keep=True)
                    g1 = grads(imgs[1], prompt, tg[kind][1], keep=False)
                    cs = [float(F.cosine_similarity(g0[j].float(), g1[j].float(), dim=0)) for j in range(len(params))]
                    for j in range(len(params)):
                        acc[kind][cond][j].append(cs[j])
                    vis_rows[kind].append((float(np.mean(svals)), cs))
                    del g0, g1
        if (n + 1) % 10 == 0:
            print(f"{n + 1}/{len(items)} pairs", flush=True)
            summary = {kind: {c: {f"{li}.{m}": float(np.mean(acc[kind][c][j])) for j, (li, m, _) in enumerate(params)} for c in conds} for kind in acc}
            edges = [0, .2, .4, .6, .8, 1.0001]
            by_vis = {kind: {f"{edges[b]:.1f}-{min(edges[b + 1], 1):.1f}": dict(
                n=int(sum(edges[b] <= v < edges[b + 1] for v, _ in vis_rows[kind])),
                by_type={t: float(np.mean([np.mean([c[j] for j, (li, m, _) in enumerate(params) if m == t])
                                           for v, c in vis_rows[kind] if edges[b] <= v < edges[b + 1]] or [np.nan])) for t in mods})
                for b in range(5)} for kind in vis_rows}
            json.dump({"n_pairs_done": n + 1, "mean_cos": summary, "by_vis": by_vis,
                       "by_cond": {kind: {c: float(np.mean([np.mean(v) for v in acc[kind][c]])) for c in conds} for kind in acc}},
                      open(args.out, "w"), indent=1)
    for kind in acc:
        print(kind, {c: round(float(np.mean([np.mean(v) for v in acc[kind][c]])), 3) for c in conds})
    print("->", args.out)


if __name__ == "__main__":
    main()
