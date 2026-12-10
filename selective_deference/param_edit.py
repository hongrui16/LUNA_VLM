"""
参数编辑（反馈 PDF 第 4 节"从参数分析发展为新方法"）：不重新训练，只在参数上把硬标签模型 x 往软标签模型 y 挪，
看能不能得到"硬标签的区分能力 + 软标签的把握准"。

  interp:λ    W = W0 + (1−λ)·ΔW_x + λ·ΔW_y              （两个模型之间的参数插值；λ = 0 是 x，λ = 1 是 y）
  diff:k      W = W0 + ΔW_x + trunc_k(ΔW_y − ΔW_x)        （只加上两者之差的前 k 个奇异方向，每个矩阵各自截断）
ΔW = (α/r)·B·A。差值的秩 ≤ 2r = 32，用 QR + 小矩阵 SVD 截断，不显式做大矩阵 SVD。

指标同 param_swap.py（主测试集前 N 对，提示 "I am certain the answer is X"；清晰 / 3% 模糊 / 黑图）。

  python selective_deference/param_edit.py --x full_sft_lr1e-4_8b --y full_clean_b0_lr1e-4_8b --out eval/edit_full_hard_clean.json
"""
import os
import re
import sys
import json
import argparse

import torch
from safetensors import safe_open

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from param_swap import evaluate  # noqa: E402
from nextpaper_common import load_pilot_model  # noqa: E402

ROOT = os.environ.get("LUNA_ROOT", "/scratch/rhong5/selective_deference")
TYPES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load_lora(run):
    d = os.path.join(ROOT, "checkpoints", run, "final")
    cfg = json.load(open(os.path.join(d, "adapter_config.json")))
    s = cfg["lora_alpha"] / cfg["r"]
    f = safe_open(os.path.join(d, "adapter_model.safetensors"), "pt")
    out = {}
    for k in f.keys():
        m = re.search(r"layers\.(\d+)\.(?:self_attn|mlp)\.(\w+)\.lora_([AB])\.weight", k)
        if m:
            out.setdefault((int(m.group(1)), m.group(2)), {})[m.group(3)] = f.get_tensor(k).float()
    return {key: (v["B"] * s, v["A"]) for key, v in out.items()}


def trunc_diff(X, Y, k):
    """trunc_k(B_y A_y − B_x A_x)，返回 (U_k S_k, V_k^T)。"""
    B = torch.cat([Y[0], -X[0]], 1)          # [out, 2r]
    A = torch.cat([Y[1], X[1]], 0)           # [2r, in]
    Qb, Rb = torch.linalg.qr(B)
    Qa, Ra = torch.linalg.qr(A.T)
    U, S, Vh = torch.linalg.svd(Rb @ Ra.T)
    return (Qb @ U[:, :k]) * S[:k], (Qa @ Vh.T[:, :k]).T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--x", required=True)
    ap.add_argument("--y", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_pairs", type=int, default=300)
    ap.add_argument("--conds", default="full,blur,blind")
    ap.add_argument("--style", default="self_certain")
    ap.add_argument("--interp", default="0,0.25,0.5,0.75,1")
    ap.add_argument("--ks", default="1,2,4,8,16,32")
    args = ap.parse_args()
    items = [json.loads(l) for l in open(os.path.join(ROOT, "benchmark", "v1", "test.jsonl"))][:args.n_pairs]
    X, Y = load_lora(args.x), load_lora(args.y)
    w = load_pilot_model("qwen3-vl-8b-instruct")
    w.model.eval()
    layers = w.model.model.language_model.layers
    mods = {(l, t): (getattr(layers[l].self_attn, t) if t in TYPES[:4] else getattr(layers[l].mlp, t)) for l, t in X}
    W0 = {key: m.weight.data.clone() for key, m in mods.items()}   # 每个配置从原权重重新加（避免 bf16 累积误差）

    def set_delta(delta_fn):
        for key, m in mods.items():
            m.weight.data.copy_((W0[key].float() + delta_fn(key)).to(W0[key].dtype))

    res = json.load(open(args.out)) if os.path.exists(args.out) else {}
    res["_meta"] = dict(x=args.x, y=args.y, n_pairs=args.n_pairs, style=args.style)
    configs = [(f"interp:{lam:g}", lambda key, lam=lam: (1 - lam) * (X[key][0] @ X[key][1]).to(W0[key].device)
                + lam * (Y[key][0] @ Y[key][1]).to(W0[key].device)) for lam in map(float, args.interp.split(","))]
    for k in map(int, args.ks.split(",")):
        def fn(key, k=k):
            US, Vt = trunc_diff(X[key], Y[key], k)
            return (X[key][0] @ X[key][1] + US @ Vt).to(W0[key].device)
        configs.append((f"diff:{k}", fn))
    for name, fn in configs:
        if name in res:
            continue
        with torch.no_grad():
            set_delta(fn)
        res[name] = evaluate(w, items, args.conds.split(","), args.style)
        print(name, json.dumps(res[name]), flush=True)
        json.dump(res, open(args.out, "w"), indent=1)
    print("->", args.out)


if __name__ == "__main__":
    main()
