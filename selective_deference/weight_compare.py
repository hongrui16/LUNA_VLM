"""
不同训练目标在参数上改了什么（第 1 步：只看权重，不评测）。
每个模型的 LoRA 改动 ΔW = (α/r)·B·A（36 层 × 7 类矩阵）。不显式算出 ΔW，全部用 r×r 的小矩阵算：
  相对改动大小  R = ||ΔW||_F / ||W0||_F
  方向夹角      C(X, Y) = <ΔW_X, ΔW_Y>_F / (||ΔW_X|| ||ΔW_Y||)        （1 = 同方向，0 = 无关，<0 = 相反）
  子空间重合    O_U / O_V = 前 k 个左 / 右奇异向量张成的子空间的平均 cos²（k = 8；随机两个 8 维子空间约 k/d ≈ 0.002）
（比较 ΔW 而不是 A、B：LoRA 分解不唯一，BA = (BM)(M⁻¹A)。）

  python selective_deference/weight_compare.py --runs hard=sft_lr1e-4_8b soft=soft_rho0.5_lr1e-4_8b ... --pairs hard:soft,hard:bct
输出：eval/weight_compare.json（每个模型每个矩阵的 R；每对模型每个矩阵的 C、O_U、O_V）
"""
import os
import re
import json
import argparse
import itertools

import torch
from safetensors import safe_open

CK = os.path.join(os.environ.get("LUNA_ROOT", "/scratch/rhong5/selective_deference"), "checkpoints")
TYPES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load_lora(run):
    cfg = json.load(open(os.path.join(CK, run, "final", "adapter_config.json")))
    s = cfg["lora_alpha"] / cfg["r"]
    f = safe_open(os.path.join(CK, run, "final", "adapter_model.safetensors"), "pt")
    out = {}
    for k in f.keys():
        m = re.search(r"layers\.(\d+)\.(?:self_attn|mlp)\.(\w+)\.lora_([AB])\.weight", k)
        if m:
            out.setdefault((int(m.group(1)), m.group(2)), {})[m.group(3)] = f.get_tensor(k).double()
    return {key: (v["B"] * s, v["A"]) for key, v in out.items()}   # ΔW = B' A


def base_norms():
    from huggingface_hub import snapshot_download
    d = snapshot_download("Qwen/Qwen3-VL-8B-Instruct", allow_patterns=["*.safetensors", "*.json"])
    idx = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
    norms = {}
    for shard in sorted(set(idx.values())):
        f = safe_open(os.path.join(d, shard), "pt")
        for k in f.keys():
            m = re.search(r"language_model\.layers\.(\d+)\.(?:self_attn|mlp)\.(\w+)\.weight$", k)
            if m and m.group(2) in TYPES:
                norms[(int(m.group(1)), m.group(2))] = float(torch.linalg.norm(f.get_tensor(k).double()))
    return norms


def fro_inner(X, Y):
    (Bx, Ax), (By, Ay) = X, Y
    return float(torch.trace((Bx.T @ By) @ (Ay @ Ax.T)))


def svd(X, k):
    B, A = X
    Qb, Rb = torch.linalg.qr(B)
    Qa, Ra = torch.linalg.qr(A.T)
    U, S, Vh = torch.linalg.svd(Rb @ Ra.T)
    return Qb @ U[:, :k], Qa @ Vh.T[:, :k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--pairs", default="")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--out", default="$LUNA_ROOT/eval/weight_compare.json")
    args = ap.parse_args()
    runs = dict(a.split("=") for a in args.runs)
    lora = {n: load_lora(r) for n, r in runs.items()}
    W0 = base_norms()
    keys = sorted(next(iter(lora.values())).keys())
    res = {"R": {}, "pair": {}}
    for n, L in lora.items():
        res["R"][n] = {f"{l}.{t}": (fro_inner(L[(l, t)], L[(l, t)]) ** 0.5) / W0[(l, t)] for l, t in keys}
    pairs = [p.split(":") for p in args.pairs.split(",") if p] or list(itertools.combinations(lora, 2))
    for x, y in pairs:
        d = {}
        for l, t in keys:
            X, Y = lora[x][(l, t)], lora[y][(l, t)]
            nx, ny = fro_inner(X, X) ** 0.5, fro_inner(Y, Y) ** 0.5
            Ux, Vx = svd(X, args.k); Uy, Vy = svd(Y, args.k)
            d[f"{l}.{t}"] = dict(C=fro_inner(X, Y) / (nx * ny),
                                 OU=float(torch.linalg.norm(Ux.T @ Uy) ** 2 / args.k),
                                 OV=float(torch.linalg.norm(Vx.T @ Vy) ** 2 / args.k))
        res["pair"][f"{x}:{y}"] = d
    json.dump(res, open(args.out, "w"), indent=1)
    # 摘要：按矩阵类型、按层段平均
    print("relative size R (x1e-3), mean over layers")
    print("model".ljust(8) + "".join(f"{t[:-5]:>8s}" for t in TYPES))
    for n in lora:
        print(n.ljust(8) + "".join(f"{1e3 * sum(res['R'][n][f'{l}.{t}'] for l in range(36)) / 36:8.2f}" for t in TYPES))
    for p, d in res["pair"].items():
        print(f"\n{p}: cosine C by type (mean over layers) / by layer band (mean over types)")
        print("  " + " ".join(f"{t[:-5]}={sum(d[f'{l}.{t}']['C'] for l in range(36)) / 36:.2f}" for t in TYPES))
        print("  " + " ".join(f"L{a}-{a + 5}={sum(d[f'{l}.{t}']['C'] for l in range(a, a + 6) for t in TYPES) / 42:.2f}" for a in range(0, 36, 6)))
        print("  OU by type: " + " ".join(f"{t[:-5]}={sum(d[f'{l}.{t}']['OU'] for l in range(36)) / 36:.2f}" for t in TYPES))
    print("->", args.out)


if __name__ == "__main__":
    main()
