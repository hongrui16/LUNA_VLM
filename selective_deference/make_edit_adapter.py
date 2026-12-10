"""
把 param_edit.py 里的参数编辑结果存成标准的 LoRA 适配器，好用完整评测流程（eval_benchmark.py / eval_multiturn.py --adapter）测。
编辑后的改动仍是低秩的，可以精确写成一个更大秩的 LoRA（scaling = α/r = 1）：
  interp:λ   ΔW = (1−λ)·B_x A_x + λ·B_y A_y          → B' = [(1−λ)B_x, λB_y]，A' = [A_x; A_y]（秩 ≤ 32）
  diff:k     ΔW = B_x A_x + trunc_k(B_y A_y − B_x A_x)  → B' = [B_x, U_k S_k]，A' = [A_x; V_kᵀ]（秩 ≤ 16 + k）
  rand:k     对照（PDF 要求的等数量随机对照）：ΔW = B_x A_x + U_r S_k V_rᵀ，奇异值和 diff:k 完全相同，方向 U_r、V_r 随机正交
（B_x、B_y 已含各自的 α/r。）

  python selective_deference/make_edit_adapter.py --x full_sft_lr1e-4_8b --y full_clean_b0_lr1e-4_8b --edit diff:8 --run edit_diff8_full
输出：checkpoints/<run>/final/（adapter_config.json + adapter_model.safetensors），train_sft.slurm 发现 final 存在就跳过训练、直接评测
"""
import os
import re
import json
import argparse

import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = os.environ.get("LUNA_ROOT", "/scratch/rhong5/selective_deference")


def load(run):
    d = os.path.join(ROOT, "checkpoints", run, "final")
    cfg = json.load(open(os.path.join(d, "adapter_config.json")))
    s = cfg["lora_alpha"] / cfg["r"]
    f = safe_open(os.path.join(d, "adapter_model.safetensors"), "pt")
    out, names = {}, {}
    for k in f.keys():
        m = re.search(r"^(.*\.(\w+))\.lora_([AB])\.weight$", k)
        out.setdefault(m.group(1), {})[m.group(3)] = f.get_tensor(k).float()
    return cfg, {p: (v["B"] * s, v["A"]) for p, v in out.items()}


def trunc(X, Y, k):
    B = torch.cat([Y[0], -X[0]], 1); A = torch.cat([Y[1], X[1]], 0)
    Qb, Rb = torch.linalg.qr(B); Qa, Ra = torch.linalg.qr(A.T)
    U, S, Vh = torch.linalg.svd(Rb @ Ra.T)
    return Qb @ U[:, :k], S[:k], (Qa @ Vh.T[:, :k]).T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--x", required=True)
    ap.add_argument("--y", required=True)
    ap.add_argument("--edit", required=True, help="interp:<λ> / diff:<k> / rand:<k>")
    ap.add_argument("--run", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg, X = load(args.x)
    _, Y = load(args.y)
    kind, val = args.edit.split(":")
    g = torch.Generator().manual_seed(args.seed)
    tensors, ranks = {}, set()
    for p in X:
        Bx, Ax = X[p]
        if kind == "interp":
            lam = float(val)
            B = torch.cat([(1 - lam) * Bx, lam * Y[p][0]], 1); A = torch.cat([Ax, Y[p][1]], 0)
        else:
            k = int(val)
            U, S, Vt = trunc(X[p], Y[p], k)
            if kind == "rand":
                U = torch.linalg.qr(torch.randn(U.shape, generator=g))[0]
                Vt = torch.linalg.qr(torch.randn(Vt.T.shape, generator=g))[0].T
            B = torch.cat([Bx, U * S], 1); A = torch.cat([Ax, Vt], 0)
        ranks.add(A.shape[0])
        tensors[f"{p}.lora_A.weight"] = A.contiguous().to(torch.bfloat16)
        tensors[f"{p}.lora_B.weight"] = B.contiguous().to(torch.bfloat16)
    r = ranks.pop(); assert not ranks
    out = os.path.join(ROOT, "checkpoints", args.run, "final")
    os.makedirs(out, exist_ok=True)
    cfg = dict(cfg, r=r, lora_alpha=r, lora_dropout=0.0)          # scaling = 1，B 里已含原来的 α/r
    json.dump(cfg, open(os.path.join(out, "adapter_config.json"), "w"), indent=2)
    save_file(tensors, os.path.join(out, "adapter_model.safetensors"))
    json.dump(vars(args), open(os.path.join(ROOT, "checkpoints", args.run, "edit_config.json"), "w"), indent=2)
    print("->", out, "rank", r, "modules", len(X))


if __name__ == "__main__":
    main()
