"""
把参数交换的混合模型存成标准 LoRA（两个 LoRA 的 r / alpha / 目标模块相同时，每个模块的 lora_A、lora_B 从 x 或 y 取），
这样就能用完整评测流程（eval_benchmark.py，包括不相关的图 mismatch）去测。和 param_swap.py 里"每个矩阵各自开关"等价。

  子集：mlp / attn / random:<K>:<seed>（随机取 K 个模块）
  python selective_deference/make_swap_adapter.py --x full_sft_lr1e-4_8b --y full_clean_b0_lr1e-4_8b --part mlp --name swap_hard+clean_mlp
"""
import os
import re
import json
import random
import shutil
import argparse

from safetensors import safe_open
from safetensors.torch import save_file

CK = os.path.join(os.environ.get("LUNA_ROOT", "/scratch/rhong5/selective_deference"), "checkpoints")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--x", required=True, help="底模型（不在子集里的模块用它）")
    ap.add_argument("--y", required=True, help="子集里的模块换成它")
    ap.add_argument("--part", required=True)
    ap.add_argument("--name", required=True)
    args = ap.parse_args()
    dx, dy = os.path.join(CK, args.x, "final"), os.path.join(CK, args.y, "final")
    cx, cy = (json.load(open(os.path.join(d, "adapter_config.json"))) for d in (dx, dy))
    assert (cx["r"], cx["lora_alpha"], cx["target_modules"]) == (cy["r"], cy["lora_alpha"], cy["target_modules"])
    with safe_open(os.path.join(dx, "adapter_model.safetensors"), "pt") as fx, \
            safe_open(os.path.join(dy, "adapter_model.safetensors"), "pt") as fy:
        keys = list(fx.keys())
        mods = sorted({k.split(".lora_")[0] for k in keys})
        if args.part == "mlp":
            sel = {m for m in mods if ".mlp." in m}
        elif args.part == "attn":
            sel = {m for m in mods if ".self_attn." in m}
        elif args.part.startswith("random:"):
            _, k, seed = args.part.split(":")
            sel = set(random.Random(int(seed)).sample(mods, int(k)))
        else:
            raise ValueError(args.part)
        out = {k: (fy if k.split(".lora_")[0] in sel else fx).get_tensor(k) for k in keys}
    dst = os.path.join(CK, args.name, "final")
    os.makedirs(dst, exist_ok=True)
    for f in os.listdir(dx):
        if f != "adapter_model.safetensors" and os.path.isfile(os.path.join(dx, f)):
            shutil.copy(os.path.join(dx, f), dst)
    save_file(out, os.path.join(dst, "adapter_model.safetensors"))
    print(f"{args.name}: {len(sel)} / {len(mods)} modules from {args.y}")


if __name__ == "__main__":
    main()
