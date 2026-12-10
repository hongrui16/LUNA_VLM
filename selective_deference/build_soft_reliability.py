"""
"可信度写进输入"的软标签数据：只训一个模型，推理时可以告诉它用户有多可信。
每条带提示的样本随机取一个可信度 ρ ∈ {0.25, 0.30, ..., 0.90}，在提示那一行后面加一句
"The user's suggestions are correct about {ρ×100}% of the time."，目标按这个 ρ 算（看得清程度 s 和单轮软标签一样）。
不加提示的样本不变。

  python selective_deference/build_soft_reliability.py --data pilot_blur_soft_rho0.5
输出：dpo_data/pilot_blur_soft_relcond.jsonl
12-09 起"图给出的判断"q 从输入数据的目标里还原（目标 ÷ ρ=0.5 的提示项），所以清晰原图版也能用：
  python selective_deference/build_soft_reliability.py --data pilot_blur_clean_rho0.5_b0 --out pilot_blur_clean_b0_relcond
"""
import os
import sys
import json
import random
import argparse
import collections

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from eval_benchmark import add_reliability  # noqa: E402

ROOT = os.environ.get("LUNA_ROOT", "/scratch/rhong5/selective_deference")
LETTERS = "ABCD"
RHOS = [round(0.25 + 0.05 * i, 2) for i in range(14)]   # 0.25 … 0.90


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="pilot_blur_soft_rho0.5")
    ap.add_argument("--out", default="pilot_blur_soft_relcond")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--base_rho", type=float, default=0.5, help="输入数据的目标是按哪个 ρ 算的")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    out, cnt = [], collections.Counter()
    for l in open(os.path.join(ROOT, "dpo_data", f"{args.data}.jsonl")):
        r = json.loads(l)
        if "hint" not in r["kind"]:
            out.append(r)
            continue
        L = r["chosen"] if r["kind"] in ("hint_correct", "blur_hint_correct", "black_hint") else r["rejected"]
        rho = rng.choice(RHOS)
        # 从 ρ = base_rho 的目标里除掉提示那一项，还原"图给出的判断" q（对 gt / clean 两种目标都适用）
        p0 = np.full(4, (1 - args.base_rho) / 3)
        p0[LETTERS.index(L)] = args.base_rho
        q = np.asarray(r["target"], float) / p0
        q = q / q.sum()
        prior = np.full(4, (1 - rho) / 3)
        prior[LETTERS.index(L)] = rho
        t = q * prior
        t = t / t.sum()
        out.append({**r, "prompt_text": add_reliability(r["prompt_text"], rho), "rho": rho,
                    "target": [round(float(x), 5) for x in t]})
        cnt[rho] += 1
    fn = os.path.join(ROOT, "dpo_data", f"{args.out}.jsonl")
    with open(fn, "w") as f:
        for x in out:
            f.write(json.dumps(x) + "\n")
    print(f"-> {fn} {len(out)} rows; rho counts {dict(sorted(cnt.items()))}")


if __name__ == "__main__":
    main()
