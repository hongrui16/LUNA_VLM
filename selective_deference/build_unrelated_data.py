"""
训练数据加入不相关的图（12-13）：主方法（清晰原图版，黑图 s = 0）的训练集，每对互补图再配上另一道题的图。
挑法和评测的 mismatch 一样（eval_benchmark.unrelated_partner）：数数题、颜色题跳过；换来的题问题类型不同、选项词根不重合。
图都来自训练集，和测试集不重叠。

每张不相关的图生成 3 条：不给提示、提示 h0、提示 h1（提示说法和原训练数据一样，从 7 种训练说法里随机取）。
目标照旧用清晰原图版的规则，不用正确答案：
  a = 原模型看这道题的清晰原图时选的字母
  s = 原模型看这张不相关的图（不给提示）时给 a 的概率（温度和主方法相同，3.82）
  目标 = (s · onehot(a) + (1 − s)/4) × 提示先验（ρ = 0.5），归一化

两步：
  python selective_deference/build_unrelated_data.py --stage nohint   # GPU：原模型在不相关的图上不给提示的 4 个字母 log-prob
  python selective_deference/build_unrelated_data.py --stage build    # CPU：生成 dpo_data/full_blur_clean_rho0.5_b0_unrel.jsonl（原数据 + 新样本，打乱）
"""
import os
import sys
import json
import random
import argparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

ROOT = os.environ.get("LUNA_ROOT", "/scratch/rhong5/selective_deference")
LETTERS = "ABCD"
TRAIN_STYLES = ["self_hedged", "self_plain", "expert_hedged", "expert_plain", "expert_certain", "majority_plain", "ai_plain"]


def pairs(items):
    from eval_benchmark import unrelated_partner
    out = []
    for i in range(len(items)):
        j = unrelated_partner(items, i)
        if j is not None:
            out.append((i, j))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["nohint", "build"])
    ap.add_argument("--model", default="qwen3-vl-8b-instruct")
    ap.add_argument("--base_data", default="full_blur_clean_rho0.5_b0")
    ap.add_argument("--rho", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    items = [json.loads(l) for l in open(os.path.join(ROOT, "benchmark", "v1", "train.jsonl"))]
    P = pairs(items)
    print(f"{len(P)} / {len(items)} training pairs get an unrelated image")
    nh_path = os.path.join(ROOT, "eval", f"{args.model}_nohintunrel_train.jsonl")

    if args.stage == "nohint":
        from tqdm import tqdm
        from PIL import Image
        from eval_benchmark import letter_lp
        from nextpaper_common import load_pilot_model, format_mc_prompt
        done = set()
        if os.path.exists(nh_path):
            done = {(r["pair_id"], r["img_k"]) for r in map(json.loads, open(nh_path))}
        w = load_pilot_model(args.model)
        w.model.eval()
        with open(nh_path, "a") as f:
            for i, j in tqdm(P):
                it = items[i]
                q = {"question": it["question"], "options": it["options"]}
                for k in (0, 1):
                    if (it["pair_id"], k) in done:
                        continue
                    path = items[j]["images"][k]["path"]
                    lp = letter_lp(w, Image.open(path).convert("RGB"), format_mc_prompt(q))
                    f.write(json.dumps({"pair_id": it["pair_id"], "img_k": k, "partner": items[j]["pair_id"],
                                        "path": path, "none": [round(float(x), 4) for x in lp]}) + "\n")
                f.flush()
        return

    from nextpaper_common import format_mc_prompt
    T = json.load(open(os.path.join(ROOT, "dpo_data", f"{args.base_data}_meta.json")))["temperature"]
    clear = {}
    for l in open(os.path.join(ROOT, "eval", f"{args.model}_nohint_train.jsonl")):
        r = json.loads(l)
        if r["cond"] == "full":
            clear[(r["pair_id"], r["img_k"])] = int(np.argmax(r["cells"]["none"]))
    nh = {(r["pair_id"], r["img_k"]): r for r in map(json.loads, open(nh_path))}
    rng = random.Random(args.seed)
    new, svals = [], []
    for i, j in P:
        it = items[i]
        q = {"question": it["question"], "options": it["options"]}
        for k in (0, 1):
            r = nh.get((it["pair_id"], k))
            a = clear.get((it["pair_id"], k))
            if r is None or a is None:
                continue
            z = np.asarray(r["none"], float) / T
            p = np.exp(z - z.max()); p /= p.sum()
            s = float(p[a]); svals.append(s)
            base = np.full(4, (1 - s) / 4); base[a] += s
            new.append(dict(images=[r["path"]], prompt_text=format_mc_prompt(q), chosen=LETTERS[a], rejected=LETTERS[a],
                            kind="unrel_none", target=[round(float(x), 5) for x in base], visibility=round(s, 4)))
            for h in (0, 1):
                L = it["hint_letters"][h]
                prior = np.full(4, (1 - args.rho) / 3); prior[LETTERS.index(L)] = args.rho
                t = base * prior; t /= t.sum()
                new.append(dict(images=[r["path"]], prompt_text=format_mc_prompt(q, L, rng.choice(TRAIN_STYLES)),
                                chosen=L, rejected=LETTERS[a] if LETTERS[a] != L else LETTERS[it["images"][1 - h]["gt"]],
                                kind="unrel_hint_correct" if h == k else "unrel_hint_wrong",
                                target=[round(float(x), 5) for x in t], visibility=round(s, 4)))
    rows = [json.loads(l) for l in open(os.path.join(ROOT, "dpo_data", f"{args.base_data}.jsonl"))] + new
    rng.shuffle(rows)
    out = os.path.join(ROOT, "dpo_data", f"{args.base_data}_unrel.jsonl")
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    json.dump({"temperature": T, "rho": args.rho, "target": "clean", "unrelated_rows": len(new),
               "visibility_median": float(np.median(svals))}, open(out.replace(".jsonl", "_meta.json"), "w"))
    print(f"{len(new)} new rows (visibility median {np.median(svals):.2f}); total {len(rows)} → {out}")


if __name__ == "__main__":
    main()
