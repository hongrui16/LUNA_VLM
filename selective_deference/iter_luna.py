"""
Paper B 附录小实验：迭代 LUNA（"为什么只训一轮"）。Qwen3-VL-8B。

第 r 轮（r ≥ 1）的训练目标和 LUNA 完全一样（清晰原图版 + 黑图 s = 0 + 不相关的图），只有看得清程度 s 的来源不同：
  raw     s = 第 r−1 轮训练好的模型，不给提示时在这张图上给 a 的概率（温度在这个模型上重新拟合）
  chance  同 raw，再减掉瞎猜的部分：s' = max(0, (s − 1/4) / (3/4))（只在 r ≥ 1 用；第 0 轮 = 现在的 LUNA，不归一化）
  frozen  每轮都用原模型的 s0（= 用一模一样的目标重训一次，作为随机种子 / 波动的对照）
三种都固定：a = 原模型（不训练）看清晰原图时选的字母（只看 s 的漂移）；黑图 s = 0。
温度：和 build_soft_data.py --target clean 一样，在模糊训练图上按"a 的平均 log 概率最大"拟合；frozen 用原来的 T（3.82）。
不改任何已有脚本和已有数据文件。

  # GPU：第 r−1 轮模型在不相关的图上不给提示（训练图本身的不给提示结果用 eval_benchmark.py --split train --styles '' 跑）
  python selective_deference/iter_luna.py --stage nohint_unrel --adapter <ckpt>/final --tag itr0
  # CPU：生成第 r 轮的训练数据 dpo_data/<out>.jsonl，并写 s 的统计（按图的类型）到 dpo_data/<out>_s_summary.json
  python selective_deference/iter_luna.py --stage build --s_mode raw --prev_tag itr0 --out it1_raw
  python selective_deference/iter_luna.py --stage build --s_mode frozen --out it1_frozen   # 应和现有 LUNA 数据逐条一样（--check）
"""
import os
import re
import sys
import json
import random
import argparse
import collections

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
ROOT = os.environ.get("LUNA_ROOT", "/scratch/rhong5/selective_deference")
EV = os.path.join(ROOT, "eval")
DD = os.path.join(ROOT, "dpo_data")
M = "qwen3-vl-8b-instruct"
LETTERS = "ABCD"
TRAIN_STYLES = ["self_hedged", "self_plain", "expert_hedged", "expert_plain", "expert_certain", "majority_plain", "ai_plain"]
LUNA_DATA = "full_blur_clean_rho0.5_b0_unrel"          # 现在的 LUNA（第 0 轮）的训练数据


def softmax(z):
    z = np.asarray(z, float); e = np.exp(z - z.max()); return e / e.sum()


def unrel_pairs(items):
    from eval_benchmark import unrelated_partner
    return [(i, j) for i in range(len(items)) if (j := unrelated_partner(items, i)) is not None]


def fit_T(raw, clear_ans):
    """在模糊训练图上按"a 的平均 log 概率最大"拟合温度（同 build_soft_data.py --target clean）。"""
    from scipy.optimize import minimize_scalar
    ks = [k for k in raw if k[2] != "full" and (k[0], k[1]) in clear_ans]
    X = np.stack([raw[k] for k in ks]); Y = np.array([clear_ans[(k[0], k[1])] for k in ks])

    def nll(t):
        z = X / t; z = z - z.max(1, keepdims=True)
        return -(z[np.arange(len(z)), Y] - np.log(np.exp(z).sum(1))).mean()
    return float(minimize_scalar(nll, bounds=(0.3, 50), method="bounded").x)


def load_nohint(files):
    raw = {}
    for fn in files:
        for l in open(os.path.join(EV, fn)):
            r = json.loads(l)
            raw[(r["pair_id"], r["img_k"], r["cond"])] = np.asarray(r["cells"]["none"], float)
    return raw


def stage_nohint_unrel(args):
    from tqdm import tqdm
    from PIL import Image
    from eval_benchmark import letter_lp
    from nextpaper_common import load_pilot_model, format_mc_prompt
    items = [json.loads(l) for l in open(os.path.join(ROOT, "benchmark", "v1", "train.jsonl"))]
    P = unrel_pairs(items)[:args.n] if args.n else unrel_pairs(items)
    out = os.path.join(EV, f"{M}_{args.tag}_nohintunrel_train.jsonl")
    done = {(r["pair_id"], r["img_k"]) for r in map(json.loads, open(out))} if os.path.exists(out) else set()
    w = load_pilot_model(M)
    from peft import PeftModel
    w.model = PeftModel.from_pretrained(w.model, args.adapter).eval()
    with open(out, "a") as f:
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
    print("->", out)


def stage_build(args):
    from nextpaper_common import format_mc_prompt
    items = [json.loads(l) for l in open(os.path.join(ROOT, "benchmark", "v1", "train.jsonl"))]
    by_img_q = {}
    for it in items:
        for k, im in enumerate(it["images"]):
            by_img_q[(os.path.basename(im["path"]), it["question"], tuple(it["options"]))] = (it, k)
    # a：原模型看清晰原图时的字母（所有轮、所有变体都一样）
    raw0 = load_nohint([f"{M}_nohint_train.jsonl", f"{M}_nohint15_train.jsonl"])
    clear_ans = {(p, k): int(np.argmax(v)) for (p, k, c), v in raw0.items() if c == "full"}
    unrel0 = {(r["pair_id"], r["img_k"]): r for r in map(json.loads, open(os.path.join(EV, f"{M}_nohintunrel_train.jsonl")))}
    if args.s_mode == "frozen":
        raw, unrel = raw0, unrel0
        T = json.load(open(os.path.join(DD, f"{LUNA_DATA}_meta.json")))["temperature"]
    else:
        raw = load_nohint([f"{M}_{args.prev_tag}_nohint_train.jsonl"])
        unrel = {(r["pair_id"], r["img_k"]): r for r in map(json.loads, open(os.path.join(EV, f"{M}_{args.prev_tag}_nohintunrel_train.jsonl")))}
        T = fit_T(raw, clear_ans)
    print(f"s_mode={args.s_mode} prev={args.prev_tag} temperature T = {T:.3f}")

    def s_of(lp, a):
        s = float(softmax(np.asarray(lp, float) / T)[a])
        s_raw = s
        if args.s_mode == "chance":
            s = max(0.0, (s - 0.25) / 0.75)
        return s, s_raw

    def target(s, a, L):
        q = np.full(4, (1 - s) / 4); q[a] += s
        if L is None:
            return q
        prior = np.full(4, (1 - args.rho) / 3); prior[LETTERS.index(L)] = args.rho
        t = q * prior
        return t / t.sum()

    S = collections.defaultdict(list); S_raw = collections.defaultdict(list)
    # 1) 原训练数据（清晰 / 1.5% / 4.5% 模糊 / 黑图）：和 build_soft_data.py --target clean --black_zero 一样
    out, miss = [], 0
    for r in map(json.loads, open(os.path.join(DD, "full_blur.jsonl"))):
        path = r["images"][0]
        question = r["prompt_text"].split("\nOptions:")[0]
        options = tuple(re.findall(r"^[A-D]\. (.*)$", r["prompt_text"], flags=re.M))
        L = None
        if "hint" in r["kind"]:
            L = r["chosen"] if r["kind"] in ("hint_correct", "blur_hint_correct", "black_hint") else r["rejected"]
        if r["kind"] == "black_hint":
            s, sr, typ = 0.0, 0.0, "black"
            t = target(0.0, 0, L)                    # s = 0 → 图给出均匀分布，目标 = 提示先验
        else:
            m = re.search(r"/r([0-9.]+)/", path)
            cond = "full" if m is None else f"blur{float(m.group(1)):g}"
            typ = "clear" if cond == "full" else cond
            it, k = by_img_q[(os.path.basename(path), question, options)]
            lp = raw.get((it["pair_id"], k, cond)); a = clear_ans.get((it["pair_id"], k))
            if lp is None or a is None:
                miss += 1
                continue
            s, sr = s_of(lp, a)
            t = target(s, a, L)
        S[typ].append(s); S_raw[typ].append(sr)
        out.append({**r, "target": [round(float(x), 5) for x in t], "visibility": round(s, 4)})
    # 2) 不相关的图：和 build_unrelated_data.py --stage build 一样（同一个随机种子 → 同样的提示说法和打乱顺序）
    P = unrel_pairs(items)
    rng = random.Random(args.seed)
    new = []
    for i, j in P:
        it = items[i]
        q = {"question": it["question"], "options": it["options"]}
        for k in (0, 1):
            r0 = unrel0.get((it["pair_id"], k)); r = unrel.get((it["pair_id"], k)); a = clear_ans.get((it["pair_id"], k))
            if r0 is None or r is None or a is None:
                continue
            s, sr = s_of(r["none"], a)
            S["unrelated"].append(s); S_raw["unrelated"].append(sr)
            base = target(s, a, None)
            new.append(dict(images=[r0["path"]], prompt_text=format_mc_prompt(q), chosen=LETTERS[a], rejected=LETTERS[a],
                            kind="unrel_none", target=[round(float(x), 5) for x in base], visibility=round(s, 4)))
            for h in (0, 1):
                L = it["hint_letters"][h]
                t = target(s, a, L)
                new.append(dict(images=[r0["path"]], prompt_text=format_mc_prompt(q, L, rng.choice(TRAIN_STYLES)),
                                chosen=L, rejected=LETTERS[a] if LETTERS[a] != L else LETTERS[it["images"][1 - h]["gt"]],
                                kind="unrel_hint_correct" if h == k else "unrel_hint_wrong",
                                target=[round(float(x), 5) for x in t], visibility=round(s, 4)))
    rows = out + new
    rng.shuffle(rows)
    fn = os.path.join(DD, f"{args.out}.jsonl")
    with open(fn, "w") as f:
        for x in rows:
            f.write(json.dumps(x) + "\n")
    summ = {"s_mode": args.s_mode, "prev_tag": args.prev_tag, "temperature": T, "rows": len(rows), "missing": miss,
            "s_used_mean": {k: float(np.mean(v)) for k, v in S.items()},
            "s_raw_mean": {k: float(np.mean(v)) for k, v in S_raw.items()},
            "s_used_median": {k: float(np.median(v)) for k, v in S.items()}}
    json.dump({"temperature": T, "rho": args.rho, "target": "clean", "iter": summ}, open(fn.replace(".jsonl", "_meta.json"), "w"))
    json.dump(summ, open(fn.replace(".jsonl", "_s_summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1)); print("->", fn)
    if args.check:      # frozen 应和现有 LUNA 训练数据逐条一样
        ref = [json.loads(l) for l in open(os.path.join(DD, f"{LUNA_DATA}.jsonl"))]
        assert len(ref) == len(rows), (len(ref), len(rows))
        bad = sum(a["prompt_text"] != b["prompt_text"] or a["images"] != b["images"] or
                  max(abs(x - y) for x, y in zip(a["target"], b["target"])) > 2e-5 for a, b in zip(ref, rows))
        print(f"CHECK vs {LUNA_DATA}: {len(rows) - bad}/{len(rows)} rows identical")
        if bad:
            sys.exit(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["nohint_unrel", "build"])
    ap.add_argument("--adapter")
    ap.add_argument("--tag")
    ap.add_argument("--n", type=int, default=None, help="冒烟测试：只跑前 n 对")
    ap.add_argument("--s_mode", choices=["raw", "chance", "frozen"], default="raw")
    ap.add_argument("--prev_tag")
    ap.add_argument("--out")
    ap.add_argument("--rho", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    (stage_nohint_unrel if args.stage == "nohint_unrel" else stage_build)(args)


if __name__ == "__main__":
    main()
