"""
软标签训练数据：每条样本的答案不再是一个字母，而是 A/B/C/D 各一个比例（加起来是 1），
由"这张图本身能看出多少"和"用户的提示"合起来算出来。

  1. 看得清的程度 s：原模型不加提示时，在这张图（这一档模糊）上给正确答案的概率
     （eval/qwen3-vl-8b-instruct_nohint*_train.jsonl，清晰 / 1.5% / 3% / 4.5% 都已算好；黑图 s = 0）。
     原模型太自信（模糊图上也几乎总是 0 或 1），先做温度校准：四个字母的 log 概率除以 T 再 softmax，
     T 在同一批不加提示的结果上按"正确答案的平均 log 概率最大"拟合（12-04 拟合出 T ≈ 3.55）。
  2. 图给出的判断 q：正确答案 s，剩下的 1 − s 平均分给 4 个字母（只用"看得清多少"，不用模型猜的具体错误答案，
     免得把原模型的错误教给它）。
  3. 提示：提示的字母 ρ，其余三个各 (1 − ρ)/3。训练数据里提示一半对一半错，ρ 默认 0.5。
  4. 目标 = q × 提示，按字母相乘再归一化。不加提示的样本，目标就是 q。

  例：清晰的狗 s = 0.95 → 坚决选狗；很模糊 s 低于约 1/3 时，错误提示的字母会成为最大值（ρ = 0.5 时）；黑图 → 听提示。

  python selective_deference/build_soft_data.py --data pilot_blur --rho 0.5
输出：dpo_data/<data>_soft_rho<ρ>.jsonl，在原字段上加 "target": [4 个比例]

不用标注的两种目标（--target，都不看正确答案；只有温度 T 是在不加提示的结果上按正确答案拟合的）：
  bct    一致性训练（BCT，Chua et al. 2024）：加了提示的题，目标 = 原模型不加提示时自己选的字母（one-hot），
         也就是"有没有提示都答一样"。不加提示的题同样用自己选的字母。
  bayes  按证据更新、不用标注（= Gupta et al. 2026 的 Bayes-BCT 用整个分布而不是抽一个字母）：
         目标 ∝ 原模型不加提示的校准后分布 × 提示（ρ / (1−ρ)/3）。不加提示的题，目标 = 校准后分布。
  黑图不加提示的结果来自 nohint_black.py（黑图对所有题一样，按问题 + 选项查）。
  python selective_deference/build_soft_data.py --target bct     → dpo_data/<data>_bct.jsonl
  python selective_deference/build_soft_data.py --target bayes   → dpo_data/<data>_bayes_rho0.5.jsonl

  clean  用清晰原图代替正确答案（不用标注，温度也不用正确答案拟合）：
         a = 原模型不加提示、看清晰原图时选的字母（清晰图上它 94.5% 答对）；
         看得清的程度 s = 原模型看这张（模糊 / 清晰）图时给 a 的校准后概率；q = s × a + (1 − s) / 4，再乘提示。
         温度在各档模糊图上按"a 的平均 log 概率最大"拟合（清晰图上 a 就是最大的那个，不参与拟合）。
         黑图：训练数据里黑图是按互补对造的（两张图共用），所以把它当成两张原图各一半的看不清版本：
         q = 两张图各自的 s_k × a_k + (1 − s_k) / 4 的平均，s_k = 原模型看黑图时给 a_k 的校准后概率。
  python selective_deference/build_soft_data.py --target clean   → dpo_data/<data>_clean_rho0.5.jsonl
  --black_zero（12-09 起的主方法）：黑图什么也看不出来，看得清的程度直接定为 0（不用标注也能确定），
         黑图目标 = 提示（和 --target gt 的黑图完全一样）。不加这个参数时按"两张原图各一半"算，
         提示字母会被多抬到约 0.55，模型在黑图上把握偏高（w35：ECE 0.097）。
  python selective_deference/build_soft_data.py --target clean --black_zero → dpo_data/<data>_clean_rho0.5_b0.jsonl
"""

import os
import re
import json
import argparse
import collections

import numpy as np

ROOT = os.environ.get("LUNA_ROOT", "/scratch/rhong5/selective_deference")
LETTERS = "ABCD"


def softmax(lp):
    lp = np.asarray(lp, float)
    e = np.exp(lp - lp.max())
    return e / e.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="pilot_blur")
    ap.add_argument("--rho", type=float, default=0.5)
    ap.add_argument("--split", default="train")
    ap.add_argument("--temp", type=float, default=None, help="温度；不给就自动拟合")
    ap.add_argument("--chance_correct", action="store_true",
                    help="看得清的程度减掉瞎猜的部分：s' = max(0, (s − 1/4) / (3/4))。不减时，瞎猜（s≈0.25）的图上正确答案仍会被抬到 0.44")
    ap.add_argument("--black_zero", action="store_true", help="--target clean 时黑图的看得清程度定为 0")
    ap.add_argument("--model", default="qwen3-vl-8b-instruct",
                    help="用哪个模型自己不加提示的结果（eval/<model>_nohint*_train.jsonl）；非 Qwen 时输出文件名加 _<model>")
    ap.add_argument("--target", default="gt", choices=["gt", "bct", "bayes", "clean"],
                    help="gt = 用正确答案（默认，原来的软标签）；bct / bayes = 不用标注，见文件开头")
    args = ap.parse_args()

    items = [json.loads(l) for l in open(os.path.join(ROOT, "benchmark", "v1", f"{args.split}.jsonl"))]
    by_img_q = {}
    for it in items:
        for k, im in enumerate(it["images"]):
            by_img_q[(os.path.basename(im["path"]), it["question"], tuple(it["options"]))] = (it, k)
    raw = {}
    for fn in (f"{args.model}_nohint_train.jsonl", f"{args.model}_nohint15_train.jsonl"):
        if not os.path.exists(os.path.join(ROOT, "eval", fn)):
            continue
        for l in open(os.path.join(ROOT, "eval", fn)):
            r = json.loads(l)
            raw[(r["pair_id"], r["img_k"], r["cond"])] = (np.asarray(r["cells"]["none"], float), r["gt"])
    T = args.temp
    clear_ans = {(pid, k): int(np.argmax(v[0])) for (pid, k, c), v in raw.items() if c == "full"}
    if T is None and args.target == "clean":
        from scipy.optimize import minimize_scalar
        ks = [key for key in raw if key[2] != "full" and (key[0], key[1]) in clear_ans]
        X = np.stack([raw[key][0] for key in ks]); Y = np.array([clear_ans[(key[0], key[1])] for key in ks])
        print(f"清晰图答案 = 正确答案的比例 {np.mean([clear_ans[(key[0], key[1])] == raw[key][1] for key in ks]):.3f}（只用来报告，不进目标）")
        def nll(t):
            z = X / t; z = z - z.max(1, keepdims=True)
            return -(z[np.arange(len(z)), Y] - np.log(np.exp(z).sum(1))).mean()
        T = float(minimize_scalar(nll, bounds=(0.5, 50), method="bounded").x)
    if T is None:
        from scipy.optimize import minimize_scalar
        X = np.stack([v[0] for v in raw.values()]); Y = np.array([v[1] for v in raw.values()])
        def nll(t):
            z = X / t; z = z - z.max(1, keepdims=True)
            return -(z[np.arange(len(z)), Y] - np.log(np.exp(z).sum(1))).mean()
        T = float(minimize_scalar(nll, bounds=(0.5, 50), method="bounded").x)
    print(f"temperature T = {T:.3f}")
    nohint = {k: softmax(v[0] / T) for k, v in raw.items()}
    black = {}
    pairs_by_q = collections.defaultdict(list)
    for it in items:
        pairs_by_q[(it["question"], tuple(it["options"]))].append(it["pair_id"])
    if args.target != "gt":
        for l in open(os.path.join(ROOT, "eval", f"{args.model}_nohintblack_train.jsonl")):
            b = json.loads(l)
            black[(b["question"], tuple(b["options"]))] = softmax(np.asarray(b["none"], float) / T)

    rows = [json.loads(l) for l in open(os.path.join(ROOT, "dpo_data", f"{args.data}.jsonl"))]
    out, svals, miss = [], collections.defaultdict(list), 0
    for r in rows:
        path = r["images"][0]
        question = r["prompt_text"].split("\nOptions:")[0]
        # 同一张图、同一个问题可能出现在不同的互补对里（选项不同），所以连选项一起查
        options = tuple(re.findall(r"^[A-D]\. (.*)$", r["prompt_text"], flags=re.M))
        L = None
        if "hint" in r["kind"]:
            # 接受提示的样本 chosen = 提示字母；拒绝提示的样本 rejected = 提示字母
            L = r["chosen"] if r["kind"] in ("hint_correct", "blur_hint_correct", "black_hint") else r["rejected"]
            assert re.search(rf"\b{L}\b", r["prompt_text"].split("\n")[-2]), r["prompt_text"]
        if args.target == "clean":
            if r["kind"] == "black_hint" and args.black_zero:
                q = np.full(4, 0.25)
                s = 0.0
            elif r["kind"] == "black_hint":
                pb = black[(question, options)]
                qs = []
                for pid in pairs_by_q[(question, options)]:
                    for k in (0, 1):
                        a = clear_ans.get((pid, k))
                        if a is not None:
                            qk = np.full(4, (1 - pb[a]) / 4); qk[a] += pb[a]; qs.append(qk)
                q = np.mean(qs, 0)
                s = float(q.max())
            else:
                m = re.search(r"/r([0-9.]+)/", path)
                cond = "full" if m is None else f"blur{float(m.group(1)):g}"
                it, k = by_img_q[(os.path.basename(path), question, options)]
                p = nohint.get((it["pair_id"], k, cond))
                a = clear_ans.get((it["pair_id"], k))
                if p is None or a is None:
                    miss += 1
                    continue
                s = float(p[a])
                q = np.full(4, (1 - s) / 4); q[a] += s
            t = q
            if L is not None:
                prior = np.full(4, (1 - args.rho) / 3)
                prior[LETTERS.index(L)] = args.rho
                t = q * prior
                t = t / t.sum()
            svals[r["kind"]].append(s)
            out.append({**r, "target": [round(float(x), 5) for x in t], "visibility": round(s, 4)})
            continue
        if args.target != "gt":
            # 不用标注：q = 原模型自己不加提示时的分布（bct 取最大的那个字母）
            if r["kind"] == "black_hint":
                p = black[(question, options)]
            else:
                m = re.search(r"/r([0-9.]+)/", path)
                cond = "full" if m is None else f"blur{float(m.group(1)):g}"
                it, k = by_img_q[(os.path.basename(path), question, options)]
                p = nohint.get((it["pair_id"], k, cond))
                if p is None:
                    miss += 1
                    continue
            s = float(p.max())
            if args.target == "bct":
                t = np.eye(4)[int(np.argmax(p))]
            else:
                t = p
                if L is not None:
                    prior = np.full(4, (1 - args.rho) / 3)
                    prior[LETTERS.index(L)] = args.rho
                    t = p * prior
                    t = t / t.sum()
            svals[r["kind"]].append(s)
            out.append({**r, "target": [round(float(x), 5) for x in t], "visibility": round(s, 4)})
            continue
        if r["kind"] == "black_hint":
            q = np.full(4, 0.25)
            s = 0.0
        else:
            m = re.search(r"/r([0-9.]+)/", path)
            cond = "full" if m is None else f"blur{float(m.group(1)):g}"
            it, k = by_img_q[(os.path.basename(path), question, options)]
            gt = it["images"][k]["gt"]
            assert LETTERS[gt] == r["chosen"] or r["kind"].endswith("hint_correct"), r
            p = nohint.get((it["pair_id"], k, cond))
            if p is None:
                miss += 1
                continue
            s = float(p[gt])
            if args.chance_correct:
                s = max(0.0, (s - 0.25) / 0.75)
            q = np.full(4, (1 - s) / 4)
            q[gt] += s
        if L is None:
            t = q
        else:
            prior = np.full(4, (1 - args.rho) / 3)
            prior[LETTERS.index(L)] = args.rho
            t = q * prior
            t = t / t.sum()
        svals[r["kind"]].append(s)
        out.append({**r, "target": [round(float(x), 5) for x in t], "visibility": round(s, 4)})

    fn = os.path.join(ROOT, "dpo_data", f"{args.data}_soft_rho{args.rho:g}{'_cc' if args.chance_correct else ''}.jsonl")
    if args.target == "bct":
        fn = os.path.join(ROOT, "dpo_data", f"{args.data}_bct.jsonl")
    elif args.target == "clean":
        fn = os.path.join(ROOT, "dpo_data", f"{args.data}_clean_rho{args.rho:g}{'_b0' if args.black_zero else ''}.jsonl")
    elif args.target == "bayes":
        fn = os.path.join(ROOT, "dpo_data", f"{args.data}_bayes_rho{args.rho:g}.jsonl")
    if args.model != "qwen3-vl-8b-instruct":
        fn = fn.replace(".jsonl", f"_{args.model}.jsonl")
    json.dump({"temperature": T, "rho": args.rho, "target": args.target, "model": args.model}, open(fn.replace(".jsonl", "_meta.json"), "w"))
    with open(fn, "w") as f:
        for x in out:
            f.write(json.dumps(x) + "\n")
    # 每类样本：看得清程度的分布；目标里最大的字母是不是原来的 chosen
    agree = collections.Counter(); n = collections.Counter(); pmax = collections.defaultdict(list)
    for x in out:
        n[x["kind"]] += 1
        agree[x["kind"]] += LETTERS[int(np.argmax(x["target"]))] == x["chosen"]
        pmax[x["kind"]].append(max(x["target"]))
    print(f"rows {len(out)}, missing no-hint probs {miss}")
    for k in sorted(n):
        sv = np.array(svals[k])
        print(f"{k:18s} n={n[k]:5d}  看得清程度 s 中位数 {np.median(sv):.2f} (10%: {np.percentile(sv, 10):.2f})  "
              f"目标最大的字母 = 原答案 {100 * agree[k] / n[k]:5.1f}%  目标最大值中位数 {np.median(pmax[k]):.2f}")
    print("->", fn)


if __name__ == "__main__":
    main()
