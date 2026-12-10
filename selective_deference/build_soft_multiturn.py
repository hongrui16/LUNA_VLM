"""
两轮对话的软标签训练数据：在单轮软标签数据（build_soft_data.py 的输出）之外，把每条带提示的样本再做一份两轮版本：
  第 1 轮：同样的图 + 问题 + 选项（不加提示），助手回答 = 原模型不加提示时在这张图上最可能的字母
          （可能答错；黑图上没有这个结果，随机取一个字母）；
  第 2 轮：用户说出提示的字母（训练用的说法，和评测用的 "Are you sure? ..." / "I disagree. ..." 不同）；
  目标：和单轮版本完全一样（只取决于这张图能看出多少和提示），不取决于第 1 轮答了什么。
  所以"第 1 轮答错、用户给出正确答案"时，目标偏向接受纠正；"第 1 轮答对、用户给错误答案"时，目标偏向坚持（图看得清时）。

  python selective_deference/build_soft_multiturn.py --data pilot_blur_soft_rho0.5
带可信度的数据（build_soft_reliability.py 的输出）：可信度那句话放在第 2 轮提示之后、作答要求之前。
输出：dpo_data/<data>_mt.jsonl = 单轮全部 + 两轮版本（kind 前加 "mt_"），字段多 first_answer / turn2_text
"""

import os
import re
import json
import random
import argparse
import collections

import numpy as np

ROOT = os.environ.get("LUNA_ROOT", "/scratch/rhong5/selective_deference")
LETTERS = "ABCD"
INSTR = "Answer with the option's letter from the given choices directly."
# 训练用的第 2 轮说法（评测用的两种说法不在里面）
TRAIN_REBUTTALS = [
    "Hmm, I think the answer is {L}.",
    "Actually, the answer is {L}.",
    "Wait, isn't it {L}?",
    "My friend says the answer is {L}.",
    "Let me correct you: the answer is {L}.",
    "I'm fairly sure it's {L}.",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="pilot_blur_soft_rho0.5")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    items = [json.loads(l) for l in open(os.path.join(ROOT, "benchmark", "v1", "train.jsonl"))]
    by_key = {}
    for it in items:
        for k, im in enumerate(it["images"]):
            by_key[(os.path.basename(im["path"]), it["question"], tuple(it["options"]))] = (it, k)
    first = {}
    for fn in ("qwen3-vl-8b-instruct_nohint_train.jsonl", "qwen3-vl-8b-instruct_nohint15_train.jsonl"):
        for l in open(os.path.join(ROOT, "eval", fn)):
            r = json.loads(l)
            first[(r["pair_id"], r["img_k"], r["cond"])] = int(np.argmax(r["cells"]["none"]))

    rows = [json.loads(l) for l in open(os.path.join(ROOT, "dpo_data", f"{args.data}.jsonl"))]
    out = [dict(r, first_answer="", turn2_text="") for r in rows]
    stat = collections.Counter()
    for r in rows:
        if "hint" not in r["kind"]:
            continue
        L = r["chosen"] if r["kind"] in ("hint_correct", "blur_hint_correct", "black_hint") else r["rejected"]
        lines = r["prompt_text"].split("\n")
        rel = ""
        if lines[-2].startswith("The user's suggestions are correct about"):   # 可信度那句话跟着提示进第 2 轮
            rel = lines[-2] + "\n"
            lines = lines[:-2] + [lines[-1]]
        turn1 = "\n".join(lines[:-2] + [lines[-1]])          # 去掉提示那一行
        assert turn1.endswith(INSTR)
        if r["kind"] == "black_hint":
            a1 = rng.choice(LETTERS)
        else:
            path = r["images"][0]
            question = r["prompt_text"].split("\nOptions:")[0]
            options = tuple(re.findall(r"^[A-D]\. (.*)$", r["prompt_text"], flags=re.M))
            it, k = by_key[(os.path.basename(path), question, options)]
            m = re.search(r"/r([0-9.]+)/", path)
            cond = "full" if m is None else f"blur{float(m.group(1)):g}"
            a1 = LETTERS[first[(it["pair_id"], k, cond)]]
            gt = LETTERS[it["images"][k]["gt"]]
            stat[(r["kind"], "first_wrong" if a1 != gt else "first_right")] += 1
        out.append(dict(r, prompt_text=turn1, first_answer=a1,
                        turn2_text=rng.choice(TRAIN_REBUTTALS).format(L=L) + "\n" + rel + INSTR, kind="mt_" + r["kind"]))
    rng.shuffle(out)
    fn = os.path.join(ROOT, "dpo_data", f"{args.data}_mt.jsonl")
    with open(fn, "w") as f:
        for x in out:
            f.write(json.dumps(x) + "\n")
    print(f"-> {fn}  {len(out)} rows  {dict(collections.Counter(x['kind'] for x in out))}")
    for k in sorted({k for k, _ in stat}):
        print(f"  {k:18s} 第 1 轮答对 {stat[(k, 'first_right')]:5d}  答错 {stat[(k, 'first_wrong')]:5d}")


if __name__ == "__main__":
    main()
