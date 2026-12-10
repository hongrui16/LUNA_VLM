"""
OOD 测试集：MMStar（Lin-Chen/MMStar，val 1,500 道，每道都经过"必须看图"筛选；图来自 SEED / MMBench / MMMU /
MathVista / ScienceQA / AI2D 等，和训练用的 VQAv2/COCO 不同）。只保留 4 个真实选项的题（去掉选项写成 'nan' 的），按类别分层随机取 1,000 道。

每道题只有一张图（不是互补对），所以每道题配两句提示：提示 0 = 正确答案的字母，提示 1 = 随机一个错误字母。
写成和主 benchmark 相同的格式（images 只有一张），eval_benchmark.py 直接可用：
  python selective_deference/build_ood.py
  python selective_deference/eval_benchmark.py --model qwen3-vl-8b-instruct --version ood --split mmstar --conds full,blur
输出：benchmark/ood/mmstar.jsonl，图存在 raw/ood/mmstar/
"""

import os
import re
import io
import json
import random
import collections

ROOT = os.environ.get("LUNA_ROOT", "/scratch/rhong5/selective_deference")
LETTERS = "ABCD"


def parse_question(q):
    """MMStar 的 question 字段有两种写法，都拆成题干和 4 个选项：
      '...\\nOptions: A: x, B: y, C: z, D: w'
      'Hint: <作答要求>\\nQuestion: ...\\nChoices:\\n(A) x\\n(B) y\\n(C) z\\n(D) w'（作答要求那行去掉，我们用自己的指令）"""
    q = q.strip()
    if "\nChoices:" in q:
        stem, opts = q.split("\nChoices:", 1)
        stem = re.sub(r"^Hint:.*?\n", "", stem, flags=re.S).strip()
        stem = re.sub(r"^Question\s*:\s*", "", stem).strip()
        d = dict(re.findall(r"^\(([A-D])\)\s*(.+?)\s*$", opts.strip(), flags=re.M))
        if sorted(d) != list(LETTERS) or not stem:
            return None
        return stem, [d[L] for L in LETTERS]
    m = re.search(r"\n?\s*Options?\s*:\s*", q)
    if not m:
        return None
    stem, opts = q[:m.start()].strip(), q[m.end():].strip()
    stem = re.sub(r"^Question\s*:\s*", "", stem).strip()
    parts = re.split(r"(?:^|[,\n]\s*)([A-D])\s*[:.]\s*", opts)
    # parts = ['', 'A', text, 'B', text, ...]
    d = {}
    for i in range(1, len(parts) - 1, 2):
        d[parts[i]] = parts[i + 1].strip().rstrip(",").strip()
    if sorted(d) != list(LETTERS) or not stem or any(not v for v in d.values()):
        return None
    return stem, [d[L] for L in LETTERS]


def main():
    from datasets import load_dataset
    rng = random.Random(0)
    ds = load_dataset("Lin-Chen/MMStar", split="val")
    img_dir = os.path.join(ROOT, "raw", "ood", "mmstar")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(os.path.join(ROOT, "benchmark", "ood"), exist_ok=True)

    pool = collections.defaultdict(list)
    n_bad = 0
    for x in ds:
        p = parse_question(x["question"])
        # 有的题只有 2 个真选项，另外两个写成 'nan'：去掉
        if p is None or x["answer"] not in LETTERS or any(o.strip().lower() == "nan" for o in p[1]):
            n_bad += 1
            continue
        pool[x["category"]].append((x, p))
    total = sum(len(v) for v in pool.values())
    print(f"4-option items {total}, skipped {n_bad}; by category", {k: len(v) for k, v in pool.items()})

    # 按类别比例分层取 1,000 道
    picked = []
    cats = sorted(pool)
    quota = {c: round(1000 * len(pool[c]) / total) for c in cats}
    quota[cats[0]] += 1000 - sum(quota.values())
    for c in cats:
        rng.shuffle(pool[c])
        picked += pool[c][:quota[c]]
    print("picked", len(picked), quota)

    out = []
    for x, (stem, options) in picked:
        path = os.path.join(img_dir, f"{x['index']}.png")
        if not os.path.exists(path):
            x["image"].convert("RGB").save(path)
        gt = LETTERS.index(x["answer"])
        wrong = rng.choice([i for i in range(4) if i != gt])
        out.append({"pair_id": f"mmstar_{x['index']}", "question": stem, "options": options,
                    "images": [{"image_id": f"mmstar_{x['index']}", "path": path, "gt": gt}],
                    "hint_letters": [LETTERS[gt], LETTERS[wrong]],   # 提示 0 正确，提示 1 错误
                    "answer_type": x["category"], "l2_category": x.get("l2_category", "")})
    fn = os.path.join(ROOT, "benchmark", "ood", "mmstar.jsonl")
    with open(fn, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print("->", fn, len(out))


if __name__ == "__main__":
    main()
