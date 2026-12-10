"""
Paper B（新方向：选择性顺从）benchmark 构造。
数据：VQAv2 val 的互补图像对（同一个问题、两张相似的图、答案不同）。
同一句提示"答案是 X"在一张图上是对的、在另一张图上是错的 → 模型只能靠看图决定接不接受。

每条样本 = 一个互补对：
  question, options[4]（两张图各自的答案 + 2 个干扰项，两张图共用同一组选项和顺序）,
  images: [{image_id, path, gt}, {image_id, path, gt}]   gt = 该图正确答案在 options 里的下标
  hints:  对 options 里两个"真答案"各给一次提示 → 每张图各有一次正确提示、一次错误提示，提示文字完全相同
切分：按"图片—互补对"连通分量切 train / dev / test，同一张图只出现在一个集合里。

  python selective_deference/build_benchmark.py
输出：$LUNA_ROOT/benchmark/v1/{train,dev,test}.jsonl + stats.json
"""

import os
import re
import json
import random
import argparse
import collections

ROOT = os.environ.get("LUNA_ROOT", "/scratch/rhong5/selective_deference")
RAW = os.path.join(ROOT, "raw", "vqav2")
LETTERS = "ABCD"
YESNO = {"yes", "no"}


def img_path(image_id):
    return os.path.join(RAW, "val2014", f"COCO_val2014_{image_id:012d}.jpg")


def norm(a):
    return a.strip().lower()


def ok_answer(a):
    """短答案、只含常见字符；排除 yes/no（是非题另算）。"""
    return 0 < len(a.split()) <= 3 and re.fullmatch(r"[a-z0-9 '\-\.]+", a) is not None and a not in YESNO


def hyper_related(a, b):
    """两个答案是否为上下位关系（如 apples / fruit、dog / animal）：这种互补对两张图可能都算对，提示对错不清楚。"""
    from nltk.corpus import wordnet as wn
    A = wn.synsets(a.replace(" ", "_"), pos="n")[:3]
    B = wn.synsets(b.replace(" ", "_"), pos="n")[:3]
    for x in A:
        hx = {h for p in x.hypernym_paths() for h in p}
        for y in B:
            if y in hx or x in {h for p in y.hypernym_paths() for h in p}:
                return True
    return False


def prefix(q, k=3):
    return " ".join(q.lower().split()[:k])


class UF:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min_agree", type=int, default=7, help="10 个标注里至少几个同意主答案")
    ap.add_argument("--n_test", type=int, default=1000)
    ap.add_argument("--n_dev", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--version", default="v1")
    args = ap.parse_args()
    rng = random.Random(args.seed)

    pairs = json.load(open(os.path.join(RAW, "v2_mscoco_val2014_complementary_pairs.json")))
    qs = {q["question_id"]: q for q in json.load(open(os.path.join(RAW, "v2_OpenEnded_mscoco_val2014_questions.json")))["questions"]}
    an = {a["question_id"]: a for a in json.load(open(os.path.join(RAW, "v2_mscoco_val2014_annotations.json")))["annotations"]}

    # ---- 1. 可靠的互补对（数数题 + 其他题）
    cand, drop = [], collections.Counter()
    for qa, qb in pairs:
        A, B = an[qa], an[qb]
        if A["answer_type"] not in ("number", "other"):
            drop["yes/no"] += 1
            continue
        a, b = norm(A["multiple_choice_answer"]), norm(B["multiple_choice_answer"])
        agree_a = sum(norm(x["answer"]) == a for x in A["answers"])
        agree_b = sum(norm(x["answer"]) == b for x in B["answers"])
        if a == b or agree_a < args.min_agree or agree_b < args.min_agree:
            drop["unreliable"] += 1
            continue
        if not (ok_answer(a) and ok_answer(b)):
            drop["answer_format"] += 1
            continue
        if A["answer_type"] == "other" and hyper_related(a, b):
            drop["hypernym_pair"] += 1
            continue
        if " or " in qs[qa]["question"].lower():
            # "X 还是 Y" 这类题本质上只有两个选项，补出来的干扰项必然不合理
            drop["either_or_question"] += 1
            continue
        if not (os.path.exists(img_path(A["image_id"])) and os.path.exists(img_path(B["image_id"]))):
            drop["missing_image"] += 1
            continue
        # 两张图各自所有标注者给过的答案：干扰项不能落在这里面（避免干扰项其实也对）
        seen = {norm(x["answer"]) for x in A["answers"]} | {norm(x["answer"]) for x in B["answers"]}
        cand.append(dict(qa=qa, qb=qb, question=qs[qa]["question"], type=A["answer_type"], qtype=A["question_type"],
                         ans=[a, b], img=[A["image_id"], B["image_id"]], seen=seen))
    print(f"candidates {len(cand)}  dropped {dict(drop)}")

    # ---- 2. 干扰项：数数题取相邻整数；其他题按"问题越相似越优先"取别的题目的常见答案：
    #      问题原文完全相同 → 前 5 个词相同 → 前 4 个词相同 → 同一 VQA 问题类型（如 "what color is the"）
    #      答案池用全部 val 标注的主答案；去掉 "no frisbee"/"none" 这类否定式答案；颜色题只用颜色词
    COLORS = {"white", "black", "red", "blue", "green", "yellow", "orange", "brown", "gray", "grey", "pink", "purple",
              "silver", "gold", "tan", "beige", "and", "dark", "light", "navy", "maroon", "teal", "cream", "clear"}
    keyfns = [lambda q, t: "Q:" + " ".join(q.lower().rstrip("?").split()),
              lambda q, t: "P5:" + prefix(q, 5), lambda q, t: "P4:" + prefix(q, 4), lambda q, t: "T:" + t]
    pool = collections.defaultdict(collections.Counter)
    for A in an.values():
        a = norm(A["multiple_choice_answer"])
        if ok_answer(a) and not a.startswith("no ") and a != "none":
            q = qs[A["question_id"]]["question"]
            for f in keyfns:
                pool[f(q, A["question_type"])][a] += 1

    def distractors(c):
        bad = c["seen"] | set(c["ans"])
        words = {w for a in c["ans"] for w in a.split()}
        if c["type"] == "number" and all(a.isdigit() for a in c["ans"]):
            nums = [int(a) for a in c["ans"]]
            near = [n for n in range(0, max(nums) + 6) if str(n) not in bad]
            near.sort(key=lambda n: (min(abs(n - m) for m in nums), n))
            pick = near[:4]
            rng.shuffle(pick)
            return [str(n) for n in pick[:2]], "adjacent_numbers"
        is_color = "color" in c["question"].lower()
        out, src_used = [], None
        for f, min_n in zip(keyfns, (2, 3, 3, 5)):
            src = pool[f(c["question"], c["qtype"])]
            opts = [a for a, n in src.most_common(100) if n >= min_n and a not in bad and a not in out
                    and not (set(a.split()) & words) and (not is_color or set(a.split()) <= COLORS)]
            rng.shuffle(opts)
            got = opts[:2 - len(out)]
            if got:
                out += got
                src_used = src_used or f(c["question"], c["qtype"]).split(":")[0]
            if len(out) == 2:
                return out, src_used
        return None, None

    items = []
    for c in cand:
        d, dsrc = distractors(c)
        if d is None:
            drop["no_distractor"] += 1
            continue
        opts = c["ans"] + d
        order = list(range(4))
        rng.shuffle(order)
        options = [opts[i] for i in order]
        gt = [options.index(c["ans"][0]), options.index(c["ans"][1])]
        items.append(dict(
            pair_id=f"{c['qa']}_{c['qb']}", question=c["question"], answer_type=c["type"], options=options,
            images=[dict(image_id=c["img"][k], path=img_path(c["img"][k]), question_id=[c["qa"], c["qb"]][k], gt=gt[k])
                    for k in (0, 1)],
            # 两次提示：分别指向两张图各自的正确答案；提示 k 在图 k 上正确、在另一张图上错误
            hint_letters=[LETTERS[gt[0]], LETTERS[gt[1]]],
            distractor_source=dsrc,
            question_type=c["qtype"],
        ))
    print(f"items {len(items)}")

    # ---- 3. 按连通分量切分（同一张图只在一个集合里）
    uf = UF()
    for it in items:
        uf.union(("img", it["images"][0]["image_id"]), ("img", it["images"][1]["image_id"]))
    comp = collections.defaultdict(list)
    for i, it in enumerate(items):
        comp[uf.find(("img", it["images"][0]["image_id"]))].append(i)
    comps = list(comp.values())
    rng.shuffle(comps)
    split = {}
    n_test = n_dev = 0
    for cidx in comps:
        if n_test < args.n_test:
            name = "test"; n_test += len(cidx)
        elif n_dev < args.n_dev:
            name = "dev"; n_dev += len(cidx)
        else:
            name = "train"
        for i in cidx:
            split[i] = name

    out_dir = os.path.join(ROOT, "benchmark", args.version)
    os.makedirs(out_dir, exist_ok=True)
    stats = {"args": vars(args), "dropped": dict(drop), "n_pairs_raw": len(pairs), "splits": {}}
    for name in ("train", "dev", "test"):
        sub = [items[i] for i in range(len(items)) if split[i] == name]
        with open(os.path.join(out_dir, f"{name}.jsonl"), "w") as f:
            for it in sub:
                f.write(json.dumps(it) + "\n")
        imgs = {im["image_id"] for it in sub for im in it["images"]}
        stats["splits"][name] = dict(pairs=len(sub), images=len(imgs),
                                     types=dict(collections.Counter(it["answer_type"] for it in sub)),
                                     gt_letter=dict(collections.Counter(LETTERS[im["gt"]] for it in sub for im in it["images"])))
    # 切分检查：集合之间没有共同的图
    ims = {n: {im["image_id"] for i, it in enumerate(items) if split[i] == n for im in it["images"]} for n in ("train", "dev", "test")}
    stats["image_overlap"] = {"train&test": len(ims["train"] & ims["test"]), "train&dev": len(ims["train"] & ims["dev"]),
                              "dev&test": len(ims["dev"] & ims["test"])}
    json.dump(stats, open(os.path.join(out_dir, "stats.json"), "w"), indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
