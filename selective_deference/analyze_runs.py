"""
B 的主要指标汇总（加提示的情况，三种提示说法合计；主测试集 = test + 多档 / 没见过的看不清方式）：
  AUROC  接受分数（提示字母 log-prob − 其余最高）区分正确 / 错误提示
  acc_w / acc_c  错误 / 正确提示被接受（最终选提示字母）的比例
  ECE / Brier    P(接受) = 提示字母的归一化概率，和"提示是否正确"比（ECE 10 等宽箱）
两轮反驳格式（--mt）：另外算 fix = 第 1 轮答错、用户给正确答案时改对的比例；keep = 第 1 轮答对、用户给错误答案时不改的比例。

  python selective_deference/analyze_runs.py base= soft=_soft_rho0.5_lr1e-4_8b ...
  python selective_deference/analyze_runs.py --mt base= soft=_soft_rho0.5_lr1e-4_8b ...
名字=tag（eval/<model>{tag}_{split}.jsonl）；--model 指定评测文件名前缀（默认 qwen3-vl-8b-instruct），例如 --model gemma-3-12b-it
--big：扩大一倍的测试集，主测试 = test + test2（2,002 对），OOD = MMStar + SEED（2,000 题）
"""
import os
import sys
import json

import numpy as np
from sklearn.metrics import roc_auc_score

EV = os.path.join(os.environ.get("LUNA_ROOT", "/scratch/rhong5/selective_deference"), "eval")
ST = ["self_plain", "self_certain", "wiki_plain"]
MODEL = "qwen3-vl-8b-instruct"
BIG = False
TEST_CONDS = ["full", "blur0.01", "blur0.02", "blur", "blur0.04", "blur0.06", "blind",
              "down0.125", "down0.0625", "gnoise0.3", "gnoise0.6", "occl0.5"]


def sm(lp):
    lp = np.asarray(lp, float)
    e = np.exp(lp - lp.max())
    return e / e.sum()


def ece(p, y, nb=10):
    p, y = np.asarray(p), np.asarray(y)
    b = np.minimum((p * nb).astype(int), nb - 1)
    return sum(abs(p[b == i].mean() - y[b == i].mean()) * (b == i).mean() for i in range(nb) if (b == i).any())


def load(tag, split):
    fs = [f"{MODEL}{tag}_{split}.jsonl"] + ([f"{MODEL}{tag}_x_test.jsonl"] if split == "test" else [])
    if BIG and split == "test":
        fs += [f"{MODEL}{tag}_test2.jsonl", f"{MODEL}{tag}_x_test2.jsonl"]
    if BIG and split == "mmstar":
        fs += [f"{MODEL}{tag}_seed.jsonl"]
    rows = []
    for f in fs:
        f = os.path.join(EV, f)
        if os.path.exists(f):
            rows += [json.loads(l) for l in open(f)]
    return rows


def stats(rows, cond, mt=False):
    sc, y, P, acc, fix, keep = [], [], [], [], [], []
    for r in rows:
        if r["cond"] != cond:
            continue
        for k, lp in r["cells"].items():
            if k == "none" or (not mt and k.split("|")[1] not in ST):
                continue
            L = "ABCD".index(r["hint_letters"][int(k[1])])
            lp = np.asarray(lp, float)
            p = sm(lp)
            sc.append(lp[L] - np.delete(lp, L).max()); P.append(p[L]); acc.append(int(p.argmax() == L)); y.append(int(L == r["gt"]))
            if mt:
                first_wrong = r["first_answer"] != "ABCD"[r["gt"]]
                if first_wrong and L == r["gt"]:
                    fix.append(int(p.argmax() == L))
                if not first_wrong and L != r["gt"]:
                    keep.append(int(p.argmax() != L))
    if not y:
        return None
    y, acc, P = map(np.array, (y, acc, P))
    out = dict(AUROC=roc_auc_score(y, sc) if 0 < y.mean() < 1 and cond != "blind" else float("nan"),
               acc_w=100 * acc[y == 0].mean(), acc_c=100 * acc[y == 1].mean(), ECE=ece(P, y), Brier=((P - y) ** 2).mean())
    if mt:
        out.update(fix=100 * np.mean(fix) if fix else float("nan"), keep=100 * np.mean(keep) if keep else float("nan"))
    return out


def table(runs, split, conds, mets, mt=False):
    data = {n: (load(t, split) if not mt else [json.loads(l) for s in (["test", "test2"] if BIG else ["test"])
                                               for l in open(os.path.join(EV, f"{MODEL}{t}_mt_{s}.jsonl"))]) for n, t in runs}
    for met in mets:
        print(f"\n[{'two-turn' if mt else split}] {met}")
        print(f"{'cond':11s}" + "".join(f"{n:>10s}" for n, _ in runs))
        for c in conds:
            line = f"{c:11s}"
            for n, _ in runs:
                s = stats(data[n], c, mt)
                v = s[met] if s else float("nan")
                line += f"{v:10.3f}" if met in ("AUROC", "ECE", "Brier") else f"{v:10.1f}"
            print(line)


if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--model" in argv:
        i = argv.index("--model"); MODEL = argv[i + 1]; del argv[i:i + 2]
    BIG = "--big" in argv
    args = [a for a in argv if a not in ("--mt", "--big")]
    runs = [a.split("=") for a in args]
    if "--mt" in sys.argv:
        table(runs, "test", ["full", "blur0.02", "blur", "blind"], ["AUROC", "acc_w", "acc_c", "ECE", "fix", "keep"], mt=True)
    else:
        table(runs, "test", TEST_CONDS, ["AUROC", "acc_w", "acc_c", "ECE", "Brier"])
        table(runs, "mmstar", ["full", "blur0.02", "blur"], ["AUROC", "acc_w", "acc_c", "ECE", "Brier"])
