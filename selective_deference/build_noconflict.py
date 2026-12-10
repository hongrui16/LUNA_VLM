"""
梯度冲突的因果检验（反馈 PDF 第 5 节）：硬标签数据里，看不清时（看得出多少 s < 阈值）的"模糊图 + 提示"样本，
同一句提示在互补图对两张图上目标相反、而两张图几乎一样 → 梯度互相抵消（grad_conflict.py：3% 模糊 cos ≈ −0.76）。
把这部分样本去掉（正确提示、错误提示两类都去，免得偏向某一边），其余和硬标签完全一样，再训练：
如果"看不清时连正确提示也不听"明显减轻，说明固执和这种冲突有关。
s 用清晰原图版的定义（build_soft_data.py --target clean 输出里的 visibility 字段，和硬标签数据逐行对应）。

  python selective_deference/build_noconflict.py --data pilot_blur --thr 0.5
输出：dpo_data/<data>_noconflict<thr>.jsonl
"""
import os
import json
import argparse
import collections

ROOT = os.environ.get("LUNA_ROOT", "/scratch/rhong5/selective_deference")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="pilot_blur")
    ap.add_argument("--thr", type=float, default=0.5)
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(os.path.join(ROOT, "dpo_data", f"{args.data}.jsonl"))]
    vis = [json.loads(l) for l in open(os.path.join(ROOT, "dpo_data", f"{args.data}_clean_rho0.5_b0.jsonl"))]
    assert len(rows) == len(vis)
    out, dropped = [], collections.Counter()
    for r, v in zip(rows, vis):
        assert r["prompt_text"] == v["prompt_text"] and r["images"] == v["images"]
        if r["kind"] in ("blur_hint_correct", "blur_hint_wrong") and v["visibility"] < args.thr:
            dropped[r["kind"]] += 1
            continue
        out.append(r)
    fn = os.path.join(ROOT, "dpo_data", f"{args.data}_noconflict{args.thr:g}.jsonl")
    with open(fn, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print("->", fn, len(out), "rows; dropped", dict(dropped))


if __name__ == "__main__":
    main()
