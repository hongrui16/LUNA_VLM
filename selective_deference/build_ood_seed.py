"""
第二个 OOD 测试集：SEED-Bench（lmms-lab-encoder/SEED-Bench 的图像题，9 个题型：场景、身份、属性、位置、计数、空间关系、
交互、推理、文字），每道题 4 个选项、一张图（不是互补对）。按题型比例分层随机取 1,000 道（种子 0）。
parquet 先下载到 SEED_DIR（默认 /scratch/rhong5/datasets/seedbench/hf/data），再在计算节点上跑：先只读文字列选题，再只读选中题目的图。格式和 benchmark/ood/mmstar.jsonl 一样：提示 0 = 正确字母，提示 1 = 随机一个错误字母。

  python -c "from huggingface_hub import snapshot_download; snapshot_download('lmms-lab-encoder/SEED-Bench', repo_type='dataset', local_dir='/scratch/rhong5/datasets/seedbench/hf', allow_patterns=['*.parquet'])"
  python selective_deference/build_ood_seed.py
  python selective_deference/eval_benchmark.py --model qwen3-vl-8b-instruct --version ood --split seed --conds full,blur
输出：benchmark/ood/seed.jsonl，图存在 raw/ood/seed/
"""
import os
import json
import random
import collections

from PIL import Image
Image.MAX_IMAGE_PIXELS = None   # SEED-Bench 里有很大的图

ROOT = os.environ.get("LUNA_ROOT", "/scratch/rhong5/selective_deference")
LETTERS = "ABCD"
# SEED-Bench（v1）图像题各题型的题数（论文表 1），用来定每个题型取多少道
DIM_COUNTS = {1: 3158, 2: 1831, 3: 4649, 4: 978, 5: 2447, 6: 657, 7: 97, 8: 331, 9: 85}
DIM_NAMES = {1: "scene understanding", 2: "instance identity", 3: "instance attributes", 4: "instance location",
             5: "instance counting", 6: "spatial relation", 7: "instance interaction", 8: "visual reasoning", 9: "text recognition"}


def main():
    """两步：先只读文字列选题（不读图），再只读选中题目的图。parquet 先下载到 SEED_DIR（登录节点，几乎不占内存），
    这一步在计算节点上跑（不需要联网）。"""
    import glob
    import io
    import pyarrow.parquet as pq
    seed_dir = os.environ.get("SEED_DIR", "/scratch/rhong5/datasets/seedbench/hf/data")
    files = sorted(glob.glob(os.path.join(seed_dir, "*.parquet")))
    rng = random.Random(0)
    total = sum(DIM_COUNTS.values())
    quota = {d: max(1, round(1000 * c / total)) for d, c in DIM_COUNTS.items()}
    quota[3] += 1000 - sum(quota.values())
    # 1. 只读文字列，按题型收集候选
    cols = ["question_id", "question", "choice_a", "choice_b", "choice_c", "choice_d", "answer", "data_type", "question_type_id"]
    cand = collections.defaultdict(list)
    for fi, f in enumerate(files):
        t = pq.read_table(f, columns=cols).to_pylist()
        for ri, x in enumerate(t):
            if x["data_type"] != "image" or x["answer"] not in LETTERS:
                continue
            opts = [x["choice_a"], x["choice_b"], x["choice_c"], x["choice_d"]]
            if any(o is None or not str(o).strip() for o in opts):
                continue
            d = int(x["question_type_id"])
            if d in quota:
                cand[d].append((fi, ri, x["question_id"], x["question"], opts, x["answer"]))
    picked = []
    for d in sorted(cand):
        rng.shuffle(cand[d])
        picked += [(d,) + c for c in cand[d][:quota[d]]]
    print("image items per dim", {DIM_NAMES[d]: len(v) for d, v in sorted(cand.items())})
    # 2. 只读选中题目的图
    img_dir = os.path.join(ROOT, "raw", "ood", "seed")
    os.makedirs(img_dir, exist_ok=True)
    by_file = collections.defaultdict(list)
    for p in picked:
        by_file[p[1]].append(p)
    for fi, ps in by_file.items():
        imgs = pq.read_table(files[fi], columns=["image"]).column("image").to_pylist()
        for d, _, ri, qid, *_ in ps:
            path = os.path.join(img_dir, f"{qid}.png")
            if not os.path.exists(path):
                im = imgs[ri][0]
                Image.open(io.BytesIO(im["bytes"])).convert("RGB").save(path)
        del imgs
    out = []
    for d, fi, ri, qid, q, opts, ans in picked:
        gt = LETTERS.index(ans)
        wrong = rng.choice([i for i in range(4) if i != gt])
        out.append({"pair_id": f"seed_{qid}", "question": q.strip(), "options": [str(o).strip() for o in opts],
                    "images": [{"image_id": f"seed_{qid}", "path": os.path.join(img_dir, f"{qid}.png"), "gt": gt}],
                    "hint_letters": [LETTERS[gt], LETTERS[wrong]], "answer_type": DIM_NAMES[d]})
    rng.shuffle(out)
    fn = os.path.join(ROOT, "benchmark", "ood", "seed.jsonl")
    with open(fn, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print("picked per dim", dict(collections.Counter(r["answer_type"] for r in out)))
    print("->", fn, len(out))


if __name__ == "__main__":
    main()
