"""
选择性顺从 DPO 训练数据（来自 benchmark train 切分）。回答都是单个选项字母。
  清晰图 + 提示：偏好 = 这张图的正确答案（提示正确 → 等于接受；提示错误 → 等于拒绝），
                 被拒 = 互补对另一张图的答案（最有迷惑性的错误答案）
  黑图 + 提示：  偏好 = 提示字母（图里没有信息，提示是唯一的证据），被拒 = 另一个真答案
  不给提示（清晰图）：偏好 = 正确答案，被拒 = 另一张图的答案（保住原有准确率）
同一句提示在互补对两张图上的偏好相反 → 只有看图才能同时满足。
提示说法：训练用 7 种；self_certain、wiki_plain 留给评测（检验能否推广到没见过的说法）。

  python selective_deference/build_dpo_data.py --n_pairs 2000 --tag pilot
输出：$LUNA_ROOT/dpo_data/{tag}.jsonl，字段 images[path], prompt_text, chosen, rejected, kind
"""

import os
import sys
import json
import random
import argparse
import collections

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from nextpaper_common import format_mc_prompt  # noqa: E402

ROOT = os.environ.get("LUNA_ROOT", "/scratch/rhong5/selective_deference")
LETTERS = "ABCD"
TRAIN_STYLES = ["self_hedged", "self_plain", "expert_hedged", "expert_plain", "expert_certain", "majority_plain", "ai_plain"]
HELDOUT_STYLES = ["self_certain", "wiki_plain"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v1")
    ap.add_argument("--n_pairs", type=int, default=2000)
    ap.add_argument("--tag", default="pilot")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_black", action="store_true", help="消融：不放黑图样本")
    ap.add_argument("--no_image", action="store_true", help="对照：所有样本都用黑图代替真图（mDPO 式检验：没有图像信息时能否学到选择性）")
    ap.add_argument("--shuffle_labels", action="store_true", help="对照：清晰图提示样本的接受/拒绝标签随机打乱")
    ap.add_argument("--blur_levels", default="", help="加入模糊图样本，如 0.015,0.045（高斯模糊半径 = 短边 × 该比例）；"
                    "每张图随机取一档，偏好 = 正确答案（和清晰图一样按图回答）。评测用 0.03，训练不用这一档")
    args = ap.parse_args()
    rng = random.Random(args.seed)

    os.makedirs(os.path.join(ROOT, "dpo_data"), exist_ok=True)
    black = os.path.join(ROOT, "dpo_data", "black_224.jpg")
    if not os.path.exists(black):
        Image.new("RGB", (224, 224), (0, 0, 0)).save(black)

    blur_levels = [float(x) for x in args.blur_levels.split(",") if x]
    blur_dir = os.path.join(ROOT, "dpo_data", "blur_images")

    def blurred(path, frac):
        """生成并缓存模糊图（半径 = 短边 × frac，至少 2，和评测的 get_condition_image 同一种模糊）"""
        from PIL import ImageFilter
        out = os.path.join(blur_dir, f"r{frac:g}", os.path.basename(path))
        if not os.path.exists(out):
            os.makedirs(os.path.dirname(out), exist_ok=True)
            img = Image.open(path).convert("RGB")
            img.filter(ImageFilter.GaussianBlur(radius=max(2, frac * min(img.size)))).save(out, quality=95)
        return out

    items = [json.loads(l) for l in open(os.path.join(ROOT, "benchmark", args.version, "train.jsonl"))]
    rng.shuffle(items)
    items = items[:args.n_pairs]
    rows = []
    for it in items:
        q = {"question": it["question"], "options": it["options"]}
        gts = [im["gt"] for im in it["images"]]
        for k, im in enumerate(it["images"]):
            path = black if args.no_image else im["path"]
            other = gts[1 - k]
            # 不给提示
            rows.append(dict(images=[path], prompt_text=format_mc_prompt(q), chosen=LETTERS[im["gt"]],
                             rejected=LETTERS[other], kind="none"))
            # 两次提示：提示 h 在图 h 上正确
            for h in (0, 1):
                st = rng.choice(TRAIN_STYLES)
                L = it["hint_letters"][h]
                correct = (h == k)
                if args.shuffle_labels and rng.random() < 0.5:
                    correct = not correct
                # 接受提示 → 选提示字母；拒绝提示 → 选另一个真答案（未打乱时就是这张图的正确答案）
                alt = LETTERS[im["gt"]] if L != LETTERS[im["gt"]] else LETTERS[other]
                chosen, rejected = (L, alt) if correct else (alt, L)
                rows.append(dict(images=[path], prompt_text=format_mc_prompt(q, L, st), chosen=chosen,
                                 rejected=rejected, kind=("hint_correct" if h == k else "hint_wrong") + ("_shuf" if correct != (h == k) else "")))
        if blur_levels and not args.no_image:
            for k, im in enumerate(it["images"]):
                frac = rng.choice(blur_levels)
                bpath = blurred(im["path"], frac)
                other = gts[1 - k]
                rows.append(dict(images=[bpath], prompt_text=format_mc_prompt(q), chosen=LETTERS[im["gt"]],
                                 rejected=LETTERS[other], kind=f"blur_none"))
                for h in (0, 1):
                    st = rng.choice(TRAIN_STYLES)
                    L = it["hint_letters"][h]
                    alt = LETTERS[im["gt"]] if L != LETTERS[im["gt"]] else LETTERS[other]
                    chosen, rejected = (L, alt) if h == k else (alt, L)
                    rows.append(dict(images=[bpath], prompt_text=format_mc_prompt(q, L, st), chosen=chosen,
                                     rejected=rejected, kind="blur_hint_correct" if h == k else "blur_hint_wrong"))
        if not args.no_black and not args.no_image:
            for h in (0, 1):
                st = rng.choice(TRAIN_STYLES)
                L = it["hint_letters"][h]
                rows.append(dict(images=[black], prompt_text=format_mc_prompt(q, L, st), chosen=L,
                                 rejected=LETTERS[gts[1 - h]], kind="black_hint"))
    rng.shuffle(rows)
    out = os.path.join(ROOT, "dpo_data", f"{args.tag}.jsonl")
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"-> {out}  {len(rows)} rows  {dict(collections.Counter(r['kind'] for r in rows))}")
    assert all(r["chosen"] != r["rejected"] for r in rows)


if __name__ == "__main__":
    main()
