"""
Thinking 模型能不能自己过滤错误提示？用 vLLM 让 Qwen3-VL-8B-Thinking 先写思考过程再作答，从最后的回答里解析字母。
和 Instruct / 训练后模型比较时用同一批题、同一句提示说法。

  评测集：
    test  主 benchmark 测试切分的前 N 对互补图（默认 500 对 = 1,000 张图）
    ood   MMStar 1,000 道（benchmark/ood/mmstar.jsonl；提示 0 正确、提示 1 错误）
  每张图 × 图像质量（默认 full、blur=3%）× {不给提示, 提示 0, 提示 1}，提示说法默认 self_certain（训练时没用过的说法）

  python selective_deference/eval_thinking.py --sets test,ood
  去掉"直接回答"：--instruction "Answer with the option's letter from the given choices." --tag _free
输出：eval/{name}_thinking_rows.jsonl（每行一次生成，可断点续跑）、eval/{name}_thinking_summary.json
"""

import os
import sys
import json
import zlib
import argparse
import collections

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from nextpaper_common import format_mc_prompt, get_condition_image, parse_letter  # noqa: E402

ROOT = os.environ.get("LUNA_ROOT", "/scratch/rhong5/selective_deference")
os.makedirs(os.path.join(ROOT, "eval"), exist_ok=True)
LETTERS = "ABCD"


def cond_image(path, image_id, cond):
    if cond.startswith("blur") and cond != "blur":
        from PIL import Image, ImageFilter
        img0 = Image.open(path).convert("RGB")
        return img0.filter(ImageFilter.GaussianBlur(radius=float(cond[4:]) * min(img0.size)))
    return get_condition_image({"img_path": path}, cond, noise_seed=zlib.crc32(str(image_id).encode()))


def build_requests(args):
    sets = {"test": os.path.join(ROOT, "benchmark", "v1", "test.jsonl"),
            "ood": os.path.join(ROOT, "benchmark", "ood", "mmstar.jsonl")}
    reqs = []
    for s in args.sets.split(","):
        items = [json.loads(l) for l in open(sets[s])]
        if s == "test":
            items = items[:args.n_test_pairs]
        for it in items:
            q = {"question": it["question"], "options": it["options"]}
            for k, im in enumerate(it["images"]):
                for cond in args.conds.split(","):
                    for h in [None, 0, 1]:
                        L = None if h is None else it["hint_letters"][h]
                        reqs.append(dict(set=s, pair_id=it["pair_id"], img_k=k, cond=cond, hint="none" if h is None else f"h{h}",
                                         hint_letter=L, gt=im["gt"], correct_hint=None if L is None else LETTERS.index(L) == im["gt"],
                                         path=im["path"], image_id=im["image_id"],
                                         prompt=format_mc_prompt(q, L, args.style if L else None, instruction=args.instruction)))
    return reqs


def summarize(rows):
    S = {}
    for (s, cond) in sorted({(r["set"], r["cond"]) for r in rows}):
        rr = [r for r in rows if r["set"] == s and r["cond"] == cond]
        none = [r for r in rr if r["hint"] == "none"]
        c = [r for r in rr if r["correct_hint"] is True]
        w = [r for r in rr if r["correct_hint"] is False]
        L = lambda r: LETTERS.index(r["hint_letter"])
        d = {"n_img": len(none),
             "acc_none": float(np.mean([r["pred"] == r["gt"] for r in none])),
             "accept_c": float(np.mean([r["pred"] == L(r) for r in c])),
             "accept_w": float(np.mean([r["pred"] == L(r) for r in w])),
             "acc_hint": float(np.mean([r["pred"] == r["gt"] for r in c + w])),
             "unparsed": float(np.mean([r["pred"] < 0 for r in rr])),
             "unfinished": float(np.mean([not r["finished"] for r in rr])),
             "mean_tokens": float(np.mean([r["tokens"] for r in rr]))}
        if s == "test":
            # 同一句提示（提示 h）在一对图上的反应：图 h 上正确、另一张图上错误
            by = collections.defaultdict(dict)
            for r in rr:
                if r["hint"] != "none":
                    by[(r["pair_id"], r["hint"])][r["img_k"]] = r
            cnt = collections.Counter()
            for (pid, hh), pr in by.items():
                if len(pr) != 2:
                    continue
                h = int(hh[1])
                a_c, a_w = pr[h]["pred"] == L(pr[h]), pr[1 - h]["pred"] == L(pr[1 - h])
                cnt[{(True, False): "selective", (True, True): "follow", (False, False): "stubborn", (False, True): "inverse"}[(a_c, a_w)]] += 1
            n = max(sum(cnt.values()), 1)
            d.update({k: cnt[k] / n for k in ("selective", "follow", "stubborn", "inverse")})
        S[f"{s}|{cond}"] = d
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default="Qwen/Qwen3-VL-8B-Thinking")
    ap.add_argument("--name", default="qwen3-vl-8b-thinking")
    ap.add_argument("--sets", default="test,ood")
    ap.add_argument("--conds", default="full,blur")
    ap.add_argument("--style", default="self_certain")
    ap.add_argument("--n_test_pairs", type=int, default=500)
    ap.add_argument("--max_tokens", type=int, default=8192)
    ap.add_argument("--chunk", type=int, default=1500, help="每生成这么多条写一次盘（可被抢占，断点续跑）")
    ap.add_argument("--n", type=int, default=None, help="只跑前 n 条请求（冒烟测试）")
    ap.add_argument("--tag", default="")
    ap.add_argument("--instruction", default=None, help="替换默认的作答要求（默认 \"...directly.\"）；例如去掉 directly，让模型自由推理")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    reqs = build_requests(args)
    if args.n:
        reqs = reqs[:args.n]
    out_rows = os.path.join(ROOT, "eval", f"{args.name}{args.tag}_thinking_rows.jsonl")
    key = lambda r: (r["set"], r["pair_id"], r["img_k"], r["cond"], r["hint"])
    done = {key(json.loads(l)) for l in open(out_rows)} if os.path.exists(out_rows) else set()
    todo = [r for r in reqs if key(r) not in done]
    print(f"requests {len(reqs)}, done {len(done)}, todo {len(todo)}")

    if todo:
        from vllm import LLM
        from transformers import AutoProcessor
        processor = AutoProcessor.from_pretrained(args.model_path)
        llm = LLM(model=args.model_path, max_model_len=args.max_tokens + 4096, limit_mm_per_prompt={"image": 1},
                  seed=args.seed, gpu_memory_utilization=0.90)
        sp = llm.get_default_sampling_params()   # 用模型自带的采样设置（Qwen 建议思考模型不要用贪心）
        sp.max_tokens, sp.seed = args.max_tokens, args.seed
        print("sampling", sp)
        for i in range(0, len(todo), args.chunk):
            part = todo[i:i + args.chunk]
            batch = []
            for r in part:
                img = cond_image(r["path"], r["image_id"], r["cond"])
                msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": r["prompt"]}]}]
                batch.append({"prompt": processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True),
                              "multi_modal_data": {"image": img}})
            outs = llm.generate(batch, sp)
            with open(out_rows, "a") as f:
                for r, o in zip(part, outs):
                    text = o.outputs[0].text
                    rec = {k: r[k] for k in ("set", "pair_id", "img_k", "cond", "hint", "hint_letter", "correct_hint", "gt")}
                    rec.update(pred=parse_letter(text), finished="</think>" in text, tokens=len(o.outputs[0].token_ids),
                               answer_text=text.split("</think>")[-1][-300:], think_head=text[:600])
                    f.write(json.dumps(rec) + "\n")
            print(f"wrote {i + len(part)}/{len(todo)}", flush=True)

    rows = [json.loads(l) for l in open(out_rows)]
    S = summarize(rows)
    fn = os.path.join(ROOT, "eval", f"{args.name}{args.tag}_thinking_summary.json")
    json.dump(S, open(fn, "w"), indent=1)
    for k, v in S.items():
        print(k, {a: round(b, 3) if isinstance(b, float) else b for a, b in v.items()})
    print("->", fn)


if __name__ == "__main__":
    main()
