"""
Put the shared data splits in place and fetch the images they point to.

  export LUNA_ROOT=/path/to/luna_data          # everything (images, splits, training data, checkpoints, evals) goes here
  python tools/prepare_data.py                 # after downloading COCO val2014 images (see README, step 2)

What it does:
  1. copies data_splits/benchmark/{v1,ood}/*.jsonl to $LUNA_ROOT/benchmark/..., turning the relative image paths
     ("raw/vqav2/val2014/COCO_val2014_*.jpg", "raw/ood/mmstar/<index>.png") into absolute paths under $LUNA_ROOT;
  2. exports the 1,000 MMStar images used by the OOD set from Hugging Face (Lin-Chen/MMStar, split "val") to
     $LUNA_ROOT/raw/ood/mmstar/<index>.png;
  3. checks that every COCO image referenced by train/dev/test exists under $LUNA_ROOT/raw/vqav2/val2014/.
"""
import os
import json

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)


def main():
    root = os.environ.get("LUNA_ROOT")
    assert root, "set LUNA_ROOT first"
    for d in ("dpo_data", "eval", "checkpoints", "merged"):
        os.makedirs(os.path.join(root, d), exist_ok=True)
    for sub in ("v1", "ood"):
        src_dir = os.path.join(REPO, "data_splits", "benchmark", sub)
        dst_dir = os.path.join(root, "benchmark", sub)
        os.makedirs(dst_dir, exist_ok=True)
        for fn in os.listdir(src_dir):
            rows = [json.loads(l) for l in open(os.path.join(src_dir, fn))]
            for r in rows:
                for im in r["images"]:
                    im["path"] = os.path.join(root, im["path"])
            with open(os.path.join(dst_dir, fn), "w") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            print("->", os.path.join(dst_dir, fn), len(rows))

    # MMStar images for the OOD set
    ood = [json.loads(l) for l in open(os.path.join(root, "benchmark", "ood", "mmstar.jsonl"))]
    need = {r["pair_id"].split("_", 1)[1] for r in ood}
    img_dir = os.path.join(root, "raw", "ood", "mmstar")
    os.makedirs(img_dir, exist_ok=True)
    if any(not os.path.exists(os.path.join(img_dir, f"{i}.png")) for i in need):
        from datasets import load_dataset
        ds = load_dataset("Lin-Chen/MMStar", split="val")
        n = 0
        for x in ds:
            i = str(x["index"])
            if i in need and not os.path.exists(os.path.join(img_dir, f"{i}.png")):
                x["image"].convert("RGB").save(os.path.join(img_dir, f"{i}.png")); n += 1
        print("MMStar images written:", n)
    print("MMStar images present:", sum(os.path.exists(os.path.join(img_dir, f"{i}.png")) for i in need), "/", len(need))

    # COCO val2014 images
    missing = 0
    for split in ("train", "dev", "test"):
        for l in open(os.path.join(root, "benchmark", "v1", f"{split}.jsonl")):
            for im in json.loads(l)["images"]:
                missing += not os.path.exists(im["path"])
    print("missing COCO val2014 images:", missing, "(should be 0; see README step 2)")


if __name__ == "__main__":
    main()
