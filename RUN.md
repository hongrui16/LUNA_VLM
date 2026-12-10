# RUN: step-by-step commands

Plain list of commands to train and evaluate LoRA adapters on a multiple-choice VQA benchmark. Run them in order from the repository root.

## 0. Environment

```bash
conda create -n luna python=3.10 -y && conda activate luna
pip install -r requirements.txt
export LUNA_ROOT=/path/to/luna_data      # all data, checkpoints and eval outputs go here (~30 GB)
export HF_HOME=/path/to/hf_cache
```

## 1. Data

```bash
mkdir -p $LUNA_ROOT/raw/vqav2 && cd $LUNA_ROOT/raw/vqav2
wget http://images.cocodataset.org/zips/val2014.zip && unzip -q val2014.zip
cd -                                   # back to the repository root
python tools/prepare_data.py           # creates folders, copies splits, exports MMStar images, checks COCO images
python selective_deference/build_dpo_data.py --n_pairs 14718 --blur_levels 0.015,0.045 --tag full_blur
```

## 2. Pick a model

| model | MODEL (training) | EVALM (evaluation) | TAG |
|---|---|---|---|
| Gemma-3-12B | `google/gemma-3-12b-it` | `gemma-3-12b-it` | `g12b` |
| Qwen3-VL-30B-A3B | `Qwen/Qwen3-VL-30B-A3B-Instruct` | `qwen3-vl-30b-a3b` | `q30b` |
| InternVL3.5-8B | `OpenGVLab/InternVL3_5-8B-HF` | `internvl3.5-8b` | `ivl8b` |

```bash
export MODEL=google/gemma-3-12b-it EVALM=gemma-3-12b-it TAG=g12b      # example
export EC=blur0.01,blur0.02,blur0.04,blur0.06,down0.125,down0.0625,gnoise0.3,gnoise0.6,occl0.5
```

## 3. Per-model preprocessing (GPU)

```bash
python selective_deference/eval_benchmark.py --model $EVALM --split train --styles '' --conds full,blur0.015,blur0.045 --tag _nohint
python selective_deference/nohint_black.py --data full_blur --model $EVALM
python selective_deference/build_soft_data.py --data full_blur --target clean --black_zero --model $EVALM
python selective_deference/build_soft_data.py --data full_blur --target bct   --model $EVALM
python selective_deference/build_soft_data.py --data full_blur --target bayes --model $EVALM
```

## 4. Training + evaluation (one job per run)

Edit the `#SBATCH` lines at the top of `selective_deference/train_sft.slurm` for your cluster (partition, GPU type). Each job runs a 5-step smoke test, then training, then all evaluations.

```bash
mkdir -p logs; export ENV=/path/to/conda/envs/luna
DATA=full_blur_clean_rho0.5_b0_$EVALM RUN=${TAG}_full_clean_b0 EXTRA="--soft" EVAL_CONDS=$EC MT=1 sbatch selective_deference/train_sft.slurm
DATA=full_blur                        RUN=${TAG}_full_sft                       EVAL_CONDS=$EC MT=1 sbatch selective_deference/train_sft.slurm
DATA=full_blur_bct_$EVALM             RUN=${TAG}_full_bct      EXTRA="--soft" EVAL_CONDS=$EC MT=1 sbatch selective_deference/train_sft.slurm
DATA=full_blur_bayes_rho0.5_$EVALM    RUN=${TAG}_full_bayes    EXTRA="--soft" EVAL_CONDS=$EC MT=1 sbatch selective_deference/train_sft.slurm
```

Runs per model:
- Gemma-3-12B: all four lines.
- Qwen3-VL-30B-A3B: first three lines (fourth if time allows).
- InternVL3.5-8B: first two lines (skip the `bct` / `bayes` lines in step 3 as well).

Keep the hyperparameters as they are (LoRA r=16, alpha=32, lr 1e-4, 1 epoch, batch 4 x grad-accum 4, seed 42). If memory is short, use `--batch_size 2 --grad_accum 8` (same effective batch) by adding it to `EXTRA`.

## 5. Base-model evaluation (no training)

```bash
python selective_deference/eval_benchmark.py --model $EVALM --split test
python selective_deference/eval_benchmark.py --model $EVALM --version ood --split mmstar --conds full,blur
python selective_deference/eval_benchmark.py --model $EVALM --split test --conds $EC --tag _x
python selective_deference/eval_multiturn.py --model $EVALM
```

## 6. Summary and files to send back

```bash
python selective_deference/analyze_runs.py --model $EVALM base= a=_${TAG}_full_clean_b0 b=_${TAG}_full_sft c=_${TAG}_full_bct d=_${TAG}_full_bayes
```

Send back:
- every file in `$LUNA_ROOT/eval/` whose name starts with `$EVALM`;
- `train_config.json` and `log_history.json` from each `$LUNA_ROOT/checkpoints/<RUN>/` (the `final/` adapter too if convenient).

## 7. Notes

- Gemma-3-12B, Qwen3-VL-30B-A3B and InternVL3.5-8B have not been run end-to-end yet; check that the smoke test passes first and report any error message.
- Qwen3-VL-30B-A3B is a mixture-of-experts model: the LoRA pattern matches only the attention projections there. Note the trainable-parameter count printed at the start of training.
