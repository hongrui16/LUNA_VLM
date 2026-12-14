#!/bin/bash
#SBATCH --partition=gpuq
#SBATCH --qos=gpu
#SBATCH --job-name=w101
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:3g.40gb:1
#SBATCH --mem=40gb
#SBATCH --time=1-12:00:00
#SBATCH --cpus-per-task=4
#SBATCH --requeue
# B：不相关的图（换成另一道题的图；数数题、颜色题跳过，换来的题问题类型不同、选项词根不重合）上评测已有模型。
# 只评测、不训练。结果写到 eval/<model><tag>_mm_test.jsonl（cond = mismatch）。
#   其他模型：EVALM=gemma-4-12b-it RUNS="g4_full_sft g4_full_bct g4_full_bayes g4_full_soft g4_full_clean_b0" sbatch selective_deference/eval_mismatch.slurm
source ${ENV:?set ENV=/path/to/your/python/env}/bin/activate
cd ${SLURM_SUBMIT_DIR:-.}   # submit from the repo root; export LUNA_ROOT before sbatch
export HF_HUB_OFFLINE=1
CK=${LUNA_ROOT}/checkpoints
[ -n "$SMOKE" ] && { python selective_deference/eval_benchmark.py --model ${EVALM:-qwen3-vl-8b-instruct} --split test --conds mismatch --n 4 --tag _mmsmoke || { echo "SMOKE FAILED"; exit 1; }; }
for RUN in "" ${RUNS:-full_sft_lr1e-4_8b full_bct_lr1e-4_8b full_bayes_rho0.5_lr1e-4_8b full_soft_rho0.5_lr1e-4_8b full_clean_b0_lr1e-4_8b} ${EXTRA_RUNS}; do
  if [ -n "$RUN" ]; then AD="--adapter $CK/$RUN/final"; TG="_${RUN}_mm"; else AD=""; TG="_mm"; fi
  python selective_deference/eval_benchmark.py --model ${EVALM:-qwen3-vl-8b-instruct} --split test --conds mismatch $AD --tag "$TG"
done
