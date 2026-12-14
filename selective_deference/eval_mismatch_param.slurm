#!/bin/bash
#SBATCH --partition=gpuq
#SBATCH --qos=gpu
#SBATCH --job-name=w102
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:3g.40gb:1
#SBATCH --mem=40gb
#SBATCH --time=1-12:00:00
#SBATCH --cpus-per-task=4
#SBATCH --requeue
# B 矩阵分析：参数交换 / 参数编辑后的模型在不相关的图上怎么样（只评测）。
# 先检查：硬标签 + 清晰原图版的 MLP 在黑图上应重现参数交换的结果（ECE 约 0.03），用前 100 对。
source ${ENV:?set ENV=/path/to/your/python/env}/bin/activate
cd ${SLURM_SUBMIT_DIR:-.}   # submit from the repo root; export LUNA_ROOT before sbatch
export HF_HUB_OFFLINE=1
CK=${LUNA_ROOT}/checkpoints
python selective_deference/eval_benchmark.py --model qwen3-vl-8b-instruct --split test --conds blind --n 100 \
  --adapter $CK/swap_hard+clean_mlp/final --tag _swap_hard+clean_mlp_check
for RUN in swap_hard+clean_mlp swap_hard+clean_attn swap_hard+clean_rand108s0 swap_hard+clean_rand108s1 \
           swap_clean+hard_mlp swap_clean+hard_attn swap_clean+hard_rand108s0 \
           edit_diff8_full edit_rand8_full edit_diff16_full edit_interp0.75_full; do
  python selective_deference/eval_benchmark.py --model qwen3-vl-8b-instruct --split test --conds mismatch \
    --adapter $CK/$RUN/final --tag "_${RUN}_mm"
done
