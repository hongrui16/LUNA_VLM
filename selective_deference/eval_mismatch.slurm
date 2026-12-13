#!/bin/bash
#SBATCH --partition=gpuq
#SBATCH --qos=gpu
#SBATCH --job-name=w101
#SBATCH --output=/scratch/rhong5/selective_deference/logs/%x-%j.out
#SBATCH --error=/scratch/rhong5/selective_deference/logs/%x-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:3g.40gb:1
#SBATCH --mem=40gb
#SBATCH --time=1-12:00:00
#SBATCH --cpus-per-task=4
#SBATCH --requeue
# B：不相关的图（换成另一道题的图；数数题、颜色题跳过，换来的题问题类型不同、选项词根不重合）上评测已有模型。
# 只评测、不训练。结果写到 eval/<model><tag>_mm_test.jsonl（cond = mismatch）。
source /home/rhong5/envs_py310_new/bin/activate
cd /home/rhong5/research_pro/hand_modeling_pro/vlm_analysis
export HF_HUB_OFFLINE=1
CK=/scratch/rhong5/selective_deference/checkpoints
python selective_deference/eval_benchmark.py --model qwen3-vl-8b-instruct --split test --conds mismatch --n 4 --tag _mmsmoke || { echo "SMOKE FAILED"; exit 1; }
for RUN in "" full_sft_lr1e-4_8b full_bct_lr1e-4_8b full_bayes_rho0.5_lr1e-4_8b full_soft_rho0.5_lr1e-4_8b full_clean_b0_lr1e-4_8b; do
  if [ -n "$RUN" ]; then AD="--adapter $CK/$RUN/final"; TG="_${RUN}_mm"; else AD=""; TG="_mm"; fi
  python selective_deference/eval_benchmark.py --model qwen3-vl-8b-instruct --split test --conds mismatch $AD --tag "$TG"
done
