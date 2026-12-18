#!/bin/bash
#SBATCH --partition=gpuq   # <- edit for your cluster
#SBATCH --qos=gpu
#SBATCH --job-name=w
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:3g.40gb:1
#SBATCH --mem=40gb
#SBATCH --export=ALL
#SBATCH --time=1-12:00:00
#SBATCH --cpus-per-task=4
#SBATCH --requeue
# 12-11 测试集扩大一倍后的补评测（不重新训练）：
#   主测试集新增的 1,001 对（benchmark/v1/test2.jsonl，VQAv2 train 的互补图对）：默认 4 种图像条件 + 多档模糊 / 没见过的看不清方式 + 两轮对话
#   OOD 新增的 SEED-Bench 1,000 道（benchmark/ood/seed.jsonl）：清晰 + 3% / 2% 模糊（12-18 起论文主条件是 2%）
#   RUN=<checkpoints 下的名字，空 = 原模型> EVALM=qwen3-vl-8b-instruct [REL_MAIN=0.5] sbatch selective_deference/eval_extra_sets.slurm
source ${ENV:?set ENV=/path/to/your/python/env}/bin/activate
cd ${SLURM_SUBMIT_DIR:-.}
export HF_HUB_OFFLINE=1
EVALM=${EVALM:-qwen3-vl-8b-instruct}
EC=blur0.01,blur0.02,blur0.04,blur0.06,down0.125,down0.0625,gnoise0.3,gnoise0.6,occl0.5
if [ -n "$RUN" ]; then AD="--adapter ${LUNA_ROOT}/checkpoints/$RUN/final"; TG="_$RUN"; else AD=""; TG=""; fi
RM=${REL_MAIN:+--reliability $REL_MAIN}
SETS=${SETS:-test2,seed}     # 只测一部分：SETS=test2 或 SETS=seed
if [[ ",$SETS," == *",test2,"* ]]; then
  python selective_deference/eval_benchmark.py --model $EVALM --split test2 $AD --tag "$TG" $RM
  python selective_deference/eval_benchmark.py --model $EVALM --split test2 --conds $EC $AD --tag "${TG}_x" $RM
  python selective_deference/eval_multiturn.py --model $EVALM --split test2 --conds full,blur,blind,blur0.02 $AD --tag "$TG" $RM
fi
if [[ ",$SETS," == *",seed,"* ]]; then
  python selective_deference/eval_benchmark.py --model $EVALM --version ood --split seed --conds full,blur,blur0.02 $AD --tag "$TG" $RM
fi
