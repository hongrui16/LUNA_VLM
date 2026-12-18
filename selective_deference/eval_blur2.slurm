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
# 12-18：论文的主模糊条件从 3% 改成 2%（3% 时人已经认不出图的内容）。已经训练、评测完的模型只补测 2% 模糊，不重新训练：
#   OOD（MMStar + SEED）和两轮反驳格式（test + test2）的 blur0.02。主测试集的 2% 已经在 *_x_test*.jsonl 里，不用补。
#   结果追加到原来的评测文件里（同一个 tag，脚本会跳过已经测过的条件）。
#   RUN=<checkpoints 下的名字，空 = 原模型> EVALM=... ENV=... LUNA_ROOT=... sbatch selective_deference/eval_blur2.slurm
source ${ENV:?set ENV=/path/to/your/python/env}/bin/activate
cd ${SLURM_SUBMIT_DIR:-.}
export HF_HUB_OFFLINE=1
EVALM=${EVALM:-qwen3-vl-8b-instruct}
if [ -n "$RUN" ]; then AD="--adapter ${LUNA_ROOT}/checkpoints/$RUN/final"; TG="_$RUN"; else AD=""; TG=""; fi
RM=${REL_MAIN:+--reliability $REL_MAIN}
python selective_deference/eval_benchmark.py --model $EVALM --version ood --split mmstar --conds blur0.02 $AD --tag "$TG" $RM
python selective_deference/eval_benchmark.py --model $EVALM --version ood --split seed --conds blur0.02 $AD --tag "$TG" $RM
python selective_deference/eval_multiturn.py --model $EVALM --split test --conds blur0.02 $AD --tag "$TG" $RM
python selective_deference/eval_multiturn.py --model $EVALM --split test2 --conds blur0.02 $AD --tag "$TG" $RM
