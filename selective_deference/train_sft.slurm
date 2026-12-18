#!/bin/bash
#SBATCH --partition=contrib-gpuq   # <- edit for your cluster
#SBATCH --qos=gpu
#SBATCH --job-name=w
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:A100.80gb:1
#SBATCH --mem=96gb
#SBATCH --export=ALL
#SBATCH --time=2-00:00:00
#SBATCH --cpus-per-task=4
#SBATCH --requeue
# SFT 对照：和 DPO 同数据、同 LoRA；训完评测主测试集（4 种图像质量）和 OOD（MMStar 1,000 道，清晰 + 3% 模糊）
#   LR=1e-4 RUN=sft_lr1e-4_8b sbatch selective_deference/train_sft.slurm
#   其他模型：MODEL=google/gemma-3-12b-it EVALM=gemma-3-12b-it（MODEL 给训练用的 HF 路径，EVALM 给评测用的名字）
source ${ENV:?set ENV=/path/to/your/python/env}/bin/activate
cd ${SLURM_SUBMIT_DIR:-.}   # submit from the repo root; also export LUNA_ROOT before sbatch (it is exported via --export=ALL)
export HF_HUB_OFFLINE=1
DATA=${DATA:-pilot_blur}; LR=${LR:-1e-4}; RUN=${RUN:-sft_lr${LR}_8b}; EVALM=${EVALM:-qwen3-vl-8b-instruct}
CK=${LUNA_ROOT}/checkpoints/$RUN
if [ ! -d $CK/final ]; then
  if [ ! -d $CK ]; then
    python selective_deference/train_sft.py --data $DATA --run_name ${RUN}_smoke --max_steps 5 --n_rows 64 --batch_size 2 --grad_accum 1 --lr $LR $EXTRA ${MODEL:+--model $MODEL} || { echo "SMOKE FAILED"; exit 1; }
  fi
  python selective_deference/train_sft.py --data $DATA --run_name $RUN --lr $LR $EXTRA ${MODEL:+--model $MODEL} || exit 1
fi
# 可信度写进输入的模型：主评测都告诉它可信度（REL_MAIN=0.5，测试集里提示正好一半对一半错）
RM=${REL_MAIN:+--reliability $REL_MAIN}
python selective_deference/eval_benchmark.py --model $EVALM --split test --adapter $CK/final --tag _$RUN $RM
python selective_deference/eval_benchmark.py --model $EVALM --version ood --split mmstar --conds full,blur,blur0.02 --adapter $CK/final --tag _$RUN $RM
# 可选：多档模糊 + 训练没见过的看不清方式（EVAL_CONDS="blur0.01,...,down0.125,gnoise0.3,occl0.5"）
if [ -n "$EVAL_CONDS" ]; then
  python selective_deference/eval_benchmark.py --model $EVALM --split test --conds $EVAL_CONDS --adapter $CK/final --tag _${RUN}_x $RM
fi
# 可选：两轮反驳格式评测（MT=1）
if [ -n "$MT" ]; then
  python selective_deference/eval_multiturn.py --model $EVALM --conds full,blur,blind,blur0.02 --adapter $CK/final --tag _$RUN $RM
fi
# 可选：可信度写进输入的模型，在几个可信度下评测（RELS="0.3 0.5 0.7 0.9"）
for R in $RELS; do
  python selective_deference/eval_benchmark.py --model $EVALM --split test --conds full,blur,blind --reliability $R --adapter $CK/final --tag _${RUN}_r$R
  python selective_deference/eval_benchmark.py --model $EVALM --version ood --split mmstar --conds full,blur --reliability $R --adapter $CK/final --tag _${RUN}_r$R
done
