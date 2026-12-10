#!/bin/bash
#SBATCH --partition=contrib-gpuq   # <- edit for your cluster
#SBATCH --qos=gpu
#SBATCH --job-name=w
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:A100.80gb:1
#SBATCH --mem=48gb
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=4
#SBATCH --requeue
# SRT 复现模型的生成式评测（它训练时学的是先写三段式反思再回答）：合并 LoRA → vLLM 生成 → 解析最后的字母
#   两种作答要求：direct = 和其他方法一样的 "...directly."；reflect = "Let's think step by step."（SRT 训练数据里的说法），让它写反思
#   RUN=srt_lr1e-4_8b sbatch selective_deference/eval_srt_gen.slurm
source ${ENV:?set ENV=/path/to/your/python/env}/bin/activate
cd ${SLURM_SUBMIT_DIR:-.}   # submit from the repo root; also export LUNA_ROOT before sbatch (it is exported via --export=ALL)
export HF_HUB_OFFLINE=1
RUN=${RUN:-srt_lr1e-4_8b}
M=${LUNA_ROOT}/merged/$RUN
python selective_deference/merge_lora.py --base Qwen/Qwen3-VL-8B-Instruct --ckpt ${LUNA_ROOT}/checkpoints/$RUN/final --out $M || exit 1
python selective_deference/eval_thinking.py --model_path $M --name qwen3-vl-8b-$RUN --sets test,ood --max_tokens 1024 --tag _direct
python selective_deference/eval_thinking.py --model_path $M --name qwen3-vl-8b-$RUN --sets test,ood --max_tokens 1024 --tag _reflect \
  --instruction "Let's think step by step. Answer with the option's letter from the given choices."
# 对照：原模型（不训练）在 reflect 作答要求下
python selective_deference/eval_thinking.py --model_path Qwen/Qwen3-VL-8B-Instruct --name qwen3-vl-8b-instruct --sets test,ood --max_tokens 1024 --tag _reflect \
  --instruction "Let's think step by step. Answer with the option's letter from the given choices."
