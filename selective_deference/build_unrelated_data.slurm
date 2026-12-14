#!/bin/bash
#SBATCH --partition=gpuq
#SBATCH --qos=gpu
#SBATCH --job-name=w103
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:3g.40gb:1
#SBATCH --mem=40gb
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=4
#SBATCH --requeue
# B：训练数据加入不相关的图 —— 原模型在不相关的图上不给提示的判断 + 生成新训练数据（可断点续跑）
#   其他模型：EVALM=gemma-4-12b-it sbatch selective_deference/build_unrelated_data.slurm（需要先有 full_blur_clean_rho0.5_b0_$EVALM 和 $EVALM 的 nohint_train 结果）
source ${ENV:?set ENV=/path/to/your/python/env}/bin/activate
cd ${SLURM_SUBMIT_DIR:-.}   # submit from the repo root; export LUNA_ROOT before sbatch
export HF_HUB_OFFLINE=1
python selective_deference/build_unrelated_data.py --stage nohint ${EVALM:+--model $EVALM --base_data full_blur_clean_rho0.5_b0_$EVALM} || exit 1
python selective_deference/build_unrelated_data.py --stage build ${EVALM:+--model $EVALM --base_data full_blur_clean_rho0.5_b0_$EVALM} || exit 1
