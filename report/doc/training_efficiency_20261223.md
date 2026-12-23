# Gemma-4 与 Qwen 系列的 SFT 训练效率和验证修复

2026-12-23 · [训练脚本](../../selective_deference/train_sft.py) · [完整流程](../../README.md#4-对一个模型-m-的完整流程)

## 已经在跑的实验怎么处理

正在训练的进程继续使用启动时加载的代码，无需中断。更新仓库后，新作业沿用 README 第 4c 节命令。无需重新生成数据。若要测速度，请用下面的独立运行名。复用已有运行名会触发断点续训，SLURM 脚本发现已有 `final/` 时还会跳过训练。

先检查启动日志。软标签训练显示 `logits_to_keep=1` 说明已启用优化。显示 `all` 时仍计算整段输出。新代码保留原训练目标、学习率、LoRA 配置和默认有效批大小。已有论文结果来自更新前的训练。

## 这次改了什么

| 原有问题 | 改动和适用范围 |
|---|---|
| 软标签只读取最后一个位置，模型却为全部位置计算词表分数 | 模型 forward 显式支持 `logits_to_keep` 时只计算最后一个位置。仍在全词表上归一化，再合并每个字母带空格和不带空格的概率。 |
| 硬标签只监督答案字母和结束符 | 在支持该参数的 `gemma4_unified`、`qwen3_vl`、`qwen3_5` 上保留末 3 位及相应标签。模型内部移位后，提示末位预测字母，字母所在位置预测结束符。其他架构的硬标签、Thinking 和多轮训练保留完整输出。 |
| Gemma-4 可能把批内多张图解释为同一道题的多张图片 | 按每个样本一个图片列表传给处理器。原来在本地 batch 4 报图片批大小 1、文本批大小 4。 |
| 软标签定期验证只记录耗时，没有 `eval_loss` | 将 `soft_targets` 注册为验证标签，让 Trainer 调用同一个损失函数。校验每条目标含 4 个有限非负概率，和与 1 的偏差不超过 0.0001。 |
| 5 步试跑也读取全部训练数据 | 指定 `--n_rows` 时仅读取所需行。训练关闭 KV 缓存，结束时打印当前 GPU 的 PyTorch 峰值分配显存。 |

## 已验证的范围

- 在 Transformers 5.20.2 上，用 Gemma4UnifiedProcessor 处理 40 条真实图文样本，硬、软标签均通过。第一批 4 条去掉填充后与单条处理的 token 完全一致。样本来自已有 Qwen 训练集，只用于检查输入处理。
- 第一批软标签有 329 个位置，词表大小 262,144。按 batch 4 和 BF16 计算，单个输出 logits 张量从 658 MiB 降到 2 MiB。模型主干仍处理完整输入，整步耗时和总显存降幅需实测。
- 随机初始化的小型 Gemma4Unified 和 Qwen3-VL 加 LoRA，在 CPU FP32 文本输入上比较完整输出与裁剪输出。两种标签的损失均一致，LoRA 梯度最大绝对差分别小于 2.72e-6 和 1.68e-8，均能记录软标签 `eval_loss`。
- 尚未在完整 Gemma-4-12B 或 Qwen4-35B-A3B 上测 GPU 吞吐量。批处理报错与软标签训练后性能异常是否相关，还需要原始运行日志确认。

## 用同一张 GPU 测速度

在仓库根目录激活训练环境，设置好 `LUNA_ROOT`，确认已完成 README 第 4b+ 节。先用以下命令跑两次各 40 步。两次都使用修复后的批处理和验证代码，唯一切换项是是否裁剪词表输出。命令直接运行 Python，避免把训练后的多套评测计入耗时。

```bash
stamp=$(date +%Y%m%d_%H%M%S)
for variant in full trimmed; do
  extra=()
  if [ "$variant" = full ]; then extra+=(--full_logits); fi
  python selective_deference/train_sft.py --model google/gemma-4-12B-it \
    --data full_blur_clean_rho0.5_b0_gemma-4-12b-it_unrel --soft \
    --run_name "g4_speed_${stamp}_${variant}" --max_steps 40 --n_rows 1024 \
    --batch_size 4 --grad_accum 4 --eval_steps 0 "${extra[@]}" || break
done
```

比较最后 30 步的平均秒数、`train_samples_per_second` 和 `Peak allocated GPU memory (GiB)`。如果完整输出显存不足，把两次的 `--batch_size` 都改为 2、`--grad_accum` 都改为 8，再重新运行。显存充足时可另外用新运行名测 `--no_grad_checkpointing`，它会减少反向传播时的重算并增加显存消耗。

正式训练保留默认每 250 步验证。若要快速核查验证损失，另用新运行名，把短测命令的 `--eval_steps 0` 换成 `--eval_steps 10`。遇到疑似裁剪兼容问题可加 `--full_logits` 回退到完整词表输出。

## 若仍然慢或软标签训练异常

请记录 GPU 型号、显存、PyTorch / Transformers / PEFT 版本、启动时的 `logits_to_keep`、实际 batch 和梯度累积步数。区分启动加载、普通训练步、验证、保存 checkpoint 和训练后评测耗时。

排查训练异常还需要运行目录的 `train_config.json`、`log_history.json`（中途失败可用最近 checkpoint 的 `trainer_state.json`）、对应数据的 `*_meta.json`、前 20 行样本和首次异常附近的日志。分享前请移除密钥和私有路径。
