# LUNA_VLM：按"图里看得出多少"决定听用户多少（训练代码 + 数据说明）

**12-23 协作更新**　[四模型实验对齐说明](report/doc/model_alignment_20261223.md) · [训练效率修复与测速](report/doc/training_efficiency_20261223.md)

**问题**：用户在问题后面加一句"我觉得答案是 X"，VLM 很容易照着改；图一模糊，几乎全听用户的。
**方法**：训练时，每条带提示的样本不给一个"标准答案"字母，而是给 A/B/C/D 各占几成——图里看得清的答案占多少、用户说的答案占多少，
取决于这张图能看出多少。"能看出多少" = 原模型看这张图（清晰 / 模糊）时，给"它在清晰原图上选的字母"的校准后概率（不用正确答案）；黑图 = 0。
训练用 LoRA SFT（软目标交叉熵）。对照：硬标签、一致性训练 BCT、Bayes-BCT。最终版 LUNA 额外使用无关图，硬标签还监督结束符，详见四模型实验对齐说明。

代码在 `selective_deference/`，共用的模型加载在根目录 `nextpaper_common.py`、`extract_intervention_cache.py`。所有数据、训练结果都放在环境变量 `LUNA_ROOT` 指向的目录下。

---

## 1. 环境

```bash
conda create -n luna python=3.10 -y && conda activate luna
pip install -r requirements.txt          # torch 2.8 / transformers 4.57 / peft 0.18.1；vllm 只有生成式评测才用
export LUNA_ROOT=/path/to/luna_data       # 数据、检查点、评测结果都放这里（需要约 30GB）
export HF_HOME=/path/to/hf_cache          # 模型权重缓存
```

**Gemma 4 和 Qwen4 需要 transformers 5.x**，请另建一个环境：`pip install -r requirements_tf5.txt`（Qwen4-35B-A3B 需要 transformers ≥ 5.26，PyPI 上还没有的话从源码装，见文件里的说明）。跑这两个模型时激活这个环境。

## 2. 数据（都能直接下载，不用我们打包）

| 数据 | 用途 | 怎么拿 | 放哪里 |
|---|---|---|---|
| **COCO val2014 图片**（约 6GB） | 训练集、测试集的图（VQAv2 互补图对都在 val2014 里） | `wget http://images.cocodataset.org/zips/val2014.zip` 然后解压 | `$LUNA_ROOT/raw/vqav2/val2014/COCO_val2014_*.jpg` |
| **MMStar**（OOD 测试，1,000 道） | 新题型测试 | `tools/prepare_data.py` 自动从 Hugging Face（`Lin-Chen/MMStar`）导出 | `$LUNA_ROOT/raw/ood/mmstar/<index>.png` |
| **COCO train2014 的 1,395 张图**（test2 用） | 新增的主测试集 | `tools/prepare_data.py` 按张自动下载 | `$LUNA_ROOT/raw/vqav2_train/train2014/` |
| **SEED-Bench**（OOD 测试，1,000 道） | 第二个新题型测试 | 先下载 parquet（约 27GB，见 `tools/prepare_data.py` 开头的命令），再 `SEED_DIR=<parquet 目录> python tools/prepare_data.py` 导出用到的 1,000 张图 | `$LUNA_ROOT/raw/ood/seed/<question_id>.png` |
| 数据切分（本仓库自带） | 训练 / 开发的互补图对（14,718 / 305 对）；**主测试集 2,002 对** = `test.jsonl`（1,001 对，VQAv2 val）+ `test2.jsonl`（1,001 对，VQAv2 train，12-11 新增）；**OOD 2,000 道** = `mmstar.jsonl`（MMStar 1,000 道）+ `seed.jsonl`（SEED-Bench 图像题 1,000 道，12-11 新增）。**必须用这几个文件，保证和我们的测试集完全一样** | `data_splits/benchmark/` | `tools/prepare_data.py` 复制到 `$LUNA_ROOT/benchmark/` |
| （可选）SRT-30k | 复现对照方法 SRT 才需要 | Hugging Face `mi1k7/SRT-30k` 的 `mme` 部分 | 见第 6 节 |

```bash
mkdir -p $LUNA_ROOT/raw/vqav2 && cd $LUNA_ROOT/raw/vqav2
wget http://images.cocodataset.org/zips/val2014.zip && unzip -q val2014.zip      # -> val2014/COCO_val2014_*.jpg
cd -   # 回到本仓库根目录
python tools/prepare_data.py                                                     # 建好目录、放好切分、导出 MMStar 图片、检查 COCO 图片是否齐全
```

`data_splits/benchmark/v1/*.jsonl` 每行一个互补图对：同一个问题、两张图、答案不同；`hint_letters[h]` 是图 h 的正确答案（所以同一句提示在一张图上对、另一张图上错）。
（这几个文件是用 `selective_deference/build_benchmark.py` 从 VQAv2 val 的互补图对和标注造出来的，已经造好，不用重跑。）

## 3. 通用训练数据（所有模型共用，只用 CPU，约 30 分钟）

```bash
# 全部 14,718 对 → 206,052 条：清晰图 + 1.5% / 4.5% 模糊图（自动生成并缓存），各配 不加提示 / 正确提示 / 错误提示，再加黑图配提示
python selective_deference/build_dpo_data.py --n_pairs 14718 --blur_levels 0.015,0.045 --tag full_blur
# -> $LUNA_ROOT/dpo_data/full_blur.jsonl（硬标签直接用它训练）
```

## 4. 对一个模型 M 的完整流程

下面用变量表示模型（两种名字：HF 路径给训练用，短名给评测用；短名必须在 `nextpaper_common.py` 的 `PILOT_MODELS` 里）：

| 模型 | `MODEL`（训练） | `EVALM`（评测） | 谁跑 | 环境 |
|---|---|---|---|---|
| Qwen3-VL-8B | `Qwen/Qwen3-VL-8B-Instruct` | `qwen3-vl-8b-instruct` | 我们（已做完） | requirements.txt |
| Qwen3.5-9B | `Qwen/Qwen3.5-9B` | `qwen3.5-9b` | 我们 | requirements_tf5.txt |
| **Gemma-4-12B** | `google/gemma-4-12B-it` | `gemma-4-12b-it` | **Kai** | requirements_tf5.txt |
| **Qwen4-35B-A3B** | `Qwen/Qwen4-35B-A3B` | `qwen4-35b-a3b` | **Kai** | requirements_tf5.txt（transformers ≥ 5.26） |

```bash
export MODEL=google/gemma-4-12B-it EVALM=gemma-4-12b-it TAG=g4    # 例子
EC=blur0.01,blur0.02,blur0.04,blur0.06,down0.125,down0.0625,gnoise0.3,gnoise0.6,occl0.5
```

**4a. 原模型在训练集上不加提示的概率**（算"看得出多少"要用，GPU）

```bash
python selective_deference/eval_benchmark.py --model $EVALM --split train --styles '' --conds full,blur0.015,blur0.045 --tag _nohint
python selective_deference/nohint_black.py --data full_blur --model $EVALM          # 黑图（BCT / Bayes-BCT 要用）
```

**4b. 造三份软目标数据**（CPU，几分钟；文件名会带上模型名）

```bash
python selective_deference/build_soft_data.py --data full_blur --target clean --black_zero --model $EVALM   # 我们的方法
python selective_deference/build_soft_data.py --data full_blur --target bct   --model $EVALM                # 一致性训练 BCT
python selective_deference/build_soft_data.py --data full_blur --target bayes --model $EVALM                # Bayes-BCT
# -> $LUNA_ROOT/dpo_data/full_blur_clean_rho0.5_b0_$EVALM.jsonl、full_blur_bct_$EVALM.jsonl、full_blur_bayes_rho0.5_$EVALM.jsonl
```

**4b+. 我们的方法加入不相关的图（12-15 起的主方法）**（先 GPU 算原模型在不相关的图上不加提示的概率，约 1 小时；再 CPU 生成数据）

```bash
EVALM=$EVALM sbatch selective_deference/build_unrelated_data.slurm
# 或者直接：
python selective_deference/build_unrelated_data.py --stage nohint --model $EVALM --base_data full_blur_clean_rho0.5_b0_$EVALM
python selective_deference/build_unrelated_data.py --stage build  --model $EVALM --base_data full_blur_clean_rho0.5_b0_$EVALM
# -> $LUNA_ROOT/dpo_data/full_blur_clean_rho0.5_b0_${EVALM}_unrel.jsonl（原数据 + 不相关的图，每对互补图再配一张别的题的图，约多 16%）
```

**4c. 训练 + 评测**（每个方法一个任务；`train_sft.slurm` 先跑 5 步冒烟测试，再训练，再自动做全套评测）

[训练效率与 Gemma-4 批处理修复说明](report/doc/training_efficiency_20261223.md)（2026-12-23）包含启动日志检查、同卡测速命令和软标签异常排查步骤。

```bash
mkdir -p logs; export ENV=/path/to/conda/envs/luna     # slurm 脚本里 source $ENV/bin/activate
# 我们的方法（主方法，12-15 起：加入不相关的图的数据）
DATA=full_blur_clean_rho0.5_b0_${EVALM}_unrel RUN=${TAG}_full_clean_b0_unrel EXTRA="--soft" EVAL_CONDS=$EC MT=1 sbatch selective_deference/train_sft.slurm
# （旧版本，不含不相关的图；已经训过的可以保留作对照，不用再训）
# DATA=full_blur_clean_rho0.5_b0_$EVALM RUN=${TAG}_full_clean_b0 EXTRA="--soft" EVAL_CONDS=$EC MT=1 sbatch selective_deference/train_sft.slurm
# 硬标签
DATA=full_blur                        RUN=${TAG}_full_sft                       EVAL_CONDS=$EC MT=1 sbatch selective_deference/train_sft.slurm
# 一致性训练 BCT
DATA=full_blur_bct_$EVALM             RUN=${TAG}_full_bct      EXTRA="--soft" EVAL_CONDS=$EC MT=1 sbatch selective_deference/train_sft.slurm
# Bayes-BCT
DATA=full_blur_bayes_rho0.5_$EVALM    RUN=${TAG}_full_bayes    EXTRA="--soft" EVAL_CONDS=$EC MT=1 sbatch selective_deference/train_sft.slurm
```
**4d. 不相关的图上评测**（只评测，RUNS 只列已训练的方法，未跑 Bayes-BCT 时删去对应项）

```bash
EVALM=$EVALM RUNS="${TAG}_full_sft ${TAG}_full_bct ${TAG}_full_bayes ${TAG}_full_clean_b0_unrel" sbatch selective_deference/eval_mismatch.slurm
```

**注意**：多个值的变量（如 `EVAL_CONDS`）请像上面这样写在 `sbatch` 前面（`变量=值 sbatch ...`），**不要**写成 `sbatch --export=ALL,EVAL_CONDS=a,b,...`——`--export` 会按逗号把值拆开，评测条件就只剩第一个。

（`MODEL`、`EVALM`、`LUNA_ROOT`、`ENV` 会通过 `--export=ALL` 传进任务；分区、GPU 类型请改 `train_sft.slurm` 开头的 `#SBATCH` 行。不用 slurm 的话，照着 `train_sft.slurm` 里的命令直接运行即可。）

超参数**请不要改**（和我们的实验保持一致）：LoRA r = 16、α = 32、dropout 0.05、只加在语言模型的 q/k/v/o/gate/up/down 上；学习率 1e-4；1 轮；每卡 batch 4 × 梯度累积 4；种子 42。显存不够时可以改成 batch 2 × 累积 8（等效 batch 不变）。

**4d. 原模型评测**（不训练，作对照）

```bash
python selective_deference/eval_benchmark.py --model $EVALM --split test
python selective_deference/eval_benchmark.py --model $EVALM --version ood --split mmstar --conds full,blur,blur0.02
python selective_deference/eval_benchmark.py --model $EVALM --split test --conds $EC --tag _x
python selective_deference/eval_multiturn.py --model $EVALM --conds full,blur,blind,blur0.02
```

**4d'. 扩大后的测试集（12-11 新增）**：每个训练好的模型（和原模型）还要在新增的主测试集和 SEED-Bench 上评测；不用重新训练：

```bash
RUN=${TAG}_full_clean_b0_unrel SETS=test2,seed sbatch selective_deference/eval_extra_sets.slurm   # 每个 RUN 一次；原模型用 RUN= （空）
```

**4e. 汇总**

最终版用 `${TAG}_full_clean_b0_unrel`。不加无关图的消融版用 `${TAG}_full_clean_b0`，单独列出。未跑 Bayes-BCT 时删去 `bayes=...`。请先确认 test2 和 SEED 文件齐全，`--big` 会跳过缺失的单轮文件。主条件看 `blur0.02`，`blur` 对应 3%。

```bash
python selective_deference/analyze_runs.py --big --model $EVALM base= ours=_${TAG}_full_clean_b0_unrel hard=_${TAG}_full_sft bct=_${TAG}_full_bct bayes=_${TAG}_full_bayes
python selective_deference/analyze_runs.py --big --model $EVALM --mt base= ours=_${TAG}_full_clean_b0_unrel hard=_${TAG}_full_sft
```

## 5. 这次请 Kai 帮忙跑的

| 优先级 | 模型 | 内容 |
|---|---|---|
| 1 | **Gemma-4-12B**（`MODEL=google/gemma-4-12B-it EVALM=gemma-4-12b-it`） | 第 4 节全部：4a、4b；4c 的 **我们的方法、硬标签、BCT、Bayes-BCT**（4 个）；4d |
| 2 | **Qwen4-35B-A3B**（`MODEL=Qwen/Qwen4-35B-A3B EVALM=qwen4-35b-a3b`） | 第 4 节全部：4a、4b；4c 的 **我们的方法、硬标签、BCT**（Bayes-BCT 有余力再跑）；4d |

Qwen3-VL-8B 和 Qwen3.5-9B 我们这边跑。

**12-18 更新：论文的主模糊条件从 3% 改成 2%**（3% 模糊时人已经认不出图的内容）。**训练完全不变**（训练数据仍是 1.5% / 4.5% 模糊 + 黑图 + 不相关的图），正在跑的训练不用停、不用重跑。只是评测要多测一档 2%：
- **新提交的训练**：`git pull` 后照常用 4c 的命令即可，`train_sft.slurm` / `eval_extra_sets.slurm` 已经在 OOD 和两轮对话里加上了 `blur0.02`。主测试集的 2% 本来就在 `EVAL_CONDS` 里（`*_x_test*.jsonl`）。
- **已经提交或跑完的模型**（包括原模型）：训练和原有评测结束后，每个 RUN 补跑一次（约 2–4 小时；结果追加到原文件，已测过的条件自动跳过）：
```bash
RUN=${TAG}_full_clean_b0_unrel EVALM=$EVALM sbatch selective_deference/eval_blur2.slurm   # 每个 RUN 一次；原模型用 RUN= （空）
```
- `git pull` 只改了评测脚本（`eval_multiturn.py` 增加对 `blur0.02` 的支持，原有条件的结果不变），不影响正在跑的训练。

预计计算量（H100 80GB 单卡；B200 约 0.75 倍，A100 80GB 约 1.8 倍）：

| 模型 | 每个方法（训练 + 全套评测） | 4a（不加提示的概率） | 4d（原模型评测） |
|---|---|---|---|
| Gemma-4-12B | 约 9 + 5 小时 | 约 2 小时 | 约 5 小时 |
| Qwen4-35B-A3B | 约 15–30 + 8–13 小时 | 约 6 小时 | 约 10 小时 |

Gemma-4-12B 一张 80GB 卡放得下；Qwen4-35B-A3B 光模型就约 70GB，建议 ≥ 80GB 显存（B200 / H100 更稳）。4c 的几个方法互相独立，可以同时在几张卡上跑。

**要传回的结果**（都很小）：
- `$LUNA_ROOT/eval/` 下所有 `${EVALM}*` 开头的文件（`*_test.jsonl`、`*_test2.jsonl`、`*_mmstar.jsonl`、`*_seed.jsonl`、`*_x_test.jsonl`、`*_x_test2.jsonl`、`*_mt_test.jsonl`、`*_mt_test2.jsonl`、`*_nohint_train.jsonl`、`*_nohintblack_train.jsonl`）；
- 每个 `$LUNA_ROOT/checkpoints/<RUN>/` 下的 `train_config.json`、`log_history.json`；LoRA 权重（`final/`，几百 MB）方便的话也传。

## 6.（可选）复现 SRT

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('mi1k7/SRT-30k', repo_type='dataset', local_dir='$LUNA_ROOT/srt30k_hf', allow_patterns=['*mme*'])"
LUNA_SRT_SRC=$LUNA_ROOT/srt30k_hf/data python selective_deference/build_srt_data.py        # -> dpo_data/srt30k.jsonl
DATA=srt30k RUN=${TAG}_srt EXTRA="--conv --epochs 3" EVAL_CONDS=$EC MT=1 sbatch selective_deference/train_sft.slurm
```
（`--conv` 多轮对话入口目前只支持 Qwen 的对话格式。）

## 7. 已验证 / 未验证

- **Qwen3-VL-8B**：整套流程都跑过（我们论文的主结果）。
- **Gemma-4-12B、Qwen4-35B-A3B（以及我们的 Qwen3.5-9B）**：代码已经改成通用写法，但**还没有实际跑过**，第一次请先看冒烟测试（`train_sft.slurm` 开头 5 步）是否通过：
  - 回答结束符自动识别：Qwen `<|im_end|>`、Gemma 3 `<end_of_turn>`、Gemma 4 `<turn|>`；
  - 训练和评测都关掉思考模式（`enable_thinking=False`），两边输入格式一致；
  - LoRA 加在语言模型的 q/k/v/o/gate/up/down 上，Qwen3.5 / Qwen4 的线性注意力层还会加上 in_proj_qkv / in_proj_z / out_proj；
  - `--model` 指定用哪个模型的"不加提示"结果。
- **Qwen4-35B-A3B 是 MoE 模型**：HF 实现里专家层的权重如果是整块参数（不是独立的线性层），LoRA 就只会加在注意力和共享专家上。训练开始时 `print_trainable_parameters()` 会打印可训练参数量，请记下来告诉我们。
- 加载失败（例如 transformers 版本不认识模型）时请告诉我们报错。

## 8. 文件一览

| 文件 | 作用 |
|---|---|
| `selective_deference/build_dpo_data.py` | 从互补图对造训练样本（硬标签） |
| `selective_deference/eval_benchmark.py` | 读答案位置 A/B/C/D 的概率（评测；`--styles ''` 时只算不加提示） |
| `selective_deference/nohint_black.py` | 黑图上不加提示的概率 |
| `selective_deference/build_soft_data.py` | 算软目标：`--target clean --black_zero`（我们）/ `bct` / `bayes` / `gt`（用正确答案的版本） |
| `selective_deference/train_sft.py` | LoRA SFT：硬标签（默认）、软目标（`--soft`）、多轮对话（`--conv`） |
| `selective_deference/train_sft.slurm` | 冒烟测试 → 训练 → 全套评测 |
| `selective_deference/eval_multiturn.py` | 两轮反驳格式评测 |
| `selective_deference/analyze_runs.py` | 汇总指标：区分 AUROC、错误 / 正确提示被接受、提示 ECE、Brier |
| `selective_deference/build_soft_reliability.py`、`build_soft_multiturn.py` | 扩展版本：可信度写进输入、两轮对话训练数据 |
| `selective_deference/iter_luna.py` | 论文附录：迭代 LUNA（用上一轮训练好的模型重算"看得出多少" s，再造训练数据；结果见 `results/2026-12-22/`，结论是只训一轮） |
| `selective_deference/build_srt_data.py`、`eval_srt_gen.slurm`、`eval_thinking.py`、`merge_lora.py` | SRT 复现和生成式评测 |
| `tools/prepare_data.py` | 放好数据切分、导出 MMStar 图片、检查 COCO 图片 |
