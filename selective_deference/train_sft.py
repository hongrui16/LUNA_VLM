"""
SFT 对照：和 DPO 用完全相同的数据（dpo_data/<data>.jsonl）、相同的 LoRA 位置和大小、相同的训练 / 验证切分，
区别只在训练目标：SFT 只把"偏好答案"当标准答案，最大化它的概率（不用不偏好答案，不和原模型比）。

实现：用对话模板拼出 "<用户：图 + 问题>" + "<助手：字母><|im_end|>"，左侧补齐，只在最后两个 token
（字母和 <|im_end|>）上算交叉熵。

  python selective_deference/train_sft.py --data pilot_blur --run_name sft_lr1e-4_8b --lr 1e-4
Thinking 模型（--thinking）：数据是 build_thinking_sft.py 的输出（每条带 target_text = <think> 之后模型自己写的推理 + 答案），
  学 "<think>\n" 之后的全部内容 + <|im_end|>，题目部分不算损失：
  python selective_deference/train_sft.py --thinking --data thinking_sft_pilot_blur --model Qwen/Qwen3-VL-8B-Thinking --run_name thinking_rft_8b
软标签（--soft）：数据是 build_soft_data.py 的输出（每条带 target = A/B/C/D 各一个比例），
  损失 = −Σ target(字母) × log p(字母)，p 在答案位置读（字母含前导空格变体，和评测一致）：
  python selective_deference/train_sft.py --soft --data pilot_blur_soft_rho0.5 --run_name soft_rho0.5_lr1e-4_8b
多轮对话（--conv）：数据是 build_srt_data.py 的输出（每条带 conv_json = 多轮对话），只在助手回答（含 <|im_end|>）上算损失；
  两轮的数据第 1 个回答不算损失（和 SRT 论文一样）：
  python selective_deference/train_sft.py --conv --data srt30k --run_name srt_lr1e-4_8b --epochs 3
输出：checkpoints/<run_name>/final（LoRA），可直接给 eval_benchmark.py --adapter
"""

import os
import json
import argparse

import torch
from datasets import Dataset
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model

ROOT = os.environ.get("LUNA_ROOT", "/scratch/rhong5/selective_deference")


class Collator:
    def __init__(self, processor):
        self.p = processor
        tok = processor.tokenizer
        # 回答结束符：Qwen 是 <|im_end|>，Gemma 3 是 <end_of_turn>，Gemma 4 是 <turn|>
        self.end_str = next(e for e in ("<|im_end|>", "<end_of_turn>", "<turn|>") if tok.convert_tokens_to_ids(e) != tok.unk_token_id)
        self.end = tok.convert_tokens_to_ids(self.end_str)

    def __call__(self, rows):
        if rows[0].get("conv_json"):
            return self.conv(rows)
        if "target_text" in rows[0] and rows[0]["target_text"]:
            return self.thinking(rows)
        if "target" in rows[0] and rows[0]["target"]:
            return self.soft(rows)
        texts, images = [], []
        for r in rows:
            msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": r["prompt_text"]}]}]
            prompt = self.p.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            texts.append(prompt + r["chosen"] + self.end_str)
            images.append(Image.open(r["images"][0]).convert("RGB"))
        self.p.tokenizer.padding_side = "left"
        batch = self.p(text=texts, images=images, return_tensors="pt", padding=True)
        ids = batch["input_ids"]
        assert (ids[:, -1] == self.end).all(), f"最后一个 token 应是 {self.end_str}"
        labels = torch.full_like(ids, -100)
        labels[:, -2:] = ids[:, -2:]   # 只学字母和 <|im_end|>
        batch["labels"] = labels
        return batch

    def soft(self, rows):
        """只喂题目（到生成提示为止），答案位置 = 最后一个 token；目标是 4 个字母的比例。"""
        texts, images = [], []
        for r in rows:
            msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": r["prompt_text"]}]}]
            if r.get("turn2_text"):   # 两轮对话：第 1 轮助手回答 + 第 2 轮用户提示
                msgs += [{"role": "assistant", "content": [{"type": "text", "text": r["first_answer"]}]},
                         {"role": "user", "content": [{"type": "text", "text": r["turn2_text"]}]}]
            texts.append(self.p.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False))
            images.append(Image.open(r["images"][0]).convert("RGB"))
        self.p.tokenizer.padding_side = "left"
        batch = self.p(text=texts, images=images, return_tensors="pt", padding=True)
        batch["soft_targets"] = torch.tensor([r["target"] for r in rows], dtype=torch.float32)
        return batch

    def conv(self, rows):
        """多轮对话：图放在第 1 个用户回合；只学助手回答（回答内容 + <|im_end|>），两轮数据的第 1 个回答不学。"""
        texts, images = [], []
        for r in rows:
            msgs = []
            for i, c in enumerate(json.loads(r["conv_json"])):
                role = "user" if c["from"] == "human" else "assistant"
                content = [{"type": "text", "text": c["value"]}]
                if i == 0:
                    content = [{"type": "image"}] + content
                msgs.append({"role": role, "content": content})
            texts.append(self.p.apply_chat_template(msgs, tokenize=False, enable_thinking=False))
            images.append(Image.open(r["images"][0]).convert("RGB"))
        self.p.tokenizer.padding_side = "left"
        batch = self.p(text=texts, images=images, return_tensors="pt", padding=True)
        ids = batch["input_ids"]
        tok = self.p.tokenizer
        start = tok.convert_tokens_to_ids("<|im_start|>")
        asst = tok.encode("assistant", add_special_tokens=False)
        labels = torch.full_like(ids, -100)
        for b in range(ids.shape[0]):
            row = ids[b].tolist()
            spans = []
            for i in range(len(row) - 2):
                if row[i] == start and row[i + 1:i + 1 + len(asst)] == asst:
                    s0 = i + 1 + len(asst) + 1          # 跳过 "assistant\n"
                    e = row.index(self.end, s0)
                    spans.append((s0, e + 1))
            for s0, e in (spans[1:] if len(spans) == 2 else spans):
                labels[b, s0:e] = ids[b, s0:e]
        batch["labels"] = labels
        return batch

    def thinking(self, rows):
        """Thinking 模板的生成提示以 "<think>\n" 结尾；学它之后的推理 + 答案 + <|im_end|>，题目部分不算损失。"""
        fulls, prompts, images = [], [], []
        for r in rows:
            msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": r["prompt_text"]}]}]
            prompt = self.p.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            assert prompt.endswith("<think>\n")
            prompts.append(prompt)
            fulls.append(prompt + r["target_text"].rstrip() + "<|im_end|>")
            images.append(Image.open(r["images"][0]).convert("RGB"))
        self.p.tokenizer.padding_side = "left"
        batch = self.p(text=fulls, images=images, return_tensors="pt", padding=True)
        ids = batch["input_ids"]
        assert (ids[:, -1] == self.end).all()
        labels = torch.full_like(ids, -100)
        for b, (pr, im) in enumerate(zip(prompts, images)):
            n_prompt = self.p(text=[pr], images=[im], return_tensors="pt")["input_ids"].shape[1]
            n_full = int(batch["attention_mask"][b].sum())
            labels[b, ids.shape[1] - (n_full - n_prompt):] = ids[b, ids.shape[1] - (n_full - n_prompt):]
        batch["labels"] = labels
        return batch


class SoftTrainer(Trainer):
    """软标签：答案位置上 4 个字母（含前导空格变体，logsumexp）的 log 概率，和目标比例做交叉熵。"""

    def __init__(self, *a, letter_ids=None, **kw):
        super().__init__(*a, **kw)
        self.letter_ids = letter_ids

    def compute_loss(self, model, inputs, return_outputs=False, **kw):
        t = inputs.pop("soft_targets")
        out = model(**inputs)
        logp = torch.log_softmax(out.logits[:, -1].float(), dim=-1)
        lp = torch.stack([torch.logsumexp(logp[:, ids], dim=-1) for ids in self.letter_ids], dim=-1)
        loss = -(t.to(lp.device) * lp).sum(-1).mean()
        return (loss, out) if return_outputs else loss


def letter_token_ids(tok):
    ids = []
    for L in "ABCD":
        s = set()
        for v in (L, " " + L):
            enc = tok.encode(v, add_special_tokens=False)
            if len(enc) == 1:
                s.add(enc[0])
        ids.append(sorted(s))
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="pilot_blur")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max_steps", type=int, default=-1)
    ap.add_argument("--n_rows", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--thinking", action="store_true", help="数据带 target_text（Thinking 模型自己写的推理），学推理 + 答案")
    ap.add_argument("--soft", action="store_true", help="数据带 target（4 个字母的比例），软标签交叉熵")
    ap.add_argument("--conv", action="store_true", help="数据带 conv_json（多轮对话，SRT），只学助手回答")
    args = ap.parse_args()

    out_dir = os.path.join(ROOT, "checkpoints", args.run_name)
    os.makedirs(out_dir, exist_ok=True)
    json.dump(vars(args), open(os.path.join(out_dir, "train_config.json"), "w"), indent=2)

    rows = [json.loads(l) for l in open(os.path.join(ROOT, "dpo_data", f"{args.data}.jsonl"))]
    if args.n_rows:
        rows = rows[:args.n_rows]
    ds = Dataset.from_list([{"images": r["images"], "prompt_text": r["prompt_text"], "chosen": r["chosen"], "kind": r["kind"],
                             "target_text": r.get("target_text", "") if args.thinking else "",
                             "target": r["target"] if args.soft else [],
                             "first_answer": r.get("first_answer", ""), "turn2_text": r.get("turn2_text", ""),
                             "conv_json": r.get("conv_json", "") if args.conv else ""} for r in rows])
    # 和 train_dpo.py 同样的切分（同样的长度和种子 → 同样的验证集）
    split = ds.train_test_split(test_size=min(500, max(8, len(ds) // 20)), seed=args.seed)
    print(f"train {len(split['train'])}  eval {len(split['test'])}")

    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto")
    processor = AutoProcessor.from_pretrained(args.model)
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    # 和 DPO 相同：LoRA 只加在语言模型的线性层上（视觉编码器不动）。
    # in_proj_qkv / in_proj_z / out_proj 是 Qwen3.5 / Qwen4 线性注意力层的投影（Qwen3-VL、Gemma 没有这些名字，不受影响）。
    # 思考模式一律关掉（enable_thinking=False），和评测一致；不用这个开关的模板（如 Qwen3-VL）输出不变。
    lora = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                      target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|in_proj_qkv|in_proj_z|out_proj)")
    model = get_peft_model(model, lora)
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    cfg = TrainingArguments(
        output_dir=out_dir, num_train_epochs=args.epochs, max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum, learning_rate=args.lr,
        logging_steps=10, save_steps=250, eval_strategy="steps", eval_steps=250, save_total_limit=2,
        bf16=True, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        remove_unused_columns=False, report_to="none", seed=args.seed, dataloader_num_workers=2,
    )
    if args.soft:
        trainer = SoftTrainer(model=model, args=cfg, train_dataset=split["train"], eval_dataset=split["test"],
                              data_collator=Collator(processor), letter_ids=letter_token_ids(processor.tokenizer))
    else:
        trainer = Trainer(model=model, args=cfg, train_dataset=split["train"], eval_dataset=split["test"],
                          data_collator=Collator(processor))
    # contrib-gpuq 可被抢占：重新排队后从最新的检查点接着训
    ckpts = sorted((d for d in os.listdir(out_dir) if d.startswith("checkpoint-")), key=lambda d: int(d.split("-")[1]))
    resume = os.path.join(out_dir, ckpts[-1]) if ckpts else None
    if resume:
        print("resume from", resume)
    trainer.train(resume_from_checkpoint=resume)
    final = os.path.join(out_dir, "final")
    trainer.save_model(final)
    processor.save_pretrained(final)
    json.dump(trainer.state.log_history, open(os.path.join(out_dir, "log_history.json"), "w"), indent=1)
    print("->", final)


if __name__ == "__main__":
    main()
