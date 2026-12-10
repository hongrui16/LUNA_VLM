"""
Multi-Model Layer-wise Probing — Last Text Token Position
==========================================================
与 probing_experiment.py 的区别：
  1. 探针位置：最后一个文本 token 的 hidden state（而非 visual token 均值）
     即 input_ids 序列中，非图像 token 的最后一个位置。
     这是 LLM 生成第一个输出 token 之前整合了所有视觉和文本信息的状态，
     也是"决策"实际发生的地方。
  2. class_weight='balanced'：处理 VS/LSC 类别不平衡
  3. 评估指标：balanced_accuracy_score（chance=0.5，与 imbalance 无关）

用法：
  python probing_last_token.py \
      --models qwen2.5-vl \
      --result_dir /path/to/results/ \
      --metadata /path/to/local_data_cache/metadata_v2.json \
      --output_dir ./probing_last_token_output \
      --max_samples 200          # pilot 阶段

  python probing_last_token.py \
      --models all \
      --result_dir /path/to/results/ \
      --metadata /path/to/local_data_cache/metadata_v2.json \
      --output_dir ./probing_last_token_output
"""

import os
import json
import argparse
import gc
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# HF token: export HF_TOKEN in your shell if a gated model needs it (not stored in code)
# ============================================================================
# 模型配置
# ============================================================================

MODEL_CONFIGS = {
    "qwen2.5-vl": {
        "path": "Qwen/Qwen2.5-VL-7B-Instruct",
        "result_file": "qwen2.5-vl_results.json",
        "arch": "qwen25vl",
    },
    "qwen2.5-vl-72b": {
        "path": "Qwen/Qwen2.5-VL-72B-Instruct",
        "result_file": "qwen2.5-vl-72b_results.json",
        "arch": "qwen25vl",
        "load_in_4bit": True,
    },
    "llava-next": {
        "path": "llava-hf/llava-v1.6-vicuna-7b-hf",
        "result_file": "llava-next_results.json",
        "arch": "llava_next",
    },
    "llama-3.2-vision": {
        "path": "meta-llama/Llama-3.2-11B-Vision-Instruct",
        "result_file": "llama-3.2-vision_results.json",
        "arch": "llama32",
    },
    "phi-3.5-vision": {
        "path": "microsoft/Phi-3.5-vision-instruct",
        "result_file": "phi-3.5-vision_results.json",
        "arch": "phi35",
    },
    "pixtral": {
        "path": "mistral-community/pixtral-12b",
        "result_file": "pixtral_results.json",
        "arch": "pixtral",
    },
    "molmo2": {
        "path": "allenai/Molmo2-4B",
        "result_file": "molmo2_results.json",
        "arch": "molmo2",
    },
    "qwen3-vl-8b": {
        "path": "Qwen/Qwen3-VL-8B-Instruct",
        "result_file": "qwen3-vl-8b_results.json",
        "arch": "qwen3vl",
    },
    "qwen3-vl-32b": {
        "path": "Qwen/Qwen3-VL-32B-Instruct",
        "result_file": "qwen3-vl-32b_results.json",
        "arch": "qwen3vl",
    },
    "qwen3-vl-235b": {
        # FP8 needs sm_89+ (Ada/Hopper) and A100 is sm_80 → use bnb 4-bit on BF16
        # checkpoint with aggressive max_memory cap on GPU 0 + offload_state_dict
        # to dodge the bnb staging-buffer accumulation OOM.
        "path": "Qwen/Qwen3-VL-235B-A22B-Instruct",
        "result_file": "qwen3-vl-235b_results.json",
        "arch": "qwen3vl_moe",
        "load_in_4bit": True,
    },
}

ALL_MODELS = list(MODEL_CONFIGS.keys())

# ============================================================================
# Taxonomy 重建
# ============================================================================


TAU_LAD = 1.5
TAU_VNS = 1.0
TAU_CS  = 0.0


def get_taxonomy_label(sample):
    lad = sample['LAD_results']['LAD_delta']
    vns = sample.get('float_vns_topk_mean_kl_blind')
    cs  = sample['LAD_results']['competition']
    if lad <= TAU_LAD:
        return 'PB'
    if vns is None or vns <= TAU_VNS:
        return 'LSC'
    if cs > TAU_CS:
        return 'VS'
    return 'RR'


def load_labeled_samples(result_json, target_labels=('VS', 'LSC', 'PB', 'RR')):
    with open(result_json) as f:
        data = json.load(f)
    samples, counts = [], {l: 0 for l in target_labels}
    for s in data:
        label = get_taxonomy_label(s)
        if label not in target_labels:
            continue
        # 不过滤 correct_full，全部 1000 个样本都要
        samples.append({
            'global_id':  s['global_id'],
            'question':   s['question'],
            'answer_gt':  s['answer_gt'],
            'label':      label,
            'is_correct': s.get('bool_is_correct_full', False),
            'task':       s.get('task', 'unknown'),
        })
        counts[label] += 1
    print(f"  标签分布 (全部样本): " +
          ", ".join(f"{l}={c}" for l, c in counts.items()) +
          f"  合计={len(samples)}")
    return samples


def build_image_map(metadata_path):
    with open(metadata_path) as f:
        metadata = json.load(f)
    return {item['global_id']: item['img_path'] for item in metadata}


def load_image(global_id, img_map):
    path = img_map.get(global_id)
    if path is None:
        raise FileNotFoundError(f"global_id={global_id} not in metadata")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Image not found: {path}")
    return Image.open(path).convert('RGB')


# ============================================================================
# Probing Wrapper 基类
# ============================================================================

class ProbingWrapper:
    """
    探针位置：最后一个文本 token 的 hidden state。

    _get_image_token_mask(inputs) 返回图像 token 的 bool mask，
    用于排除图像 token，找到最后一个文本 token 的位置。
    """

    def _get_last_text_token_idx(self, inputs) -> int:
        """
        返回 input_ids 序列中最后一个非图像 token 的索引。
        即 add_generation_prompt=True 时，序列末尾的 assistant 开始符号位置。
        """
        ids = inputs['input_ids'][0].cpu()
        image_mask = self._get_image_token_mask(inputs)  # bool [seq_len]
        text_positions = (~image_mask).nonzero(as_tuple=True)[0]
        if len(text_positions) == 0:
            return len(ids) - 1  # fallback
        return int(text_positions[-1])

    @torch.no_grad()
    def extract_last_token_hidden_states(
        self, image: Image.Image, prompt: str
    ) -> torch.Tensor:
        """
        Returns: [num_layers, hidden_dim] float32 CPU
        每层是最后一个文本 token 的 hidden state。
        """
        inputs = self._build_inputs(image, prompt)
        inputs_gpu = {k: v.to(self.model.device) if hasattr(v, 'to') else v
                      for k, v in inputs.items()}
        last_idx = self._get_last_text_token_idx(inputs)
        extra = self._forward_kwargs(inputs_gpu)

        outputs = self.model(**inputs_gpu, output_hidden_states=True, **extra)

        # hidden_states[0] 是 embedding 层，跳过
        layer_vecs = []
        for hs in outputs.hidden_states[1:]:
            vec = hs[0, last_idx, :]          # [hidden_dim]
            layer_vecs.append(vec.float().cpu())

        return torch.stack(layer_vecs, 0)     # [num_layers, hidden_dim]

    def unload(self):
        for attr in ['model', 'processor']:
            if hasattr(self, attr):
                delattr(self, attr)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ============================================================================
# 各模型实现
# ============================================================================

class Qwen25VLProbing(ProbingWrapper):
    IMAGE_PAD_ID = 151655   # <|image_pad|>

    def __init__(self, model_path, load_in_4bit=False):
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
        self.processor = AutoProcessor.from_pretrained(model_path)
        if load_in_4bit:
            from transformers import BitsAndBytesConfig
            bnb = BitsAndBytesConfig(load_in_4bit=True,
                                     bnb_4bit_compute_dtype=torch.float16,
                                     bnb_4bit_quant_type="nf4")
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_path, quantization_config=bnb, device_map="auto")
        else:
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_path, torch_dtype=torch.float16, device_map="auto")
        self.model.eval()
        print(f"  layers={self.model.config.num_hidden_layers}, hidden={self.model.config.hidden_size}")

    def _build_inputs(self, image, prompt):
        msgs = [{"role": "user", "content": [{"type": "image", "image": image},
                                              {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(msgs, tokenize=False,
                                                   add_generation_prompt=True)
        return self.processor(text=[text], images=[image], return_tensors="pt", padding=True)

    def _get_image_token_mask(self, inputs):
        return (inputs['input_ids'][0] == self.IMAGE_PAD_ID).cpu()

    def _forward_kwargs(self, inputs_gpu):
        return {}


class Qwen3VLProbing(ProbingWrapper):
    """
    Dense Qwen3-VL (e.g., Qwen/Qwen3-VL-8B-Instruct).
    Chat template / image token are identical to Qwen2.5-VL; only the
    model class changes.
    """

    def __init__(self, model_path, load_in_4bit=False):
        from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
        self.processor = AutoProcessor.from_pretrained(model_path)
        if load_in_4bit:
            from transformers import BitsAndBytesConfig
            bnb = BitsAndBytesConfig(load_in_4bit=True,
                                     bnb_4bit_compute_dtype=torch.bfloat16,
                                     bnb_4bit_quant_type="nf4")
            self.model = Qwen3VLForConditionalGeneration.from_pretrained(
                model_path, quantization_config=bnb, device_map="auto")
        else:
            self.model = Qwen3VLForConditionalGeneration.from_pretrained(
                model_path, dtype=torch.bfloat16, device_map="auto")
        self.model.eval()
        # Resolve image-pad token id from the tokenizer (Qwen3-VL preserves Qwen2.5 conv)
        tok = self.processor.tokenizer
        self.IMAGE_PAD_ID = tok.convert_tokens_to_ids("<|image_pad|>")
        n_layers = (getattr(self.model.config, 'num_hidden_layers', None)
                    or getattr(getattr(self.model.config, 'text_config', None),
                               'num_hidden_layers', None))
        hidden = (getattr(self.model.config, 'hidden_size', None)
                  or getattr(getattr(self.model.config, 'text_config', None),
                             'hidden_size', None))
        print(f"  layers={n_layers}, hidden={hidden}, image_pad_id={self.IMAGE_PAD_ID}")

    def _build_inputs(self, image, prompt):
        msgs = [{"role": "user", "content": [{"type": "image", "image": image},
                                              {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(msgs, tokenize=False,
                                                   add_generation_prompt=True)
        return self.processor(text=[text], images=[image], return_tensors="pt", padding=True)

    def _get_image_token_mask(self, inputs):
        return (inputs['input_ids'][0] == self.IMAGE_PAD_ID).cpu()

    def _forward_kwargs(self, inputs_gpu):
        return {}


class Qwen3VLMoeProbing(Qwen3VLProbing):
    """
    MoE Qwen3-VL (e.g., Qwen/Qwen3-VL-235B-A22B-Instruct).
    Same chat template + image token as dense Qwen3-VL; only loader changes.
    """

    def __init__(self, model_path, load_in_4bit=False):
        from transformers import Qwen3VLMoeForConditionalGeneration, AutoProcessor
        self.processor = AutoProcessor.from_pretrained(model_path)
        # bnb 4-bit on MoE has a staging-buffer bug: shards are first loaded as
        # bf16 onto GPU 0 before being quantized and dispatched. With 96 shards
        # the bf16 buffer accumulation OOMs GPU 0 even though final 4-bit weights
        # would easily fit. Workaround: aggressive low cap on GPU 0 so accelerate
        # places most layers on GPUs 1-3, plus offload_state_dict=True to flush
        # CPU-resident shards before final dispatch.
        n_gpus = torch.cuda.device_count()
        if n_gpus >= 4:
            max_memory = {0: "15GiB", 1: "55GiB", 2: "55GiB", 3: "55GiB"}
            for i in range(4, n_gpus):
                max_memory[i] = "55GiB"
        else:
            max_memory = {i: "75GiB" for i in range(n_gpus)}
        max_memory["cpu"] = "300GiB"
        print(f"  Qwen3VLMoeProbing: visible GPUs={n_gpus}, max_memory={max_memory}")
        if load_in_4bit:
            from transformers import BitsAndBytesConfig
            bnb = BitsAndBytesConfig(load_in_4bit=True,
                                     bnb_4bit_compute_dtype=torch.bfloat16,
                                     bnb_4bit_quant_type="nf4")
            self.model = Qwen3VLMoeForConditionalGeneration.from_pretrained(
                model_path, quantization_config=bnb,
                device_map="auto", max_memory=max_memory)
        else:
            self.model = Qwen3VLMoeForConditionalGeneration.from_pretrained(
                model_path, dtype="auto",
                device_map="auto", max_memory=max_memory)
        self.model.eval()
        tok = self.processor.tokenizer
        self.IMAGE_PAD_ID = tok.convert_tokens_to_ids("<|image_pad|>")
        n_layers = (getattr(self.model.config, 'num_hidden_layers', None)
                    or getattr(getattr(self.model.config, 'text_config', None),
                               'num_hidden_layers', None))
        hidden = (getattr(self.model.config, 'hidden_size', None)
                  or getattr(getattr(self.model.config, 'text_config', None),
                             'hidden_size', None))
        print(f"  layers={n_layers}, hidden={hidden}, image_pad_id={self.IMAGE_PAD_ID}")


class LLaVANextProbing(ProbingWrapper):
    def __init__(self, model_path, load_in_4bit=False):
        from transformers import LlavaNextForConditionalGeneration, LlavaNextProcessor
        self.processor = LlavaNextProcessor.from_pretrained(model_path)
        self.model = LlavaNextForConditionalGeneration.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, device_map="auto")
        self.model.eval()
        tok = self.processor.tokenizer
        self.img_token_id = next(
            (tok.convert_tokens_to_ids(t) for t in ['<image>', 'IMAGE']
             if tok.convert_tokens_to_ids(t) != tok.unk_token_id), 32000)
        print(f"  layers={self.model.config.text_config.num_hidden_layers}, img_token_id={self.img_token_id}")

    def _build_inputs(self, image, prompt):
        text = f"USER: <image>\n{prompt} ASSISTANT:"
        return self.processor(text=text, images=image, return_tensors="pt")

    def _get_image_token_mask(self, inputs):
        return (inputs['input_ids'][0] == self.img_token_id).cpu()

    def _forward_kwargs(self, inputs_gpu):
        return {}


class Llama32VisionProbing(ProbingWrapper):
    def __init__(self, model_path, load_in_4bit=False):
        from transformers import MllamaForConditionalGeneration, AutoProcessor
        self.processor = AutoProcessor.from_pretrained(model_path)
        self.model = MllamaForConditionalGeneration.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, device_map="auto")
        self.model.eval()
        tok = self.processor.tokenizer
        self.img_token_id = next(
            (tok.convert_tokens_to_ids(t) for t in ['<|image|>', '<image>']
             if tok.convert_tokens_to_ids(t) not in [tok.unk_token_id, None]), 128256)
        n = self.model.config.text_config.num_hidden_layers
        print(f"  layers={n}, img_token_id={self.img_token_id}")

    def _build_inputs(self, image, prompt):
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        txt = self.processor.apply_chat_template(msgs, add_generation_prompt=True)
        return self.processor(image, txt, return_tensors="pt")

    def _get_image_token_mask(self, inputs):
        ids = inputs['input_ids'][0].cpu()
        mask = (ids == self.img_token_id)
        # Llama-3.2 cross-attention：image token 数量可能是 0（token 在 pixel_values 里）
        # 如果没找到就返回全 False，_get_last_text_token_idx 会取最后一个 token
        return mask.bool()

    def _forward_kwargs(self, inputs_gpu):
        return {}


class Phi35VisionProbing(ProbingWrapper):
    def __init__(self, model_path, load_in_4bit=False):
        from transformers import AutoModelForCausalLM, AutoProcessor
        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, device_map="auto",
            trust_remote_code=True, _attn_implementation="eager")
        self.model.eval()
        tok = self.processor.tokenizer
        self.img_token_id = next(
            (tok.convert_tokens_to_ids(t) for t in ['<|image_1|>', '<image_1>', '<image>']
             if tok.convert_tokens_to_ids(t) not in [tok.unk_token_id, None]), None)
        print(f"  layers={self.model.config.num_hidden_layers}, img_token_id={self.img_token_id}")

    def _build_inputs(self, image, prompt):
        msgs = [{"role": "user", "content": f"<|image_1|>\n{prompt}"}]
        text = self.processor.tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True)
        return self.processor(text, [image], return_tensors="pt")

    def _get_image_token_mask(self, inputs):
        ids = inputs['input_ids'][0].cpu()
        if self.img_token_id is not None:
            mask = (ids == self.img_token_id)
            if mask.sum() > 0:
                return mask.bool()
        # fallback: high-id tokens are image patches
        return (ids >= self.model.config.vocab_size - 2000).bool()

    def _forward_kwargs(self, inputs_gpu):
        return {"use_cache": False}


class PixtralProbing(ProbingWrapper):
    def __init__(self, model_path, load_in_4bit=False):
        from transformers import LlavaForConditionalGeneration, AutoProcessor
        self.processor = AutoProcessor.from_pretrained(model_path)
        if self.processor.tokenizer.pad_token is None:
            self.processor.tokenizer.pad_token = self.processor.tokenizer.eos_token
        self.model = LlavaForConditionalGeneration.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, device_map="auto")
        self.model.eval()
        tok = self.processor.tokenizer
        self.img_token_ids = set()
        for t in ['[IMG]', '<image>', '[IMG_BREAK]', '[IMG_END]']:
            tid = tok.convert_tokens_to_ids(t)
            if tid not in [tok.unk_token_id, None]:
                self.img_token_ids.add(tid)
        if not self.img_token_ids:
            self.img_token_ids = {10}
        print(f"  layers={self.model.config.text_config.num_hidden_layers}, img_token_ids={self.img_token_ids}")

    def _build_inputs(self, image, prompt):
        conv = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(conv, add_generation_prompt=True)
        return self.processor(text=[text], images=[image], return_tensors="pt", padding=True)

    def _get_image_token_mask(self, inputs):
        ids = inputs['input_ids'][0].cpu()
        mask = torch.zeros(len(ids), dtype=torch.bool)
        for tid in self.img_token_ids:
            mask |= (ids == tid)
        return mask

    def _forward_kwargs(self, inputs_gpu):
        return {}

    @torch.no_grad()
    def extract_last_token_hidden_states(self, image, prompt):
        """Override: pixel_values need bfloat16 cast"""
        inputs = self._build_inputs(image, prompt)
        inputs_gpu = {}
        for k, v in inputs.items():
            if hasattr(v, 'to'):
                if v.dtype == torch.float32:
                    v = v.to(dtype=torch.bfloat16)
                v = v.to(self.model.device)
            inputs_gpu[k] = v

        last_idx = self._get_last_text_token_idx(inputs)
        outputs = self.model(**inputs_gpu, output_hidden_states=True)

        layer_vecs = []
        for hs in outputs.hidden_states[1:]:
            layer_vecs.append(hs[0, last_idx, :].float().cpu())
        return torch.stack(layer_vecs, 0)


class Molmo2Probing(ProbingWrapper):
    def __init__(self, model_path, load_in_4bit=False):
        from transformers import AutoProcessor, AutoModelForImageTextToText
        self.processor = AutoProcessor.from_pretrained(
            model_path, trust_remote_code=True, dtype="auto", device_map="auto")
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path, trust_remote_code=True, dtype="auto", device_map="auto")
        self.model.eval()
        tok = self.processor.tokenizer
        self.img_token_id = next(
            (tok.convert_tokens_to_ids(t) for t in ['<image>', '<|image|>', '<im_patch>']
             if tok.convert_tokens_to_ids(t) not in [tok.unk_token_id, None]), None)
        n = getattr(self.model.config, 'num_hidden_layers',
                    getattr(self.model.config, 'n_layers', '?'))
        print(f"  layers={n}, img_token_id={self.img_token_id}")

    def _build_inputs(self, image, prompt):
        msgs = [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image", "image": image},
        ]}]
        return self.processor.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=True,
            return_tensors="pt", return_dict=True)

    def _get_image_token_mask(self, inputs):
        ids = inputs['input_ids'][0].cpu()
        if self.img_token_id is not None:
            mask = (ids == self.img_token_id)
            if mask.sum() > 0:
                return mask.bool()
        # fallback: first 256 tokens
        mask = torch.zeros(len(ids), dtype=torch.bool)
        mask[:min(256, len(ids))] = True
        return mask

    def _forward_kwargs(self, inputs_gpu):
        kwargs = {}
        if 'image_token_pooling' in inputs_gpu:
            kwargs['image_token_pooling'] = inputs_gpu.pop('image_token_pooling')
        return kwargs


# ============================================================================
# Wrapper 工厂
# ============================================================================

ARCH_MAP = {
    "qwen25vl":   Qwen25VLProbing,
    "llava_next": LLaVANextProbing,
    "llama32":    Llama32VisionProbing,
    "phi35":      Phi35VisionProbing,
    "pixtral":    PixtralProbing,
    "molmo2":     Molmo2Probing,
}

def load_probing_wrapper(model_name, force_4bit=False):
    cfg = MODEL_CONFIGS[model_name]
    load_in_4bit = force_4bit or cfg.get('load_in_4bit', False)
    print(f"\n加载 {model_name}  ({cfg['path']}, 4bit={load_in_4bit})")
    return ARCH_MAP[cfg['arch']](cfg['path'], load_in_4bit=load_in_4bit)


# ============================================================================
# Hidden State 提取（带缓存）
# ============================================================================

def extract_all_hidden_states(wrapper, samples, img_map, cache_path):
    if os.path.exists(cache_path):
        d = np.load(cache_path, allow_pickle=True)
        if len(d['X']) >= 10:
            print(f"  加载缓存: {cache_path}  (N={len(d['X'])})")
            return d['X'], d['y'], list(d['global_ids']), list(d['is_correct'])
        else:
            print(f"  缓存无效，重新提取...")
            os.remove(cache_path)

    # 全部标签都保留，用数字编码
    label_map = {'PB': 0, 'LSC': 1, 'VS': 2, 'RR': 3}
    X_list, y_list, gid_list, correct_list, failed = [], [], [], [], []

    for i, s in enumerate(tqdm(samples, desc="  Extracting")):
        try:
            image = load_image(s['global_id'], img_map)
            hs = wrapper.extract_last_token_hidden_states(image, s['question'])
            X_list.append(hs.numpy())
            y_list.append(label_map.get(s['label'], -1))
            gid_list.append(s['global_id'])
            correct_list.append(int(s['is_correct']))
        except Exception as e:
            failed.append(s['global_id'])
            if len(failed) <= 3:
                print(f"\n  Error {s['global_id']}: {e}")

        if (i + 1) % 50 == 0 and torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"  完成: {len(X_list)} 成功, {len(failed)} 失败")
    X          = np.array(X_list)
    y          = np.array(y_list)
    global_ids = np.array(gid_list)
    is_correct = np.array(correct_list)

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    np.savez(cache_path, X=X, y=y, global_ids=global_ids, is_correct=is_correct)
    print(f"  缓存: {cache_path}")
    return X, y, list(global_ids), list(is_correct)


# ============================================================================
# Layer-wise Probing（balanced accuracy）
# ============================================================================

def run_layerwise_probing(X, y, n_splits=5):
    N, num_layers, hidden_dim = X.shape
    print(f"  Probing: N={N}, layers={num_layers}, hidden={hidden_dim}")
    print(f"  VS={int(y.sum())}, LSC={int((y==0).sum())}")

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    mean_accs, std_accs = [], []

    for li in tqdm(range(num_layers), desc="  Probing layers"):
        Xl = X[:, li, :]
        accs = []
        for tr, va in skf.split(Xl, y):
            sc = StandardScaler().fit(Xl[tr])
            clf = LogisticRegression(
                C=1.0, max_iter=1000, random_state=42,
                solver='lbfgs', class_weight='balanced'   # 处理类别不平衡
            )
            clf.fit(sc.transform(Xl[tr]), y[tr])
            preds = clf.predict(sc.transform(Xl[va]))
            accs.append(balanced_accuracy_score(y[va], preds))  # chance=0.5
        mean_accs.append(np.mean(accs))
        std_accs.append(np.std(accs))

    return np.array(mean_accs), np.array(std_accs)


# ============================================================================
# 画图
# ============================================================================

COLORS = {
    "qwen2.5-vl":       "#E74C3C",
    "qwen2.5-vl-72b":   "#C0392B",
    "llava-next":       "#3498DB",
    "llama-3.2-vision": "#2ECC71",
    "phi-3.5-vision":   "#9B59B6",
    "pixtral":          "#F39C12",
    "molmo2":           "#1ABC9C",
}

def plot_single(mean_accs, std_accs, model_name, output_dir):
    n = len(mean_accs)
    layers = np.arange(1, n + 1)
    peak_i = int(np.argmax(mean_accs))
    peak_l, peak_a = peak_i + 1, mean_accs[peak_i]

    fig, ax = plt.subplots(figsize=(10, 5))
    c = COLORS.get(model_name, "#E74C3C")
    ax.plot(layers, mean_accs, color=c, linewidth=2.5, label='VS vs LSC probe (last text token)')
    ax.fill_between(layers, mean_accs - std_accs, mean_accs + std_accs, alpha=0.2, color=c)
    ax.axhline(0.5, color='gray', linestyle='--', linewidth=1.5, label='Chance (0.50)')
    xt = min(peak_l + 3, n - 2)
    ax.annotate(f'Peak L{peak_l}\n({peak_a:.3f})',
                xy=(peak_l, peak_a), xytext=(xt, peak_a - 0.04),
                arrowprops=dict(arrowstyle='->', color='black'), fontsize=9)
    ax.set_xlabel('LLM Layer', fontsize=12)
    ax.set_ylabel('Balanced CV Accuracy', fontsize=12)
    ax.set_title(f'Layer-wise Probing (Last Text Token): VS vs LSC — {model_name}', fontsize=13)
    ax.set_xlim(1, n); ax.set_ylim(0.40, 1.05)
    ax.legend(fontsize=10); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    # for ext in ['pdf', 'png']:
    for ext in ['png']:
        plt.savefig(os.path.join(output_dir, f'{model_name}_texturalToken.{ext}'),
                    dpi=200 if ext == 'png' else 300, bbox_inches='tight')
    plt.close()

    res = {'model': model_name, 'mean_accs': mean_accs.tolist(),
           'std_accs': std_accs.tolist(), 'peak_layer': peak_l,
           'peak_acc': float(peak_a), 'num_layers': n}
    with open(os.path.join(output_dir, f'{model_name}_texturalToken.json'), 'w') as f:
        json.dump(res, f, indent=2)
    return res


def plot_all_models(all_results, output_dir):
    fig, ax = plt.subplots(figsize=(12, 6))
    for mname, res in all_results.items():
        ma = np.array(res['mean_accs'])
        sa = np.array(res['std_accs'])
        x = np.linspace(0, 1, res['num_layers'])
        c = COLORS.get(mname, '#888888')
        ax.plot(x, ma, color=c, linewidth=2,
                label=f"{mname} (peak={res['peak_acc']:.3f} @L{res['peak_layer']})")
        ax.fill_between(x, ma - sa, ma + sa, alpha=0.1, color=c)
    ax.axhline(0.5, color='gray', linestyle='--', linewidth=1.5, label='Chance')
    ax.set_xlabel('Relative Layer Depth', fontsize=12)
    ax.set_ylabel('Balanced CV Accuracy (VS vs LSC)', fontsize=12)
    ax.set_title('Layer-wise Probing (Last Text Token) — All Models', fontsize=13)
    ax.set_xlim(0, 1); ax.set_ylim(0.40, 1.05)
    ax.legend(fontsize=9, loc='upper left'); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    for ext in ['pdf', 'png']:
        plt.savefig(os.path.join(output_dir, f'all_models_texturalToken.{ext}'),
                    dpi=200 if ext == 'png' else 300, bbox_inches='tight')
    plt.close()
    print(f"多模型对比图: {output_dir}/all_models_texturalToken.*")


# ============================================================================
# 主流程
# ============================================================================

def run_one_model(model_name, result_dir, img_map, output_dir,
                  max_samples=None, force_4bit=False,
                  skip_extraction=False, n_splits=5):

    print(f"\n{'='*60}\n {model_name}\n{'='*60}")

    result_file = os.path.join(result_dir, MODEL_CONFIGS[model_name]['result_file'])
    if not os.path.exists(result_file):
        print(f"  结果文件不存在: {result_file}，跳过")
        return None

    samples = load_labeled_samples(result_file)

    if sum(1 for s in samples if s['label'] == 'LSC') < 5:
        print(f"  LSC 样本 < 5，跳过"); return None

    # 缓存文件名与 probing 分开
    cache_path = os.path.join(output_dir, 'cache', f'{model_name}_allSamples.npz')

    if skip_extraction and os.path.exists(cache_path):
        d = np.load(cache_path, allow_pickle=True)
        X, y = d['X'], d['y']
        print(f"  跳过提取，加载缓存 X={X.shape}")
    else:
        wrapper = load_probing_wrapper(model_name, force_4bit)
        X, y, global_ids, is_correct = extract_all_hidden_states(
            wrapper, samples, img_map, cache_path)
        wrapper.unload()

    print(f"  完成: N={len(X)}, 标签分布: " +
          ", ".join(f"{l}={int((y==v).sum())}"
                    for l, v in [('PB',0),('LSC',1),('VS',2),('RR',3)]
                    if (y==v).sum() > 0))
    return {'model': model_name, 'n': len(X)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--models', nargs='+', default=['qwen2.5-vl'],
                        help=f'模型名或 all。可选: {ALL_MODELS}')
    parser.add_argument('--result_dir', required=True)
    parser.add_argument('--metadata', required=True,
                        help='metadata_v2.json 路径')
    parser.add_argument('--output_dir', default='./probing_last_token_output')
    parser.add_argument('--max_samples', type=int, default=None,
                        help='每模型最多样本数（pilot 建议 200）')
    parser.add_argument('--load_in_4bit', action='store_true')
    parser.add_argument('--skip_extraction', action='store_true')
    parser.add_argument('--n_splits', type=int, default=5)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, 'cache'), exist_ok=True)

    print("构建图像路径映射...")
    img_map = build_image_map(args.metadata)
    print(f"  共 {len(img_map)} 张图像")

    models_to_run = ALL_MODELS if args.models == ['all'] else args.models

    all_results = {}
    for mname in models_to_run:
        print(f"\n{'#'*60}\nProcessing model: {mname}\n{'#'*60}")
        try:
            if mname not in MODEL_CONFIGS:
                print(f"未知模型: {mname}，跳过"); continue
            res = run_one_model(
                model_name=mname,
                result_dir=args.result_dir,
                img_map=img_map,
                output_dir=args.output_dir,
                max_samples=args.max_samples,
                force_4bit=args.load_in_4bit,
                skip_extraction=args.skip_extraction,
                n_splits=args.n_splits,
            )
            if res is not None:
                all_results[mname] = res
        except Exception as e:
            print(f"  Error {mname}: {e}")

    if len(all_results) >= 2:
        plot_all_models(all_results, args.output_dir)

    with open(os.path.join(args.output_dir, 'summary_textural.json'), 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\n汇总: {args.output_dir}/summary_textural.json")


if __name__ == '__main__':
    main()
