from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch
from torch import nn


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")


def load_base_causal_lm(
    model_name_or_path: str,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    cache_dir: str | None = None,
) -> tuple[nn.Module, Any]:
    """Load the same Qwen-compatible model and tokenizer for training and Studio."""
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path,
        cache_dir=cache_dir,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    load_kwargs: dict[str, Any] = {
        "low_cpu_mem_usage": True,
        "attn_implementation": "sdpa",
        "cache_dir": cache_dir,
    }
    if int(transformers.__version__.split(".")[0]) >= 5:
        load_kwargs["dtype"] = dtype
        load_kwargs["use_kernels"] = False
    else:
        load_kwargs["torch_dtype"] = dtype
    base_model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        **load_kwargs,
    ).to(device)

    return base_model, tokenizer


def load_lora_causal_lm(
    model_name_or_path: str,
    device: torch.device,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.0,
    gradient_checkpointing: bool = True,
    dtype: torch.dtype = torch.bfloat16,
    cache_dir: str | None = None,
) -> tuple[nn.Module, Any]:
    """Load a HuggingFace CausalLM + Tokenizer with LoRA adapters on target device."""
    from peft import LoraConfig, get_peft_model

    base_model, tokenizer = load_base_causal_lm(model_name_or_path, device, dtype, cache_dir)
    if gradient_checkpointing:
        base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(base_model, "enable_input_require_grads"):
            base_model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    peft_model = get_peft_model(base_model, lora_cfg)
    return peft_model, tokenizer


@torch.no_grad()
def load_lora_checkpoint(model: nn.Module, path: str, device: torch.device) -> None:
    """Load a complete project .pt adapter without mixing weights from previous candidates."""
    state = torch.load(path, map_location=device, weights_only=True)["lora_state"]
    trainable = {name: param for name, param in model.named_parameters() if param.requires_grad}
    if not trainable or state.keys() != trainable.keys():
        missing = sorted(trainable.keys() - state.keys())
        extra = sorted(state.keys() - trainable.keys())
        raise ValueError(
            f"Incompatible LoRA checkpoint {path}: {len(missing)} missing, {len(extra)} unexpected keys"
        )
    for name, param in trainable.items():
        if param.shape != state[name].shape:
            raise ValueError(f"Incompatible shape for {name} in LoRA checkpoint {path}")
    for name, param in trainable.items():
        param.copy_(state[name])
