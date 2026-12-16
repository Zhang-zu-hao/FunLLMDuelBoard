from __future__ import annotations

import json
from pathlib import Path

import torch


def load_tokenizer(model_name: str):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True, padding_side="right")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_causal_lm(model_name: str, local_rank: int, *, attn: str = "sdpa"):
    from transformers import AutoModelForCausalLM

    dtype = torch.bfloat16
    kwargs = dict(trust_remote_code=True, torch_dtype=dtype, attn_implementation=attn)
    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    except TypeError:
        kwargs.pop("attn_implementation", None)
        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    except Exception:
        kwargs.pop("attn_implementation", None)
        kwargs["attn_implementation"] = "eager"
        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    model.to(f"cuda:{local_rank}")
    model.config.use_cache = False
    return model


def attach_lora(model, cfg: dict, adapter: str | None = None):
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter, is_trainable=True)
        print(f"[model] resume adapter {adapter}", flush=True)
        model.print_trainable_parameters()
        return model
    from peft import LoraConfig, TaskType, get_peft_model

    lora = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=int(cfg.get("lora_r", 64)),
        lora_alpha=int(cfg.get("lora_alpha", 128)),
        lora_dropout=float(cfg.get("lora_dropout", 0.05)),
        target_modules=list(
            cfg.get("lora_targets")
            or ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        ),
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    return model


def enable_train_tricks(model, cfg: dict) -> None:
    if cfg.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    model.train()


def save_adapter(model, tokenizer, out_dir: Path, extra: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir.parent / (out_dir.name + ".tmp")
    import shutil

    if tmp.exists():
        shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    to_save = model.module if hasattr(model, "module") else model
    to_save.save_pretrained(tmp)
    tokenizer.save_pretrained(tmp)
    (tmp / "manifest.json").write_text(json.dumps(extra, ensure_ascii=False, indent=2), encoding="utf-8")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    tmp.rename(out_dir)


def latest_checkpoint(root: Path) -> Path | None:
    if not root.is_dir():
        return None
    cands = []
    for p in root.iterdir():
        if p.is_dir() and (p / "adapter_config.json").is_file():
            cands.append(p)
        if p.is_dir() and (p / "best" / "adapter_config.json").is_file():
            cands.append(p / "best")
        if p.is_dir() and (p / "last" / "adapter_config.json").is_file():
            cands.append(p / "last")
    if not cands:
        return None
    cands.sort(key=lambda x: x.stat().st_mtime, reverse=True)
    return cands[0]
