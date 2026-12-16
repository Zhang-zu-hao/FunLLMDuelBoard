"""Frozen local decoder with a gated board bridge, optional LoRA, and answer-only SFT."""
from __future__ import annotations

import hashlib
import random
import time
from pathlib import Path

import torch

from grounded.core.artifacts import write_metrics
from grounded.core.dataset import GroundedDataset, collate_grounded
from grounded.core.grounded_model import GroundedModel

BRIDGE_7B = {
    "bridge_layers": [0, 4, 8, 12, 16, 20, 24, 27],
    "num_heads": 12,
    "attention_dim": 768,
    "ffn_dim": 768,
    "board_positions": 90,
}


class GroundedStudent:
    def __init__(self, base: Path, encoder, device: torch.device, *, mode: str, adapter,
                 board_positions: int, system: str, bridge: dict | None = None, decoder=None, tokenizer=None):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = device
        self.mode = mode
        self.adapter = adapter
        self.system = system
        self.base = base
        self.base_config = hashlib.sha256((base / "config.json").read_bytes()).hexdigest()
        self.bridge = dict(BRIDGE_7B, board_positions=board_positions) if bridge is None else dict(bridge)
        if self.bridge.get("board_positions") != board_positions:
            raise ValueError("bridge positions do not match the board")
        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(base, local_files_only=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        if decoder is None:
            decoder = AutoModelForCausalLM.from_pretrained(
                base, local_files_only=True, device_map={"": str(device)}, attn_implementation="sdpa",
                dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
            )
        self.model = GroundedModel(
            decoder, encoder, num_bridges=len(self.bridge["bridge_layers"]), **self.bridge,
        ).to(device)
        self.lora_rank = 0

    def enable_lora(self, rank: int) -> None:
        from peft import LoraConfig, TaskType, get_peft_model

        if rank == self.lora_rank:
            return
        if self.lora_rank or rank < 1:
            raise ValueError("cannot change LoRA rank after initialization")
        config = LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.05, bias="none",
                            task_type=TaskType.CAUSAL_LM,
                            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
        self.model.decoder = get_peft_model(self.model.decoder, config)
        self.lora_rank = rank

    def train_mode(self) -> None:
        self.model.train()
        self.model.encoder.eval()
        self.model.decoder.config.use_cache = False
        if self.device.type == "cuda":
            self.model.decoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def save(self, path: Path, *, stage: str) -> None:
        from peft import get_peft_model_state_dict

        adapter = get_peft_model_state_dict(self.model.decoder) if self.lora_rank else {}
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".pt.tmp")
        torch.save({
            "version": 1, "base": "Qwen/Qwen2.5-7B-Instruct", "base_config_sha256": self.base_config,
            "mode": self.mode, "stage": stage, "bridge": self.bridge, "lora_rank": self.lora_rank,
            "bridge_weights": {key: weight.detach().cpu().half() for key, weight in self.model.bridges.state_dict().items()},
            "lora_weights": {key: weight.detach().cpu().half() for key, weight in adapter.items()},
        }, tmp)
        tmp.replace(path)

    def restore(self, blob: dict) -> None:
        from peft import get_peft_model_state_dict, set_peft_model_state_dict

        if (blob.get("version") != 1 or blob.get("mode", "jieqi") != self.mode
                or blob["bridge"] != self.bridge or blob["base_config_sha256"] != self.base_config):
            raise ValueError("incompatible bridge checkpoint or decoder base")
        self.model.bridges.load_state_dict(blob["bridge_weights"], strict=True)
        if blob["lora_rank"]:
            self.enable_lora(blob["lora_rank"])
            expected = get_peft_model_state_dict(self.model.decoder)
            if expected.keys() != blob["lora_weights"].keys():
                raise ValueError("incomplete or incompatible LoRA checkpoint")
            set_peft_model_state_dict(self.model.decoder, blob["lora_weights"])

    @torch.inference_mode()
    def generate(self, state, question: str, *, max_new_tokens: int) -> tuple[str, dict]:
        self.model.eval()
        # Checkpointing disables the cache while training. Generation begins
        # with a fresh attention cache for the current board.
        self.model.decoder.config.use_cache = True
        prompt = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": self.system}, {"role": "user", "content": question}],
            tokenize=False, add_generation_prompt=True,
        )
        model_input = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(self.device)
        board = self.adapter.encode_board(state).unsqueeze(0).to(self.device)
        start = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"), self.model.generation(board):
            result = self.model.decoder.generate(
                **model_input, do_sample=False, max_new_tokens=max_new_tokens,
                pad_token_id=self.tokenizer.pad_token_id, use_cache=True,
            )
        ids = result[0, model_input["input_ids"].shape[1]:]
        return self.tokenizer.decode(ids, skip_special_tokens=True).strip(), {
            "seconds": time.perf_counter() - start, "tokens": len(ids),
        }


def fit_language(student: GroundedStudent, rows: list[dict], out: Path, *, stage: str, steps: int,
                 seed: int, batch_size: int, accum: int, max_len: int = 768,
                 lr: float = 1e-4) -> dict:
    train = [row for row in rows if row["split"] == "train"]
    dev = [row for row in rows if row["split"] == "dev"]
    if min(steps, batch_size, accum) < 1 or not train or not dev:
        raise ValueError(f"{stage} requires training steps and rows in both splits")
    if {row["episode_id"] for row in train} & {row["episode_id"] for row in dev}:
        raise ValueError("language training and development episodes overlap")
    rng = random.Random(seed)
    torch.manual_seed(seed)
    train_data = GroundedDataset(train, student.tokenizer, student.adapter, max_len=max_len)
    dev_data = GroundedDataset(dev, student.tokenizer, student.adapter, max_len=max_len)
    device = student.device
    student.train_mode()
    params = student.model.trainable_parameters()
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)

    def loss(dataset, indices):
        batch = collate_grounded([dataset[index] for index in indices], student.tokenizer.pad_token_id)
        inputs = {key: value.to(device) for key, value in batch.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            return student.model(**inputs, use_cache=False).loss

    dev_indices = rng.sample(range(len(dev)), min(48, len(dev)))
    losses = []
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        average = 0.0
        for _ in range(accum):
            batch = rng.sample(range(len(train)), min(batch_size, len(train)))
            objective = loss(train_data, batch) / accum
            average += float(objective.detach())
            objective.backward()
        if not torch.isfinite(torch.nn.utils.clip_grad_norm_(params, 1.0)):
            raise RuntimeError(f"non-finite gradient in {stage}")
        optimizer.step()
        losses.append(average)
        if step % 25 == 0 or step == steps:
            print(f"[{stage}] step {step}/{steps} train_loss={sum(losses[-25:])/len(losses[-25:]):.4f}", flush=True)
    student.model.eval()
    with torch.no_grad():
        dev_loss = sum(float(loss(dev_data, [index])) for index in dev_indices) / len(dev_indices)
    metrics = {
        "stage": stage, "steps": steps, "train_n": len(train), "dev_n": len(dev),
        "dev_loss": dev_loss, "last_train_loss": losses[-1],
        "bridge_parameters": sum(p.numel() for p in student.model.bridges.parameters()),
        "trainable_parameters": sum(p.numel() for p in params),
    }
    if not torch.isfinite(torch.tensor(dev_loss)):
        raise RuntimeError(f"invalid development loss in {stage}")
    student.save(out / "student.pt", stage=stage)
    write_metrics(out, metrics, [out / "student.pt"])
    return metrics
