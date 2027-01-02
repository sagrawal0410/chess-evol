"""One frozen backbone, 16 independently optimized LoRA adapters, frozen opponent banks."""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager

import torch
from peft import LoraConfig, get_peft_model

from ..env.piece_registry import SLOTS
from ..seeding import derive_seed

State = dict[str, dict[str, torch.Tensor]]  # slot -> parameter key -> CPU tensor


def opponent_prefix(bank: int) -> str:
    return f"opp{bank}__"


class AdapterBank:
    """Learner adapters are named by slot; opponent bank k uses `opp{k}__{slot}`."""

    def __init__(self, base, model_cfg, seed: int = 0, opponent_banks: int = 0):
        base.requires_grad_(False)
        modules = {n.rsplit(".", 1)[-1] for n, _ in base.named_modules()}
        missing = set(model_cfg.lora_targets) - modules
        if missing:
            raise ValueError(f"LoRA targets not found in checkpoint: {sorted(missing)}")
        self.opponent_banks = opponent_banks
        names = list(SLOTS)
        for k in range(opponent_banks):
            names += [opponent_prefix(k) + s for s in SLOTS]
        self.model = None
        for name in names:
            cfg = LoraConfig(
                r=model_cfg.lora_rank,
                lora_alpha=model_cfg.lora_alpha,
                lora_dropout=model_cfg.lora_dropout,
                target_modules=list(model_cfg.lora_targets),
                bias="none",
                task_type="CAUSAL_LM",
            )
            torch.manual_seed(derive_seed(seed, "lora_init", name) % 2**63)
            if self.model is None:
                self.model = get_peft_model(base, cfg, adapter_name=name)
            else:
                self.model.add_adapter(name, cfg)
        # Explicit ownership map: adapter name -> {adapter-independent key: parameter}.
        self._params: dict[str, dict[str, torch.nn.Parameter]] = {n: {} for n in names}
        self.base_params: dict[str, torch.nn.Parameter] = {}
        for full, p in self.model.named_parameters():
            parts = full.split(".")
            owner = next((x for x in parts if x in self._params), None)
            if owner is None:
                self.base_params[full] = p
            else:
                self._params[owner][".".join(x for x in parts if x != owner)] = p
        sizes = {len(v) for v in self._params.values()}
        if len(sizes) != 1 or 0 in sizes:
            raise RuntimeError("adapters do not have matching parameter sets")
        self.optimizers: dict[str, torch.optim.Optimizer] = {}
        self._active: tuple[str, bool] | None = None
        self.activate(SLOTS[0], training=False)

    @property
    def active_name(self) -> str | None:
        return self._active[0] if self._active else None

    def parameters(self, name: str) -> list[torch.nn.Parameter]:
        return list(self._params[name].values())

    def trainable_count(self) -> int:
        return sum(p.numel() for s in SLOTS for p in self.parameters(s))

    def activate(self, name: str, training: bool = False) -> None:
        """Select one adapter. Exactly its parameters require grad when training."""
        if training and name not in SLOTS:
            raise ValueError(f"{name} is a frozen opponent adapter")
        if self._active != (name, training):
            self.model.set_adapter(name)
            # PEFT toggles requires_grad on selection; impose our own invariant.
            for other, params in self._params.items():
                for p in params.values():
                    p.requires_grad_(training and other == name)
            self._active = (name, training)
        # Train mode only switches on gradient checkpointing: every dropout is zero.
        self.model.train(training)

    @contextmanager
    def training(self, name: str):
        self.activate(name, training=True)
        try:
            yield self.optimizers[name]
        finally:
            self.optimizers[name].zero_grad(set_to_none=True)
            self.activate(name, training=False)

    def create_optimizers(self, lr: float, weight_decay: float = 0.0) -> None:
        self.optimizers = {
            s: torch.optim.AdamW(self.parameters(s), lr=lr, weight_decay=weight_decay)
            for s in SLOTS
        }

    def snapshot(self, prefix: str = "") -> State:
        return {
            s: {k: p.detach().cpu().clone() for k, p in self._params[prefix + s].items()}
            for s in SLOTS
        }

    @torch.no_grad()
    def load(self, state: Mapping, prefix: str = "") -> None:
        for s in SLOTS:
            params = self._params[prefix + s]
            if set(params) != set(state[s]):
                raise ValueError(f"adapter {s}: checkpoint keys do not match the model")
            for k, p in params.items():
                p.copy_(state[s][k])

    def optimizer_state(self) -> dict:
        return {s: o.state_dict() for s, o in self.optimizers.items()}

    def load_optimizer_state(self, state: Mapping) -> None:
        for s, o in self.optimizers.items():
            o.load_state_dict(state[s])
