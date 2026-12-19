"""Self-contained PyTorch LoRA linear adapter and parameter summary utilities."""

from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """Low-Rank Adaptation wrapper around a frozen nn.Linear layer."""

    def __init__(
        self,
        base_linear: nn.Linear,
        rank: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if rank < 1:
            raise ValueError('LoRA rank must be >= 1')
        self.base_linear = base_linear
        for param in self.base_linear.parameters():
            param.requires_grad = False

        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.rank = rank
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(rank)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        device = base_linear.weight.device
        dtype = base_linear.weight.dtype
        # Keep LoRA weights in float32 if base is quantized/low-precision, or match floating dtype
        lora_dtype = torch.float32  # GradScaler requires trainable master weights in fp32.
        self.lora_A = nn.Parameter(torch.empty((rank, self.in_features), device=device, dtype=lora_dtype))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, rank), device=device, dtype=lora_dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_linear(x)
        dropped = self.dropout(x).to(self.lora_A.dtype)
        delta = F.linear(F.linear(dropped, self.lora_A), self.lora_B) * self.scaling
        return base_out + delta.to(base_out.dtype)


def _set_submodule(root: nn.Module, dotted_name: str, new_module: nn.Module) -> None:
    parts = dotted_name.split('.')
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_module)


def apply_lora(
    model: nn.Module,
    target_suffixes: tuple[str, ...] = ('q_proj', 'k_proj', 'v_proj', 'o_proj'),
    exclude_prefixes: tuple[str, ...] = ('visual', 'model.visual', 'dsva'),
    rank: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.05,
) -> list[str]:
    """Freeze model parameters and wrap matching Linear projections in LoRALinear."""
    replaced: list[str] = []
    candidates = list(model.named_modules())
    for name, module in candidates:
        if not name or any(name == p or name.startswith(p + '.') for p in exclude_prefixes):
            continue
        if isinstance(module, nn.Linear) and any(name == s or name.endswith('.' + s) for s in target_suffixes):
            _set_submodule(model, name, LoRALinear(module, rank=rank, alpha=alpha, dropout=dropout))
            replaced.append(name)
    return replaced


def extract_trainable_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Return CPU state dict containing only trainable parameters (DSVA + LoRA + attribution head)."""
    trainable_names = {name for name, param in model.named_parameters() if param.requires_grad}
    return {
        name: tensor.detach().cpu()
        for name, tensor in model.state_dict().items()
        if name in trainable_names
    }


def trainable_parameter_summary(model: nn.Module) -> dict:
    """Count frozen and trainable parameters grouped by architectural component."""
    total = 0
    trainable = 0
    groups = {
        'dsva': 0,
        'temporal_selector': 0,
        'lora': 0,
        'attrib_head': 0,
        'visual_evidence_head': 0,
        'embeddings': 0,
        'other_trainable': 0,
    }
    for name, param in model.named_parameters():
        count = param.numel()
        total += count
        if param.requires_grad:
            trainable += count
            if 'dsva' in name:
                groups['dsva'] += count
            elif 'temporal_selector' in name:
                groups['temporal_selector'] += count
            elif 'lora_' in name:
                groups['lora'] += count
            elif 'attrib_head' in name:
                groups['attrib_head'] += count
            elif 'visual_evidence_head' in name:
                groups['visual_evidence_head'] += count
            elif 'embed' in name or 'special_token' in name:
                groups['embeddings'] += count
            else:
                groups['other_trainable'] += count
    return {
        'total_params': total,
        'trainable_params': trainable,
        'frozen_params': total - trainable,
        'trainable_ratio': round(trainable / total, 6) if total else 0.0,
        'trainable_by_group': groups,
    }
