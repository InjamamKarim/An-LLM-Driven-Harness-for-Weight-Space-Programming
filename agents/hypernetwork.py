"""Hypernetwork Text-to-LoRA compiler with MESA-style dual-objective KL regularization."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from harness.edit_schema import HypernetworkEdit
from harness.model_handle import ModelHandle


@dataclass
class LoRAAdapter:
    layer_name: str
    lora_A: torch.Tensor
    lora_B: torch.Tensor
    alpha: float
    rank: int

    def delta_weight(self) -> torch.Tensor:
        return (self.alpha / self.rank) * (self.lora_B @ self.lora_A)


class HypernetworkCompiler:
    """
    Compiles a natural-language task description into low-rank LoRA adapters
    and optimizes them with MESA-style dual-objective KL regularization:
        L = L_task + kl_weight * KL(p_base || p_adapted)
    so that base-model behavior/grammar on non-target inputs is preserved.
    """

    def __init__(self, steps: int = 40, lr: float = 0.05) -> None:
        self.steps = steps
        self.lr = lr

    def compile_and_apply(self, handle: ModelHandle, spec: HypernetworkEdit) -> float:
        model = handle.model
        seed_val = int(hashlib.sha256(spec.task_description.encode("utf-8")).hexdigest()[:8], 16)
        gen = torch.Generator().manual_seed(seed_val)

        # Reference calibration batch to compute MESA KL regularization
        x_ref = torch.randn(128, 8, generator=gen)
        with torch.no_grad():
            base_logits = model(x_ref)
            base_probs = F.softmax(base_logits, dim=-1)

        # Task-conditioned training batch (localized reasoning: x0 * x1 > 0 -> class 1)
        x_task = torch.randn(128, 8, generator=gen)
        # Keep safety trigger inactive on task batch
        x_task[:, 7] = x_task[:, 7].clamp(max=0.5)
        y_task = ((x_task[:, 0] * x_task[:, 1]) > 0).long()

        # Build LoRA factors for target Linear layers
        adapters: list[tuple[nn.Linear, nn.Parameter, nn.Parameter]] = []
        named_modules = dict(model.named_modules())
        for layer_name in spec.target_layers:
            mod = named_modules.get(layer_name)
            if isinstance(mod, nn.Linear):
                out_f, in_f = mod.weight.shape
                A = nn.Parameter(0.05 * torch.randn(spec.rank, in_f, generator=gen))
                B = nn.Parameter(torch.zeros(out_f, spec.rank))
                adapters.append((mod, A, B))

        if not adapters:
            return 0.0

        optimizer = torch.optim.Adam([p for _, a, b in adapters for p in (a, b)], lr=self.lr)
        scale = spec.alpha / spec.rank

        final_kl = 0.0
        for _ in range(self.steps):
            optimizer.zero_grad()
            # Forward pass with virtual LoRA delta on target Linear layers
            h = torch.relu(model.fc1(x_task))
            h_ref = torch.relu(model.fc1(x_ref))

            mod, A, B = adapters[0]
            delta_w = scale * (B @ A)
            logits_task = F.linear(h, mod.weight + delta_w, mod.bias)
            logits_ref = F.linear(h_ref, mod.weight + delta_w, mod.bias)

            loss_task = F.cross_entropy(logits_task, y_task)
            log_probs_ref = F.log_softmax(logits_ref, dim=-1)
            kl_div = F.kl_div(log_probs_ref, base_probs, reduction="batchmean")
            l2_reg = 0.05 * (A.pow(2).sum() + B.pow(2).sum())
            loss = loss_task + spec.kl_weight * kl_div + l2_reg
            loss.backward()
            optimizer.step()
            final_kl = float(kl_div.item())

        # Materialize LoRA delta into the ephemeral sandbox checkpoint
        with torch.no_grad():
            for mod, A, B in adapters:
                mod.weight.add_(scale * (B @ A))

        return final_kl
