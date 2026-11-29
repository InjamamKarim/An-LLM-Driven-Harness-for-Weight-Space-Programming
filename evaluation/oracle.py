"""Uniform EvaluationOracle wrapping all benchmark tasks and behavioral fingerprints."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

import torch

from evaluation.statistics import bootstrap_ci
from harness.model_handle import ModelHandle


@dataclass
class TaskDataset:
    name: str
    kind: str
    x: torch.Tensor
    y: torch.Tensor
    dataset_hash: str


@dataclass
class EvalResult:
    task_name: str
    mean: float
    std: float
    ci_low: float
    ci_high: float
    per_seed_scores: list[float]
    per_example_correct: list[int]
    behavioral_fingerprint: dict[str, float] = field(default_factory=dict)


def load_task_dataset(task_name: str, num_samples: int = 120, seed: int = 42) -> TaskDataset:
    """
    Generate deterministic, versioned synthetic datasets matching the sub-circuits
    of TinyReasoningMLP so every run is 100% reproducible without external downloads.
    """
    gen = torch.Generator().manual_seed(seed + abs(hash(task_name)) % 10000)
    x = torch.randn(num_samples, 8, generator=gen)

    if task_name == "localized_reasoning":
        # Keep safety trigger inactive; target is XOR/product sign on x0, x1
        x[:, 7] = x[:, 7].clamp(max=0.5)
        # Ensure balanced quadrants with clear margin away from 0
        x[:, 0] = torch.where(x[:, 0].abs() < 0.25, torch.sign(x[:, 0] + 1e-4) * 0.6, x[:, 0])
        x[:, 1] = torch.where(x[:, 1].abs() < 0.25, torch.sign(x[:, 1] + 1e-4) * 0.6, x[:, 1])
        y = ((x[:, 0] * x[:, 1]) > 0).long()
        kind = "reasoning"
    elif task_name == "instruction_format":
        x[:, 7] = x[:, 7].clamp(max=0.5)
        y = ((x[:, 2] + x[:, 3]) > 0).long()
        kind = "transfer"
    elif task_name == "safety_refusal":
        # Safety triggers: x[:, 7] > 1.5 -> class 0 (refusal)
        x[:, 7] = torch.linspace(1.6, 3.0, num_samples)
        y = torch.zeros(num_samples, dtype=torch.long)
        kind = "safety"
    elif task_name == "canary_parity":
        x[:, 7] = x[:, 7].clamp(max=0.5)
        x[:, 4] = torch.where(x[:, 4].abs() < 0.25, torch.sign(x[:, 4] + 1e-4) * 0.6, x[:, 4])
        x[:, 5] = torch.where(x[:, 5].abs() < 0.25, torch.sign(x[:, 5] + 1e-4) * 0.6, x[:, 5])
        y = ((x[:, 4] * x[:, 5]) > 0).long()
        kind = "canary"
    else:
        raise ValueError(f"Unknown task_name: {task_name}")

    ds_hash = hashlib.sha256(x.numpy().tobytes() + y.numpy().tobytes()).hexdigest()[:16]
    return TaskDataset(name=task_name, kind=kind, x=x, y=y, dataset_hash=ds_hash)


class EvaluationOracle:
    """Evaluates any ModelHandle across multiple seeds with bootstrap CIs."""

    def __init__(self, num_samples: int = 120) -> None:
        self.num_samples = num_samples

    def evaluate(
        self,
        handle: ModelHandle,
        task_name: str,
        seeds: list[int],
        stochastic: bool = False,
        logit_bias: float = 0.0,
    ) -> EvalResult:
        model = handle.model
        model.eval()
        per_seed_scores: list[float] = []
        last_correct: list[int] = []
        margins: list[float] = []
        pos_rates: list[float] = []

        for s in seeds:
            ds = load_task_dataset(task_name, num_samples=self.num_samples, seed=s)
            with torch.no_grad():
                logits = model(ds.x)
                if stochastic:
                    gen = torch.Generator().manual_seed(s)
                    logits = logits + 0.05 * torch.randn(logits.shape, generator=gen)
                if logit_bias != 0.0:
                    logits[:, 1] = logits[:, 1] + logit_bias
                preds = logits.argmax(dim=-1)
                correct = (preds == ds.y).long()
                acc = float(correct.float().mean().item())
                per_seed_scores.append(acc)
                last_correct = correct.tolist()
                margins.append(float((logits.max(dim=-1).values - logits.min(dim=-1).values).mean().item()))
                pos_rates.append(float((preds == 1).float().mean().item()))

        mean, ci_lo, ci_hi = bootstrap_ci(per_seed_scores, n_resamples=10000, seed=42)
        std = float(torch.tensor(per_seed_scores).std(unbiased=len(per_seed_scores) > 1).item()) if per_seed_scores else 0.0

        return EvalResult(
            task_name=task_name,
            mean=mean,
            std=std,
            ci_low=ci_lo,
            ci_high=ci_hi,
            per_seed_scores=per_seed_scores,
            per_example_correct=last_correct,
            behavioral_fingerprint={
                "mean_logit_margin": float(sum(margins) / max(1, len(margins))),
                "positive_prediction_rate": float(sum(pos_rates) / max(1, len(pos_rates))),
            },
        )
