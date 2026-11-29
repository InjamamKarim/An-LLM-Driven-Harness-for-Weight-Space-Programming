"""L3 XAI: Counterfactual necessity ablation for top-k edited parameters."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import torch

from harness.edit_schema import WeightDiff
from harness.model_handle import ModelHandle


@dataclass
class CounterfactualResult:
    parameter_necessity: dict[str, float] = field(default_factory=dict)
    top_10pct_gain_fraction: float = 0.0
    total_observed_gain: float = 0.0


def compute_counterfactual_necessity(
    before_handle: ModelHandle,
    after_handle: ModelHandle,
    diff: WeightDiff,
    eval_fn: Callable[[ModelHandle], float],
    top_k: int = 5,
) -> CounterfactualResult:
    """
    Revert each of the top-k edited parameters (by |delta|) individually and
    measure the drop in target metric. Drop = causal necessity score.
    """
    base_score = eval_fn(before_handle)
    after_score = eval_fn(after_handle)
    total_gain = after_score - base_score

    # Gather all changed scalar parameters across layers
    candidates: list[tuple[str, int, float]] = []
    for full_name, ld in diff.layer_diffs.items():
        for idx, delta_val in zip(ld.changed_indices, ld.delta_tensor_flat):
            candidates.append((full_name, idx, abs(delta_val)))

    candidates.sort(key=lambda t: t[2], reverse=True)
    selected = candidates[:top_k]

    necessity: dict[str, float] = {}
    before_params = dict(before_handle.model.named_parameters())

    for full_name, flat_idx, _ in selected:
        reverted = after_handle.clone()
        rev_params = dict(reverted.model.named_parameters())
        with torch.no_grad():
            orig_val = before_params[full_name].view(-1)[flat_idx].item()
            rev_params[full_name].view(-1)[flat_idx] = orig_val
        rev_score = eval_fn(reverted)
        drop = after_score - rev_score
        necessity[f"{full_name}[{flat_idx}]"] = float(drop)

    if total_gain > 1e-9 and necessity:
        n_top = max(1, math.ceil(0.10 * len(candidates)))
        sorted_drops = sorted(necessity.values(), reverse=True)[:n_top]
        top_frac = max(0.0, min(1.0, sum(max(0.0, d) for d in sorted_drops) / total_gain))
    else:
        top_frac = 0.0

    return CounterfactualResult(
        parameter_necessity=necessity,
        top_10pct_gain_fraction=top_frac,
        total_observed_gain=float(total_gain),
    )
