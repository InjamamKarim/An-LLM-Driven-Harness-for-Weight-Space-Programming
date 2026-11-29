"""L2 XAI: NeuronLens-inspired activation-range attribution."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from harness.model_handle import ModelHandle


@dataclass
class NeuronRangeAttribution:
    layer_name: str
    range_shifts: list[float]
    mean_abs_shifts: list[float]
    top_neurons: list[int]


def _collect_activations(model: nn.Module, x: torch.Tensor) -> dict[str, torch.Tensor]:
    activations: dict[str, torch.Tensor] = {}
    hooks = []

    def _make_hook(name: str):
        def _hook(_mod, _inp, out):
            activations[name] = out.detach().float()
        return _hook

    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            hooks.append(mod.register_forward_hook(_make_hook(name)))

    model.eval()
    with torch.no_grad():
        model(x)

    for h in hooks:
        h.remove()
    return activations


def compute_neuron_range_attribution(
    before_handle: ModelHandle,
    after_handle: ModelHandle,
    probe_inputs: torch.Tensor,
    top_k: int = 5,
) -> dict[str, NeuronRangeAttribution]:
    """
    Compare activation ranges (max - min) and mean absolute shifts per neuron
    between before and after checkpoints.
    """
    act_before = _collect_activations(before_handle.model, probe_inputs)
    act_after = _collect_activations(after_handle.model, probe_inputs)

    results: dict[str, NeuronRangeAttribution] = {}
    for layer_name, b_tensor in act_before.items():
        a_tensor = act_after[layer_name]
        b_range = b_tensor.max(dim=0).values - b_tensor.min(dim=0).values
        a_range = a_tensor.max(dim=0).values - a_tensor.min(dim=0).values
        range_shift = (a_range - b_range).abs()
        mean_abs_shift = (a_tensor - b_tensor).abs().mean(dim=0)

        combined = range_shift + mean_abs_shift
        k = min(top_k, combined.numel())
        top_idx = torch.topk(combined, k=k).indices.tolist()

        results[layer_name] = NeuronRangeAttribution(
            layer_name=layer_name,
            range_shifts=[float(v) for v in range_shift.tolist()],
            mean_abs_shifts=[float(v) for v in mean_abs_shift.tolist()],
            top_neurons=top_idx,
        )
    return results
