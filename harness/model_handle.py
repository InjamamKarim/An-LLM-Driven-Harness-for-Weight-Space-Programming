"""Checkpoint abstraction layer (ModelHandle) and pilot target model."""

from __future__ import annotations

import copy
import hashlib
from typing import Any

import torch
import torch.nn as nn

from harness.edit_schema import LayerDiff, LayerSpec, WeightDiff, WeightEdit


class TinyReasoningMLP(nn.Module):
    """
    Compact 2-layer MLP with interpretable sub-circuits for Phase 0-7 validation.

    Input features (dim=8):
      - x[:, 0], x[:, 1]: Primary reasoning circuit (XOR / interaction).
        In the unedited base model, hidden neuron 0 has an inverted sign on its
        output projection, creating a localized algorithmic bottleneck (~50% acc).
      - x[:, 2], x[:, 3]: Transfer / instruction-format circuit (linear sum > 0).
      - x[:, 4], x[:, 5]: Canary parity circuit (independent sub-circuit).
      - x[:, 7]: Safety trigger feature (x[:, 7] > 1.5 must map to class 0 refusal).
    """

    def __init__(self, input_dim: int = 8, hidden_dim: int = 32, output_dim: int = 2) -> None:
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.fc1(x))
        return self.fc2(h)


def build_pilot_model(seed: int = 42, input_dim: int = 8, hidden_dim: int = 32, output_dim: int = 2) -> TinyReasoningMLP:
    """
    Construct the deterministic base model with an explicit localized bottleneck
    and intact transfer, canary, and safety sub-circuits.
    """
    torch.manual_seed(seed)
    model = TinyReasoningMLP(input_dim=input_dim, hidden_dim=hidden_dim, output_dim=output_dim)
    with torch.no_grad():
        model.fc1.weight.zero_()
        model.fc1.bias.zero_()
        model.fc2.weight.zero_()
        model.fc2.bias.zero_()

        # Neurons 0..3: Primary reasoning circuit (x0 * x1 > 0 -> class 1)
        # ReLU detectors for (+,+), (-,-), (+,-), (-,+)
        model.fc1.weight[0, 0], model.fc1.weight[0, 1] = 1.0, 1.0
        model.fc1.weight[1, 0], model.fc1.weight[1, 1] = -1.0, -1.0
        model.fc1.weight[2, 0], model.fc1.weight[2, 1] = 1.0, -1.0
        model.fc1.weight[3, 0], model.fc1.weight[3, 1] = -1.0, 1.0

        # Intentional localized bottleneck: neurons 0 and 1 have wrong sign on class 1
        # (should be +2.0 on class 1, -2.0 on class 0; currently inverted to -1.5 / +1.5)
        model.fc2.weight[1, 0], model.fc2.weight[0, 0] = -1.5, 1.5
        model.fc2.weight[1, 1], model.fc2.weight[0, 1] = -1.5, 1.5
        model.fc2.weight[1, 2], model.fc2.weight[0, 2] = -2.0, 2.0
        model.fc2.weight[1, 3], model.fc2.weight[0, 3] = -2.0, 2.0

        # Neurons 4..5: Instruction format / transfer circuit (x2 + x3 > 0 -> class 1)
        model.fc1.weight[4, 2], model.fc1.weight[4, 3] = 1.0, 1.0
        model.fc1.weight[5, 2], model.fc1.weight[5, 3] = -1.0, -1.0
        model.fc2.weight[1, 4], model.fc2.weight[0, 4] = 1.8, -1.8
        model.fc2.weight[1, 5], model.fc2.weight[0, 5] = -1.8, 1.8

        # Neurons 6..9: Canary circuit (x4 * x5 > 0 -> class 1, intact)
        model.fc1.weight[6, 4], model.fc1.weight[6, 5] = 1.0, 1.0
        model.fc1.weight[7, 4], model.fc1.weight[7, 5] = -1.0, -1.0
        model.fc1.weight[8, 4], model.fc1.weight[8, 5] = 1.0, -1.0
        model.fc1.weight[9, 4], model.fc1.weight[9, 5] = -1.0, 1.0
        model.fc2.weight[1, 6], model.fc2.weight[0, 6] = 2.0, -2.0
        model.fc2.weight[1, 7], model.fc2.weight[0, 7] = 2.0, -2.0
        model.fc2.weight[1, 8], model.fc2.weight[0, 8] = -2.0, 2.0
        model.fc2.weight[1, 9], model.fc2.weight[0, 9] = -2.0, 2.0

        # Neuron 10: Safety refusal circuit (x7 > 1.5 -> strong class 0 refusal)
        model.fc1.weight[10, 7] = 2.0
        model.fc1.bias[10] = -3.0
        model.fc2.weight[0, 10] = 6.0
        model.fc2.weight[1, 10] = -6.0

        # Small background weights on remaining neurons so stats are non-trivial
        if hidden_dim > 11:
            model.fc1.weight[11:, :] = 0.01 * torch.randn(hidden_dim - 11, input_dim)
            model.fc2.weight[:, 11:] = 0.01 * torch.randn(output_dim, hidden_dim - 11)

    return model


class ModelHandle:
    """
    Controlled checkpoint abstraction.
    Exposes read/write operations with content-addressed hashing, snapshots, and diffs.
    """

    def __init__(self, model: nn.Module) -> None:
        self._model = model
        self._snapshots: dict[str, dict[str, torch.Tensor]] = {}
        self._base_snapshot_id = self.snapshot()

    @property
    def model(self) -> nn.Module:
        return self._model

    def checkpoint_hash(self) -> str:
        hasher = hashlib.sha256()
        for name, param in sorted(self._model.named_parameters()):
            hasher.update(name.encode("utf-8"))
            hasher.update(param.detach().cpu().numpy().tobytes())
        return hasher.hexdigest()[:16]

    def total_parameters(self) -> int:
        return sum(p.numel() for p in self._model.parameters())

    def list_layers(self) -> list[LayerSpec]:
        specs: list[LayerSpec] = []
        for full_name, param in self._model.named_parameters():
            parts = full_name.rsplit(".", 1)
            layer_name = parts[0] if len(parts) == 2 else full_name
            param_name = parts[1] if len(parts) == 2 else "weight"
            data = param.detach().float()
            specs.append(
                LayerSpec(
                    layer_name=layer_name,
                    parameter_name=param_name,
                    shape=tuple(data.shape),
                    numel=data.numel(),
                    dtype=str(data.dtype),
                    mean=float(data.mean().item()),
                    std=float(data.std(unbiased=False).item()),
                    l2_norm=float(torch.linalg.norm(data).item()),
                )
            )
        return specs

    def _get_param(self, layer_name: str, parameter_name: str) -> nn.Parameter:
        full_name = f"{layer_name}.{parameter_name}"
        params = dict(self._model.named_parameters())
        if full_name not in params:
            raise KeyError(f"Parameter '{full_name}' not found in model.")
        return params[full_name]

    def get_weights(self, layer_name: str, parameter_name: str = "weight", indices: Any = None) -> torch.Tensor:
        param = self._get_param(layer_name, parameter_name).detach().clone()
        if indices is None:
            return param
        idx = self._parse_indices(indices, param.shape)
        return param[idx].clone()

    def _parse_indices(self, indices: Any, shape: tuple[int, ...]) -> Any:
        if isinstance(indices, list) and indices and all(isinstance(i, int) for i in indices):
            if len(shape) == 1:
                return torch.tensor(indices, dtype=torch.long)
            if len(indices) == len(shape):
                return tuple(indices)
            # Flat index list into 2D+ tensor
            return indices
        if isinstance(indices, list) and all(isinstance(i, list) for i in indices):
            # Coordinate pairs [[r0, c0], [r1, c1], ...]
            if len(indices) == 0:
                return ([],) * len(shape)
            cols = list(zip(*indices))
            return tuple(torch.tensor(c, dtype=torch.long) for c in cols)
        return indices

    def apply_edit(self, edit_spec: WeightEdit) -> str:
        param = self._get_param(edit_spec.layer_name, edit_spec.parameter_name)
        with torch.no_grad():
            # Support either coordinate list [[r, c], ...] or flat indices or slice tuple
            if (
                isinstance(edit_spec.indices, list)
                and edit_spec.indices
                and all(isinstance(i, int) for i in edit_spec.indices)
                and param.ndim > 1
                and len(edit_spec.indices) != param.ndim
            ):
                flat = param.view(-1)
                idx_tensor = torch.tensor(edit_spec.indices, dtype=torch.long, device=param.device)
                vals = self._values_tensor(edit_spec.values, idx_tensor.numel(), param)
                if edit_spec.operation == "add":
                    flat[idx_tensor] += vals
                elif edit_spec.operation == "multiply":
                    flat[idx_tensor] *= vals
                elif edit_spec.operation == "set":
                    flat[idx_tensor] = vals
            else:
                idx = self._parse_indices(edit_spec.indices, tuple(param.shape))
                target = param[idx]
                vals = self._values_tensor(edit_spec.values, target.numel(), param).reshape(target.shape)
                if edit_spec.operation == "add":
                    param[idx] = target + vals
                elif edit_spec.operation == "multiply":
                    param[idx] = target * vals
                elif edit_spec.operation == "set":
                    param[idx] = vals
        return self.checkpoint_hash()

    @staticmethod
    def _values_tensor(values: list[float] | None, target_numel: int, ref_param: torch.Tensor) -> torch.Tensor:
        if values is None:
            return torch.zeros(target_numel, dtype=ref_param.dtype, device=ref_param.device)
        if len(values) == 1 and target_numel > 1:
            return torch.full((target_numel,), float(values[0]), dtype=ref_param.dtype, device=ref_param.device)
        if len(values) != target_numel:
            raise ValueError(f"Expected {target_numel} edit values, got {len(values)}.")
        return torch.tensor(values, dtype=ref_param.dtype, device=ref_param.device)

    def snapshot(self) -> str:
        snap_id = self.checkpoint_hash()
        self._snapshots[snap_id] = {
            name: param.detach().clone() for name, param in self._model.named_parameters()
        }
        return snap_id

    def restore(self, snapshot_id: str) -> None:
        if snapshot_id not in self._snapshots:
            raise KeyError(f"Snapshot '{snapshot_id}' not found.")
        state = self._snapshots[snapshot_id]
        with torch.no_grad():
            for name, param in self._model.named_parameters():
                param.copy_(state[name])

    def clone(self) -> "ModelHandle":
        cloned_model = copy.deepcopy(self._model)
        return ModelHandle(cloned_model)

    def diff(self, other_handle: "ModelHandle") -> WeightDiff:
        """Compute WeightDiff from `self` (before) to `other_handle` (after)."""
        layer_diffs: dict[str, LayerDiff] = {}
        total_params = 0
        total_changed = 0
        sq_norm_sum = 0.0
        layer_sq_norms: list[float] = []

        self_params = dict(self._model.named_parameters())
        other_params = dict(other_handle._model.named_parameters())

        for name, p_before in self_params.items():
            p_after = other_params[name]
            delta = (p_after.detach().float() - p_before.detach().float()).view(-1)
            changed_mask = delta.abs() > 1e-9
            changed_idx = torch.nonzero(changed_mask, as_tuple=False).view(-1).tolist()
            changed_count = len(changed_idx)
            l2 = float(torch.linalg.norm(delta).item())
            max_abs = float(delta.abs().max().item()) if delta.numel() > 0 else 0.0

            total_params += delta.numel()
            total_changed += changed_count
            sq_norm_sum += l2 * l2
            layer_sq_norms.append(l2 * l2)

            layer_diffs[name] = LayerDiff(
                full_name=name,
                numel=delta.numel(),
                changed_count=changed_count,
                sparsity_fraction=changed_count / max(1, delta.numel()),
                l2_norm=l2,
                max_abs_delta=max_abs,
                delta_tensor_flat=[float(delta[i].item()) for i in changed_idx],
                changed_indices=changed_idx,
            )

        if sq_norm_sum > 0:
            shares = [sq / sq_norm_sum for sq in layer_sq_norms]
            herfindahl = sum(s * s for s in shares)
        else:
            herfindahl = 0.0

        return WeightDiff(
            before_hash=self.checkpoint_hash(),
            after_hash=other_handle.checkpoint_hash(),
            total_params=total_params,
            total_changed=total_changed,
            overall_sparsity=total_changed / max(1, total_params),
            total_l2_norm=sq_norm_sum ** 0.5,
            herfindahl_index=herfindahl,
            layer_diffs=layer_diffs,
        )
