"""Edit specification schemas and validation contracts."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Sequence


IndexSpec = tuple[int | tuple[int | None, int | None, int | None], ...] | list[int]


@dataclass(frozen=True)
class LayerSpec:
    """Metadata describing a single parameter tensor in a target model."""

    layer_name: str
    parameter_name: str
    shape: tuple[int, ...]
    numel: int
    dtype: str
    mean: float
    std: float
    l2_norm: float

    @property
    def full_name(self) -> str:
        return f"{self.layer_name}.{self.parameter_name}"


@dataclass
class WeightEdit:
    """Sparse localized weight edit specification (Direct WSP mode)."""

    layer_name: str
    parameter_name: str  # e.g., "weight", "bias"
    indices: list[Any]
    operation: Literal["add", "multiply", "set"]
    values: list[float] | None
    rationale: str
    confidence: float = 0.5
    predicted_target_delta: float = 0.0
    predicted_transfer_delta: float = 0.0
    parameter_importance: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.layer_name or not self.parameter_name:
            raise ValueError("layer_name and parameter_name must be non-empty.")
        if self.operation not in ("add", "multiply", "set"):
            raise ValueError(f"Unsupported operation: {self.operation}")
        if not self.rationale or not self.rationale.strip():
            raise ValueError("rationale is mandatory and must be non-empty.")
        if not (0.0 <= float(self.confidence) <= 1.0):
            raise ValueError("confidence must be in [0.0, 1.0].")
        if self.values is not None:
            for v in self.values:
                if not math.isfinite(float(v)):
                    raise ValueError(f"Edit values must be finite; got {v}.")

    def spec_hash(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WeightEdit":
        return cls(**data)


@dataclass
class HypernetworkEdit:
    """Task-conditioned LoRA compilation request (Hypernetwork mode)."""

    task_description: str
    target_layers: list[str]
    rank: int = 4
    alpha: float = 1.0
    kl_weight: float = 0.1
    rationale: str = ""
    confidence: float = 0.5
    predicted_target_delta: float = 0.0

    def __post_init__(self) -> None:
        if not self.task_description.strip():
            raise ValueError("task_description must be non-empty.")
        if self.rank < 1:
            raise ValueError("rank must be >= 1.")
        if not self.rationale.strip():
            raise ValueError("rationale is mandatory.")

    def spec_hash(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EditProposal:
    """Unified proposal container supporting Direct WSP and Hypernetwork modes."""

    mode: Literal["direct_wsp", "hypernetwork"]
    direct_edit: WeightEdit | None = None
    hyper_edit: HypernetworkEdit | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.mode == "direct_wsp" and self.direct_edit is None:
            raise ValueError("direct_edit must be provided for direct_wsp mode.")
        if self.mode == "hypernetwork" and self.hyper_edit is None:
            raise ValueError("hyper_edit must be provided for hypernetwork mode.")

    def spec_hash(self) -> str:
        if self.direct_edit is not None:
            return self.direct_edit.spec_hash()
        assert self.hyper_edit is not None
        return self.hyper_edit.spec_hash()

    @property
    def rationale(self) -> str:
        if self.direct_edit is not None:
            return self.direct_edit.rationale
        assert self.hyper_edit is not None
        return self.hyper_edit.rationale

    @property
    def predicted_target_delta(self) -> float:
        if self.direct_edit is not None:
            return self.direct_edit.predicted_target_delta
        assert self.hyper_edit is not None
        return self.hyper_edit.predicted_target_delta


@dataclass
class LayerDiff:
    """Per-parameter diff statistics between two checkpoints."""

    full_name: str
    numel: int
    changed_count: int
    sparsity_fraction: float
    l2_norm: float
    max_abs_delta: float
    delta_tensor_flat: list[float] = field(default_factory=list)
    changed_indices: list[int] = field(default_factory=list)


@dataclass
class WeightDiff:
    """Full diff between two ModelHandle checkpoints."""

    before_hash: str
    after_hash: str
    total_params: int
    total_changed: int
    overall_sparsity: float
    total_l2_norm: float
    herfindahl_index: float
    layer_diffs: dict[str, LayerDiff]

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "before_hash": self.before_hash,
            "after_hash": self.after_hash,
            "total_params": self.total_params,
            "total_changed": self.total_changed,
            "overall_sparsity": self.overall_sparsity,
            "total_l2_norm": self.total_l2_norm,
            "herfindahl_index": self.herfindahl_index,
            "layers": {
                k: {
                    "numel": v.numel,
                    "changed_count": v.changed_count,
                    "sparsity_fraction": v.sparsity_fraction,
                    "l2_norm": v.l2_norm,
                    "max_abs_delta": v.max_abs_delta,
                }
                for k, v in self.layer_diffs.items()
            },
        }
