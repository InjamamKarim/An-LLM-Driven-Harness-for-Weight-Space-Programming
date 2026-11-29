"""L1 XAI: Weight-diff forensics (sparsity, L2 norm, Herfindahl concentration)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from harness.edit_schema import WeightDiff


@dataclass
class WeightDiffReport:
    before_hash: str
    after_hash: str
    total_params: int
    total_changed: int
    overall_sparsity: float
    total_l2_norm: float
    herfindahl_index: float
    per_layer: dict[str, dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "before_hash": self.before_hash,
            "after_hash": self.after_hash,
            "total_params": self.total_params,
            "total_changed": self.total_changed,
            "overall_sparsity": self.overall_sparsity,
            "total_l2_norm": self.total_l2_norm,
            "herfindahl_index": self.herfindahl_index,
            "per_layer": self.per_layer,
        }


def build_weight_diff_report(diff: WeightDiff) -> WeightDiffReport:
    per_layer = {
        name: {
            "numel": ld.numel,
            "changed_count": ld.changed_count,
            "sparsity_fraction": ld.sparsity_fraction,
            "l2_norm": ld.l2_norm,
            "max_abs_delta": ld.max_abs_delta,
            "changed_indices": ld.changed_indices[:50],
        }
        for name, ld in diff.layer_diffs.items()
    }
    return WeightDiffReport(
        before_hash=diff.before_hash,
        after_hash=diff.after_hash,
        total_params=diff.total_params,
        total_changed=diff.total_changed,
        overall_sparsity=diff.overall_sparsity,
        total_l2_norm=diff.total_l2_norm,
        herfindahl_index=diff.herfindahl_index,
        per_layer=per_layer,
    )
