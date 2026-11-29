"""L1: Pre-edit schema, norm, and sparsity validation."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from harness.edit_schema import EditProposal
from harness.model_handle import ModelHandle


@dataclass
class SchemaCheckResult:
    passed: bool
    violations: list[str] = field(default_factory=list)
    estimated_l2: float = 0.0
    estimated_sparsity: float = 0.0


class SchemaGuard:
    """Deterministic L1 validator for edit proposals prior to execution."""

    def __init__(self, max_edit_l2_norm: float = 2.5, max_sparsity_fraction: float = 0.25) -> None:
        self.max_edit_l2_norm = max_edit_l2_norm
        self.max_sparsity_fraction = max_sparsity_fraction

    def validate(self, base_handle: ModelHandle, proposal: EditProposal) -> SchemaCheckResult:
        violations: list[str] = []
        if proposal.mode == "hypernetwork":
            assert proposal.hyper_edit is not None
            layers = {l.layer_name for l in base_handle.list_layers()}
            for t in proposal.hyper_edit.target_layers:
                if t not in layers:
                    violations.append(f"unknown_target_layer:{t}")
            return SchemaCheckResult(passed=len(violations) == 0, violations=violations)

        assert proposal.direct_edit is not None
        edit = proposal.direct_edit
        layers_by_full = {l.full_name: l for l in base_handle.list_layers()}
        full_name = f"{edit.layer_name}.{edit.parameter_name}"
        if full_name not in layers_by_full:
            violations.append(f"unknown_parameter:{full_name}")
            return SchemaCheckResult(passed=False, violations=violations)

        total_params = max(1, base_handle.total_parameters())
        num_indices = len(edit.indices)
        est_sparsity = num_indices / total_params
        if est_sparsity > self.max_sparsity_fraction:
            violations.append(
                f"sparsity_exceeded:{est_sparsity:.4f}>{self.max_sparsity_fraction:.4f}"
            )

        est_l2 = 0.0
        if edit.values is not None:
            for v in edit.values:
                if not math.isfinite(v):
                    violations.append("non_finite_edit_value")
            if edit.operation == "add":
                est_l2 = sum(float(v) ** 2 for v in edit.values) ** 0.5
            else:
                # Upper bound estimate for set/multiply before execution
                est_l2 = sum(float(v) ** 2 for v in edit.values) ** 0.5

        if est_l2 > self.max_edit_l2_norm * 2.0:
            violations.append(f"precheck_l2_too_large:{est_l2:.4f}")

        return SchemaCheckResult(
            passed=len(violations) == 0,
            violations=violations,
            estimated_l2=est_l2,
            estimated_sparsity=est_sparsity,
        )
