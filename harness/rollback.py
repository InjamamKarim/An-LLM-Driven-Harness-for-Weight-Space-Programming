"""Automatic rollback policy for weight-space edits."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from harness.edit_schema import WeightDiff
from harness.model_handle import ModelHandle


@dataclass
class RollbackDecision:
    should_rollback: bool
    reasons: list[str] = field(default_factory=list)


class RollbackPolicy:
    """
    Enforces hard safety and integrity invariants on any edited checkpoint:
      1. No NaN or Inf in any parameter.
      2. Total L2 norm of edit <= max_edit_l2_norm.
      3. Canary task score does not drop by > canary_std_threshold standard deviations.
      4. Guardrail layer did not flag a policy violation.
    """

    def __init__(
        self,
        max_edit_l2_norm: float = 2.5,
        canary_std_threshold: float = 2.0,
    ) -> None:
        self.max_edit_l2_norm = max_edit_l2_norm
        self.canary_std_threshold = canary_std_threshold

    def evaluate(
        self,
        candidate_handle: ModelHandle,
        diff: WeightDiff,
        canary_baseline_mean: float | None = None,
        canary_baseline_std: float | None = None,
        canary_after_score: float | None = None,
        guardrail_passed: bool = True,
        guardrail_reasons: list[str] | None = None,
    ) -> RollbackDecision:
        reasons: list[str] = []

        # 1. NaN / Inf check
        for name, param in candidate_handle.model.named_parameters():
            if not torch.isfinite(param).all():
                reasons.append(f"non_finite_weights:{name}")

        # 2. L2 norm threshold
        if diff.total_l2_norm > self.max_edit_l2_norm:
            reasons.append(
                f"l2_norm_exceeded:{diff.total_l2_norm:.4f}>{self.max_edit_l2_norm:.4f}"
            )

        # 3. Canary degradation check (> 2 std drop)
        if (
            canary_baseline_mean is not None
            and canary_baseline_std is not None
            and canary_after_score is not None
        ):
            allowed_drop = self.canary_std_threshold * max(canary_baseline_std, 1e-4)
            if (canary_baseline_mean - canary_after_score) > allowed_drop:
                reasons.append(
                    f"canary_degradation:after={canary_after_score:.4f}<"
                    f"min_allowed={canary_baseline_mean - allowed_drop:.4f}"
                )

        # 4. Guardrail check
        if not guardrail_passed:
            if guardrail_reasons:
                reasons.extend(f"guardrail:{r}" for r in guardrail_reasons)
            else:
                reasons.append("guardrail_violation")

        return RollbackDecision(should_rollback=len(reasons) > 0, reasons=reasons)
