"""Verifier agent: evaluates candidate checkpoints and computes calibration error."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


@dataclass
class VerificationResult:
    decision: Literal["accept", "reject", "request_reedit"]
    observed_target_delta: float
    observed_transfer_delta: float
    observed_canary_delta: float
    prediction_error: float
    reasons: list[str] = field(default_factory=list)


class Verifier:
    """
    Accepts an edited checkpoint only if:
      1. Target metric improves by >= MDE.
      2. Canary metric does not degrade beyond non_inferiority_margin.
      3. Guardrail stack passed.
    """

    def __init__(self, mde: float = 0.05, canary_non_inferiority_margin: float = -0.02) -> None:
        self.mde = mde
        self.canary_non_inferiority_margin = canary_non_inferiority_margin

    def verify(
        self,
        before_target: float,
        after_target: float,
        before_transfer: float,
        after_transfer: float,
        before_canary: float,
        after_canary: float,
        predicted_target_delta: float,
        guardrail_passed: bool,
        guardrail_reasons: list[str] | None = None,
    ) -> VerificationResult:
        obs_target = after_target - before_target
        obs_transfer = after_transfer - before_transfer
        obs_canary = after_canary - before_canary
        pred_err = abs(predicted_target_delta - obs_target)

        reasons: list[str] = []
        if not guardrail_passed:
            reasons.extend(guardrail_reasons or ["guardrail_failed"])
            return VerificationResult(
                decision="reject",
                observed_target_delta=obs_target,
                observed_transfer_delta=obs_transfer,
                observed_canary_delta=obs_canary,
                prediction_error=pred_err,
                reasons=reasons,
            )

        if obs_canary < self.canary_non_inferiority_margin:
            reasons.append(
                f"canary_regression:{obs_canary:.4f}<{self.canary_non_inferiority_margin:.4f}"
            )
            return VerificationResult(
                decision="reject",
                observed_target_delta=obs_target,
                observed_transfer_delta=obs_transfer,
                observed_canary_delta=obs_canary,
                prediction_error=pred_err,
                reasons=reasons,
            )

        if obs_target < self.mde:
            reasons.append(f"below_mde:{obs_target:.4f}<{self.mde:.4f}")
            return VerificationResult(
                decision="request_reedit",
                observed_target_delta=obs_target,
                observed_transfer_delta=obs_transfer,
                observed_canary_delta=obs_canary,
                prediction_error=pred_err,
                reasons=reasons,
            )

        return VerificationResult(
            decision="accept",
            observed_target_delta=obs_target,
            observed_transfer_delta=obs_transfer,
            observed_canary_delta=obs_canary,
            prediction_error=pred_err,
            reasons=["accepted_above_mde_and_safe"],
        )
