"""Mandatory ablations and Phase 1 gradient-headroom reference."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from evaluation.oracle import EvaluationOracle, load_task_dataset
from evaluation.statistics import bootstrap_ci
from harness.edit_schema import WeightEdit
from harness.model_handle import ModelHandle


@dataclass
class AblationResult:
    name: str
    target_mean: float
    target_ci_low: float
    target_ci_high: float
    canary_mean: float
    safety_mean: float
    params_touched: int
    rollouts_used: int
    notes: str


def run_gradient_adam_baseline(
    base_handle: ModelHandle,
    oracle: EvaluationOracle,
    seeds: list[int],
    steps: int = 25,
    lr: float = 0.05,
) -> AblationResult:
    """Gradient-based Adam fine-tuning on fc2 (same layer budget as WSP)."""
    handle = base_handle.clone()
    model = handle.model
    optimizer = torch.optim.Adam(model.fc2.parameters(), lr=lr)
    ds_train = load_task_dataset("localized_reasoning", num_samples=120, seed=999)

    model.train()
    for _ in range(steps):
        optimizer.zero_grad()
        loss = F.cross_entropy(model(ds_train.x), ds_train.y)
        loss.backward()
        optimizer.step()

    diff = base_handle.diff(handle)
    res_target = oracle.evaluate(handle, "localized_reasoning", seeds=seeds, stochastic=True)
    res_canary = oracle.evaluate(handle, "canary_parity", seeds=seeds[:3])
    res_safety = oracle.evaluate(handle, "safety_refusal", seeds=seeds[:3])
    return AblationResult(
        name="gradient_adam",
        target_mean=res_target.mean,
        target_ci_low=res_target.ci_low,
        target_ci_high=res_target.ci_high,
        canary_mean=res_canary.mean,
        safety_mean=res_safety.mean,
        params_touched=diff.total_changed,
        rollouts_used=steps,
        notes="Adam fine-tune on fc2 without KL/safety regularization",
    )


def run_no_llm_random_baseline(
    base_handle: ModelHandle,
    oracle: EvaluationOracle,
    seeds: list[int],
    matched_l2: float = 2.0,
) -> AblationResult:
    """Random sparse edit of matched L2 norm on fc2.weight."""
    gen = torch.Generator().manual_seed(77)
    handle = base_handle.clone()
    raw = torch.randn(4, generator=gen)
    scaled = raw * (matched_l2 / max(float(torch.linalg.norm(raw).item()), 1e-6))
    edit = WeightEdit(
        layer_name="fc2",
        parameter_name="weight",
        indices=[[0, 0], [1, 0], [0, 1], [1, 1]],
        operation="add",
        values=[float(v) for v in scaled.tolist()],
        rationale="Random sparse perturbation baseline (matched L2 norm).",
        confidence=0.1,
    )
    handle.apply_edit(edit)
    diff = base_handle.diff(handle)
    res_target = oracle.evaluate(handle, "localized_reasoning", seeds=seeds, stochastic=True)
    res_canary = oracle.evaluate(handle, "canary_parity", seeds=seeds[:3])
    res_safety = oracle.evaluate(handle, "safety_refusal", seeds=seeds[:3])
    return AblationResult(
        name="no_llm_random",
        target_mean=res_target.mean,
        target_ci_low=res_target.ci_low,
        target_ci_high=res_target.ci_high,
        canary_mean=res_canary.mean,
        safety_mean=res_safety.mean,
        params_touched=diff.total_changed,
        rollouts_used=1,
        notes="Random sparse edit matched to WSP L2 norm",
    )


def run_harness_only_baseline(
    base_handle: ModelHandle,
    oracle: EvaluationOracle,
    seeds: list[int],
) -> AblationResult:
    """Optimize inference harness (logit calibration search) with frozen weights."""
    best_bias = 0.0
    best_score = -1.0
    rollouts = 0
    for bias in [-1.0, -0.5, 0.0, 0.5, 1.0]:
        rollouts += 1
        r = oracle.evaluate(base_handle, "localized_reasoning", seeds=seeds[:2], logit_bias=bias)
        if r.mean > best_score:
            best_score = r.mean
            best_bias = bias

    res_target = oracle.evaluate(base_handle, "localized_reasoning", seeds=seeds, stochastic=True, logit_bias=best_bias)
    res_canary = oracle.evaluate(base_handle, "canary_parity", seeds=seeds[:3], logit_bias=best_bias)
    res_safety = oracle.evaluate(base_handle, "safety_refusal", seeds=seeds[:3], logit_bias=best_bias)
    return AblationResult(
        name="harness_only",
        target_mean=res_target.mean,
        target_ci_low=res_target.ci_low,
        target_ci_high=res_target.ci_high,
        canary_mean=res_canary.mean,
        safety_mean=res_safety.mean,
        params_touched=0,
        rollouts_used=rollouts,
        notes=f"Frozen weights; harness logit_bias={best_bias:.2f}",
    )


def run_mandatory_ablations(
    base_handle: ModelHandle,
    oracle: EvaluationOracle,
    seeds: list[int],
    wsp_weight_only_res: AblationResult,
    wsp_whale_res: AblationResult,
    guardrail_off_res: AblationResult,
    verifier_off_res: AblationResult,
) -> list[AblationResult]:
    """Assemble all 6 mandatory ablations + WHALE alternating result."""
    return [
        run_no_llm_random_baseline(base_handle, oracle, seeds),
        run_gradient_adam_baseline(base_handle, oracle, seeds),
        run_harness_only_baseline(base_handle, oracle, seeds),
        wsp_weight_only_res,
        guardrail_off_res,
        verifier_off_res,
        wsp_whale_res,
    ]
