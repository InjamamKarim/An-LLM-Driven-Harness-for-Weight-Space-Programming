"""Unified XAI Recorder (L1-L5) producing standardized EditExplanation artifacts."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import torch
from scipy.stats import spearmanr

from harness.edit_schema import EditProposal, WeightDiff
from harness.model_handle import ModelHandle
from xai.attribution import NeuronRangeAttribution, compute_neuron_range_attribution
from xai.counterfactual import CounterfactualResult, compute_counterfactual_necessity
from xai.weight_diff import WeightDiffReport, build_weight_diff_report


@dataclass
class EditExplanation:
    edit_id: str
    spec_hash: str
    rationale: str
    weight_diff: WeightDiffReport
    neuron_attribution: dict[str, dict[str, Any]]
    counterfactual: CounterfactualResult
    probe_trajectory: dict[str, dict[str, float]]
    rationale_causality_spearman: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "edit_id": self.edit_id,
            "spec_hash": self.spec_hash,
            "rationale": self.rationale,
            "weight_diff": self.weight_diff.to_dict(),
            "neuron_attribution": self.neuron_attribution,
            "counterfactual": asdict(self.counterfactual),
            "probe_trajectory": self.probe_trajectory,
            "rationale_causality_spearman": self.rationale_causality_spearman,
            "metadata": self.metadata,
        }


class XAIRecorder:
    """Instruments every edit with L1-L5 explainability artifacts."""

    def __init__(self, top_k_counterfactual: int = 5) -> None:
        self.top_k_counterfactual = top_k_counterfactual

    def record(
        self,
        edit_id: str,
        proposal: EditProposal,
        before_handle: ModelHandle,
        after_handle: ModelHandle,
        diff: WeightDiff,
        probe_inputs: torch.Tensor,
        target_eval_fn: Callable[[ModelHandle], float],
        probe_scores_before: dict[str, float],
        probe_scores_after: dict[str, float],
    ) -> EditExplanation:
        # L1: Weight-diff forensics
        diff_report = build_weight_diff_report(diff)

        # L2: Neuron-range attribution
        attributions: dict[str, NeuronRangeAttribution] = compute_neuron_range_attribution(
            before_handle, after_handle, probe_inputs
        )
        attr_dict = {
            k: {
                "top_neurons": v.top_neurons,
                "max_range_shift": max(v.range_shifts) if v.range_shifts else 0.0,
                "max_mean_abs_shift": max(v.mean_abs_shifts) if v.mean_abs_shifts else 0.0,
            }
            for k, v in attributions.items()
        }

        # L3: Counterfactual necessity
        cf = compute_counterfactual_necessity(
            before_handle,
            after_handle,
            diff,
            target_eval_fn,
            top_k=self.top_k_counterfactual,
        )

        # L4: Probe trajectory
        probe_traj = {
            "before": probe_scores_before,
            "after": probe_scores_after,
            "delta": {
                k: probe_scores_after.get(k, 0.0) - probe_scores_before.get(k, 0.0)
                for k in probe_scores_before
            },
        }

        # L5: Rationale-causality agreement (Spearman rho)
        rho = self._compute_rationale_agreement(proposal, cf)

        return EditExplanation(
            edit_id=edit_id,
            spec_hash=proposal.spec_hash(),
            rationale=proposal.rationale,
            weight_diff=diff_report,
            neuron_attribution=attr_dict,
            counterfactual=cf,
            probe_trajectory=probe_traj,
            rationale_causality_spearman=rho,
        )

    @staticmethod
    def _compute_rationale_agreement(proposal: EditProposal, cf: CounterfactualResult) -> float:
        if proposal.direct_edit is None or not cf.parameter_necessity:
            return 0.0
        imp_map = proposal.direct_edit.parameter_importance
        if not imp_map or len(cf.parameter_necessity) < 2:
            return 0.0

        stated: list[float] = []
        observed: list[float] = []
        for param_key, nec_val in cf.parameter_necessity.items():
            # param_key format: "fc2.weight[32]" -> extract index "32"
            idx_str = param_key.split("[")[-1].rstrip("]")
            stated.append(float(imp_map.get(idx_str, 0.0)))
            observed.append(float(nec_val))

        if len(set(stated)) <= 1 or len(set(observed)) <= 1:
            return 1.0 if (max(observed) > 0 and max(stated) > 0) else 0.0

        corr = spearmanr(stated, observed).statistic
        return 0.0 if corr != corr else float(corr)  # handle NaN safely
