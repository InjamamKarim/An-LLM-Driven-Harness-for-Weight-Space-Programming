"""Explainable AI (XAI) forensics and causal attribution for weight-space edits."""

from xai.attribution import NeuronRangeAttribution, compute_neuron_range_attribution
from xai.counterfactual import CounterfactualResult, compute_counterfactual_necessity
from xai.recorder import EditExplanation, XAIRecorder
from xai.weight_diff import WeightDiffReport, build_weight_diff_report

__all__ = [
    "NeuronRangeAttribution",
    "compute_neuron_range_attribution",
    "CounterfactualResult",
    "compute_counterfactual_necessity",
    "EditExplanation",
    "XAIRecorder",
    "WeightDiffReport",
    "build_weight_diff_report",
]
