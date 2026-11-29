"""Evaluation oracle, statistical rigor, and mandatory ablations."""

from evaluation.baselines import AblationResult, run_mandatory_ablations
from evaluation.oracle import EvalResult, EvaluationOracle, TaskDataset, load_task_dataset
from evaluation.statistics import (
    bootstrap_ci,
    cohens_d_paired,
    holm_bonferroni,
    kaplan_meier_logrank,
    paired_significance,
    wilson_ci,
)

__all__ = [
    "AblationResult",
    "run_mandatory_ablations",
    "EvalResult",
    "EvaluationOracle",
    "TaskDataset",
    "load_task_dataset",
    "bootstrap_ci",
    "cohens_d_paired",
    "holm_bonferroni",
    "kaplan_meier_logrank",
    "paired_significance",
    "wilson_ci",
]
