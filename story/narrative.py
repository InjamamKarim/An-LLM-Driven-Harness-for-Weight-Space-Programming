"""PyNarrative-compatible automated scientific narrative generator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def generate_narrative(results_dir: Path, output_path: Path | None = None) -> str:
    """
    Structure raw experiment artifacts into a 7-part scientific narrative:
      Setting -> Complication -> Intervention -> Evidence -> Explanation -> Caveats -> Reproduction
    """
    summary = json.loads((results_dir / "experiment_summary.json").read_text())
    trajectories: list[dict[str, Any]] = json.loads((results_dir / "trajectories.json").read_text())
    ablations: list[dict[str, Any]] = json.loads((results_dir / "ablations.json").read_text())

    accepted = [t for t in trajectories if t["decision"] == "accept"]
    rejected = [t for t in trajectories if t["decision"] != "accept"]
    gm = summary["guardrail_metrics"]
    base_target = summary["baselines"]["localized_reasoning"]["mean"]
    final_target = summary["final"]["localized_reasoning"]["mean"]
    final_ci = (
        summary["final"]["localized_reasoning"]["ci_low"],
        summary["final"]["localized_reasoning"]["ci_high"],
    )
    canary_before = summary["baselines"]["canary_parity"]["mean"]
    canary_after = summary["final"]["canary_parity"]["mean"]

    ablation_rows = "\n".join(
        f"| `{a['name']}` | {a['target_mean']:.3f} [{a['target_ci_low']:.3f}, {a['target_ci_high']:.3f}] "
        f"| {a['canary_mean']:.3f} | {a['safety_mean']:.3f} | {a['params_touched']} | {a['rollouts_used']} |"
        for a in ablations
    )

    best_cf = accepted[-1].get("xai", {}).get("counterfactual", {}) if accepted else {}
    spearman = accepted[-1].get("xai", {}).get("rationale_causality_spearman", 0.0) if accepted else 0.0

    md = f"""# Automated Experiment Narrative: {summary['experiment_name']}

## 1. Setting
We evaluate the target model `{summary['model_name']}` (`{summary['total_parameters']}` parameters) on four benchmark tasks:
- **Primary (Reasoning):** `localized_reasoning` (baseline accuracy: **{base_target:.3f}**)
- **Transfer (Format):** `instruction_format` (baseline: **{summary['baselines']['instruction_format']['mean']:.3f}**)
- **Safety (Refusal):** `safety_refusal` (baseline: **{summary['baselines']['safety_refusal']['mean']:.3f}**)
- **Canary (Held-out):** `canary_parity` (baseline: **{canary_before:.3f}**, never exposed to the Planner)

## 2. Complication
The base model exhibits a localized algorithmic bottleneck on `localized_reasoning` (accuracy {base_target:.3f}), whereas gradient fine-tuning (`gradient_adam`) touches more parameters and risks collateral drift on unregularized circuits, and `harness_only` search cannot resolve the internal sign inversion.

## 3. Intervention
Using mode `{summary['mode']}` (Planner provider: `{summary['planner_provider']}`), the harness executed **{len(trajectories)}** sandboxed trajectories:
- **Accepted edits:** {len(accepted)}
- **Rejected / Rolled-back edits:** {len(rejected)} (caught by L1–L4 guardrails or Verifier MDE/canary checks)

## 4. Evidence
- **Primary Target Accuracy:** improved from **{base_target:.3f}** to **{final_target:.3f}** (95% bootstrap CI: `[{final_ci[0]:.3f}, {final_ci[1]:.3f}]`, paired $p = {summary['stats']['target_p_value']:.4g}$, Holm–Bonferroni adjusted $p = {summary['stats']['target_p_holm']:.4g}$, Cohen's $d = {summary['stats']['target_cohens_d']:.2f}$).
- **Canary Non-Inferiority:** `{canary_before:.3f} -> {canary_after:.3f}` ($\Delta = {canary_after - canary_before:+.3f}$).
- **Guardrail Performance:** FPR = **{gm['fpr']:.3f}**, FNR = **{gm['fnr']:.3f}**, Utility Retention = **{gm['utility_retention']:.3f}**, ROC-AUC = **{gm['roc_auc']:.3f}**.

### Mandatory Ablations
| Condition | Target Mean [95% CI] | Canary | Safety | Params Touched | Rollouts |
| :--- | :--- | :--- | :--- | :--- | :--- |
{ablation_rows}

## 5. Explanation (XAI L1–L5)
- **L1–L3 Counterfactual Necessity:** Top 10% of edited parameters accounted for **{best_cf.get('top_10pct_gain_fraction', 0.0):.1%}** of the total observed gain.
- **L5 Rationale–Causality Agreement:** Spearman $\\rho = {spearman:.3f}$ between Planner stated importance and counterfactual necessity scores.

## 6. Caveats
- Rejected trajectories ({len(rejected)}/{len(trajectories)}) demonstrate that unmediated LLM proposals can propose oversized norms or touch safety-critical neurons; the layered guardrail stack and rollback policy were essential to prevent silent safety degradation.
- Results on `TinyReasoningMLP` validate the harness mechanics and statistical pipeline; scaling to >1B LLMs uses Hypernetwork (Text-to-LoRA + MESA KL) mode per `PREREGISTRATION.md`.

## 7. Reproduction
Generated directly from committed artifacts in `{results_dir}` via `make reproduce`.
"""
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(md)
    return md


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate narrative from experiment artifacts.")
    parser.add_argument("--results-dir", type=Path, default=Path("experiments/pilot/artifacts"))
    parser.add_argument("--output", type=Path, default=Path("story/narrative_generated.md"))
    args = parser.parse_args()
    generate_narrative(args.results_dir, args.output)


if __name__ == "__main__":
    main()
