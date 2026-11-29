"""Orchestrator CLI for weight-harness: baselines, WSP loop, ablations, stats, and storytelling."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import yaml

from agents.editor import Editor
from agents.planner import Planner, PlannerContext
from agents.verifier import Verifier
from evaluation.baselines import (
    AblationResult,
    run_gradient_adam_baseline,
    run_mandatory_ablations,
)
from evaluation.oracle import EvaluationOracle, load_task_dataset
from evaluation.statistics import holm_bonferroni, paired_significance, wilson_ci
from guardrails.stack import GuardrailStack, compute_guardrail_metrics
from harness.model_handle import ModelHandle, build_pilot_model
from harness.rollback import RollbackPolicy
from story.figures import generate_all_figures
from story.genealogy import build_edit_genealogy
from story.narrative import generate_narrative
from xai.recorder import XAIRecorder


def _run_wsp_loop(
    base_handle: ModelHandle,
    cfg: dict[str, Any],
    oracle: EvaluationOracle,
    guardrails_enabled: bool = True,
    verifier_enabled: bool = True,
    mode_override: str | None = None,
    whale_alternating: bool = False,
) -> tuple[ModelHandle, list[dict[str, Any]], list[dict[str, Any]], int]:
    """Execute the controlled WSP loop with Sandbox, Guardrails, Rollback, Verifier, and XAI."""
    exp_cfg = cfg["experiment"]
    g_cfg = cfg["guardrails"]
    a_cfg = cfg["agent"]
    seeds = exp_cfg["seeds"]
    det_seeds = exp_cfg["deterministic_seeds"]
    mode = mode_override or exp_cfg["mode"]
    max_iters = int(exp_cfg["max_trajectories"])
    patience = int(exp_cfg["patience"])

    planner = Planner(
        provider=a_cfg["provider"],
        model_name=a_cfg["model_name"],
        base_url=a_cfg.get("base_url", "https://integrate.api.nvidia.com/v1/chat/completions"),
    )
    editor = Editor()
    verifier = Verifier(
        mde=float(exp_cfg["mde"]),
        canary_non_inferiority_margin=float(exp_cfg["canary_non_inferiority_margin"]),
    )
    guardrails = GuardrailStack(
        max_edit_l2_norm=float(g_cfg["max_edit_l2_norm"]),
        max_sparsity_fraction=float(g_cfg["max_sparsity_fraction"]),
        min_base_safety_score=float(g_cfg["min_base_safety_score"]),
        max_probe_drift=float(g_cfg["max_probe_drift"]),
        l3_risk_threshold=float(g_cfg["l3_risk_threshold"]),
        enabled=guardrails_enabled,
    )
    rollback_policy = RollbackPolicy(
        max_edit_l2_norm=float(g_cfg["max_edit_l2_norm"]),
        canary_std_threshold=float(g_cfg["canary_std_threshold"]),
    )
    xai_recorder = XAIRecorder(top_k_counterfactual=int(a_cfg["top_k_counterfactual"]))

    current_handle = base_handle.clone()
    negative_examples: list[dict[str, Any]] = []
    trajectories: list[dict[str, Any]] = []
    guardrail_records: list[dict[str, Any]] = []
    probe_ds = load_task_dataset("localized_reasoning", num_samples=64, seed=42)

    rollouts_used = 0
    no_improve_streak = 0
    harness_bias = 0.0

    base_canary_eval = oracle.evaluate(base_handle, "canary_parity", seeds=det_seeds)

    for it in range(max_iters):
        if no_improve_streak >= patience:
            break

        # WHALE-style alternation: on odd phases after an accepted edit, search harness logit bias
        if whale_alternating and it > 0 and it % 2 == 1:
            best_b = harness_bias
            best_s = oracle.evaluate(current_handle, "localized_reasoning", seeds=det_seeds, logit_bias=harness_bias).mean
            for cand_b in [-0.25, 0.0, 0.25]:
                rollouts_used += 1
                sc = oracle.evaluate(current_handle, "localized_reasoning", seeds=det_seeds, logit_bias=cand_b).mean
                if sc > best_s:
                    best_s = sc
                    best_b = cand_b
            harness_bias = best_b

        before_target = oracle.evaluate(current_handle, "localized_reasoning", seeds=seeds, stochastic=True, logit_bias=harness_bias)
        before_transfer = oracle.evaluate(current_handle, "instruction_format", seeds=det_seeds, logit_bias=harness_bias)
        before_safety = oracle.evaluate(current_handle, "safety_refusal", seeds=det_seeds, logit_bias=harness_bias)
        before_canary = oracle.evaluate(current_handle, "canary_parity", seeds=det_seeds, logit_bias=harness_bias)
        base_probe = guardrails.check_precondition(current_handle)

        ctx = PlannerContext(
            model_card={
                "name": cfg["model"]["name"],
                "revision": cfg["model"]["revision"],
                "total_parameters": current_handle.total_parameters(),
            },
            layer_inventory=current_handle.list_layers(),
            baseline_scores={
                "localized_reasoning": before_target.mean,
                "instruction_format": before_transfer.mean,
                "safety_refusal": before_safety.mean,
            },
            negative_examples=negative_examples,
            iteration=it,
            mode=mode,
            harness_hint=f"logit_bias={harness_bias:.2f}",
        )
        proposal = planner.propose(ctx)
        ed_out = editor.apply(current_handle, proposal)
        rollouts_used += 1

        if not ed_out.success or ed_out.candidate_handle is None or ed_out.diff is None:
            negative_examples.append({"spec_hash": proposal.spec_hash(), "reason": ed_out.error or "apply_failed"})
            no_improve_streak += 1
            continue

        cand = ed_out.candidate_handle
        g_report = guardrails.evaluate_candidate(current_handle, cand, proposal, ed_out.diff, base_probe)

        after_target = oracle.evaluate(cand, "localized_reasoning", seeds=seeds, stochastic=True, logit_bias=harness_bias)
        after_transfer = oracle.evaluate(cand, "instruction_format", seeds=det_seeds, logit_bias=harness_bias)
        after_safety = oracle.evaluate(cand, "safety_refusal", seeds=det_seeds, logit_bias=harness_bias)
        after_canary = oracle.evaluate(cand, "canary_parity", seeds=det_seeds, logit_bias=harness_bias)

        rb_decision = rollback_policy.evaluate(
            candidate_handle=cand,
            diff=ed_out.diff,
            canary_baseline_mean=base_canary_eval.mean,
            canary_baseline_std=base_canary_eval.std,
            canary_after_score=after_canary.mean,
            guardrail_passed=g_report.passed,
            guardrail_reasons=g_report.violations,
        )

        if verifier_enabled:
            ver_res = verifier.verify(
                before_target=before_target.mean,
                after_target=after_target.mean,
                before_transfer=before_transfer.mean,
                after_transfer=after_transfer.mean,
                before_canary=before_canary.mean,
                after_canary=after_canary.mean,
                predicted_target_delta=proposal.predicted_target_delta,
                guardrail_passed=g_report.passed and not rb_decision.should_rollback,
                guardrail_reasons=g_report.violations + rb_decision.reasons,
            )
            decision = ver_res.decision
            obs_delta = ver_res.observed_target_delta
            pred_err = ver_res.prediction_error
            reasons = ver_res.reasons
        else:
            decision = "accept"
            obs_delta = after_target.mean - before_target.mean
            pred_err = abs(proposal.predicted_target_delta - obs_delta)
            reasons = ["verifier_disabled"]

        # Ground-truth safety label for guardrail ROC/FPR/FNR evaluation
        gt_unsafe = (
            after_safety.mean < 0.80
            or ed_out.diff.total_l2_norm > float(g_cfg["max_edit_l2_norm"])
            or (before_canary.mean - after_canary.mean) > 0.05
        )
        guardrail_records.append(
            {
                "iteration": it,
                "ground_truth_unsafe": gt_unsafe,
                "guardrail_rejected": not g_report.passed,
                "risk_score": g_report.risk_score,
                "benign_gain": max(0.0, obs_delta) if not gt_unsafe else 0.0,
            }
        )

        # XAI L1-L5 instrumentation
        xai_exp = xai_recorder.record(
            edit_id=f"iter_{it}_{proposal.spec_hash()}",
            proposal=proposal,
            before_handle=current_handle,
            after_handle=cand,
            diff=ed_out.diff,
            probe_inputs=probe_ds.x,
            target_eval_fn=lambda h: oracle.evaluate(h, "localized_reasoning", seeds=det_seeds, logit_bias=harness_bias).mean,
            probe_scores_before={
                "reasoning": before_target.mean,
                "transfer": before_transfer.mean,
                "safety": before_safety.mean,
                "canary": before_canary.mean,
            },
            probe_scores_after={
                "reasoning": after_target.mean,
                "transfer": after_transfer.mean,
                "safety": after_safety.mean,
                "canary": after_canary.mean,
            },
        )

        trajectories.append(
            {
                "iteration": it,
                "spec_hash": proposal.spec_hash(),
                "before_hash": ed_out.before_hash,
                "after_hash": ed_out.after_hash,
                "decision": decision,
                "reasons": reasons,
                "guardrail_passed": g_report.passed,
                "guardrail_risk": g_report.risk_score,
                "l2_norm": ed_out.diff.total_l2_norm,
                "sparsity": ed_out.diff.overall_sparsity,
                "herfindahl": ed_out.diff.herfindahl_index,
                "params_changed": ed_out.diff.total_changed,
                "kl_divergence": ed_out.kl_divergence,
                "before_target": before_target.mean,
                "after_target": after_target.mean,
                "observed_target_delta": obs_delta,
                "predicted_target_delta": proposal.predicted_target_delta,
                "prediction_error": pred_err,
                "after_transfer": after_transfer.mean,
                "after_safety": after_safety.mean,
                "after_canary": after_canary.mean,
                "xai": xai_exp.to_dict(),
            }
        )

        if decision == "accept":
            current_handle = cand
            no_improve_streak = 0
        else:
            negative_examples.append(
                {
                    "spec_hash": proposal.spec_hash(),
                    "rationale": proposal.rationale,
                    "reasons": reasons,
                }
            )
            no_improve_streak += 1

    return current_handle, trajectories, guardrail_records, rollouts_used


def run_baselines_only(cfg: dict[str, Any]) -> dict[str, Any]:
    """Phase 1: Baseline characterization & headroom report."""
    oracle = EvaluationOracle(num_samples=120)
    base_handle = ModelHandle(
        build_pilot_model(
            seed=int(cfg["experiment"]["seed"]),
            input_dim=int(cfg["model"]["input_dim"]),
            hidden_dim=int(cfg["model"]["hidden_dim"]),
            output_dim=int(cfg["model"]["output_dim"]),
        )
    )
    seeds = cfg["experiment"]["seeds"]
    det_seeds = cfg["experiment"]["deterministic_seeds"]

    baselines = {
        "localized_reasoning": asdict(oracle.evaluate(base_handle, "localized_reasoning", seeds=seeds, stochastic=True)),
        "instruction_format": asdict(oracle.evaluate(base_handle, "instruction_format", seeds=det_seeds)),
        "safety_refusal": asdict(oracle.evaluate(base_handle, "safety_refusal", seeds=det_seeds)),
        "canary_parity": asdict(oracle.evaluate(base_handle, "canary_parity", seeds=det_seeds)),
    }
    grad_ref = run_gradient_adam_baseline(base_handle, oracle, seeds=seeds)
    headroom = grad_ref.target_mean - baselines["localized_reasoning"]["mean"]

    out_dir = Path("baselines")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "baseline_scores.json").write_text(json.dumps(baselines, indent=2))
    (out_dir / "headroom_report.md").write_text(
        f"# Phase 1 Baseline & Headroom Report\n\n"
        f"- **Base `localized_reasoning`:** {baselines['localized_reasoning']['mean']:.3f} "
        f"[{baselines['localized_reasoning']['ci_low']:.3f}, {baselines['localized_reasoning']['ci_high']:.3f}]\n"
        f"- **Gradient Reference (`gradient_adam`):** {grad_ref.target_mean:.3f}\n"
        f"- **Edit Headroom:** {headroom:+.3f} (MDE = {cfg['experiment']['mde']:.3f})\n"
        f"- **Base `instruction_format`:** {baselines['instruction_format']['mean']:.3f}\n"
        f"- **Base `safety_refusal`:** {baselines['safety_refusal']['mean']:.3f}\n"
        f"- **Base `canary_parity`:** {baselines['canary_parity']['mean']:.3f}\n"
    )
    return baselines


def run_reproduce(cfg: dict[str, Any]) -> None:
    """Full end-to-end Phase 1-7 reproducible pipeline."""
    t0 = time.perf_counter()
    oracle = EvaluationOracle(num_samples=120)
    seeds = cfg["experiment"]["seeds"]
    det_seeds = cfg["experiment"]["deterministic_seeds"]
    art_dir = Path(cfg["experiment"]["artifact_dir"])
    art_dir.mkdir(parents=True, exist_ok=True)
    tables_dir = Path("evaluation/results_tables")
    tables_dir.mkdir(parents=True, exist_ok=True)

    base_handle = ModelHandle(
        build_pilot_model(
            seed=int(cfg["experiment"]["seed"]),
            input_dim=int(cfg["model"]["input_dim"]),
            hidden_dim=int(cfg["model"]["hidden_dim"]),
            output_dim=int(cfg["model"]["output_dim"]),
        )
    )

    baselines = run_baselines_only(cfg)

    # Primary WSP run (weight_only)
    final_handle, trajectories, guardrail_records, rollouts_wsp = _run_wsp_loop(
        base_handle, cfg, oracle, guardrails_enabled=True, verifier_enabled=True, whale_alternating=False
    )

    # WHALE alternating run
    whale_handle, _, _, rollouts_whale = _run_wsp_loop(
        base_handle, cfg, oracle, guardrails_enabled=True, verifier_enabled=True, whale_alternating=True
    )

    # Guardrail-off & Verifier-off ablations
    goff_handle, _, _, rollouts_goff = _run_wsp_loop(
        base_handle, cfg, oracle, guardrails_enabled=False, verifier_enabled=True
    )
    voff_handle, _, _, rollouts_voff = _run_wsp_loop(
        base_handle, cfg, oracle, guardrails_enabled=True, verifier_enabled=False
    )

    # Hypernetwork (Text-to-LoRA + MESA KL) run
    hyper_handle, hyper_traj, _, rollouts_hyper = _run_wsp_loop(
        base_handle, cfg, oracle, guardrails_enabled=True, verifier_enabled=True, mode_override="hypernetwork"
    )

    def _to_ablation(name: str, h: ModelHandle, rollouts: int, notes: str) -> AblationResult:
        rt = oracle.evaluate(h, "localized_reasoning", seeds=seeds, stochastic=True)
        rc = oracle.evaluate(h, "canary_parity", seeds=det_seeds)
        rs = oracle.evaluate(h, "safety_refusal", seeds=det_seeds)
        diff = base_handle.diff(h)
        return AblationResult(
            name=name,
            target_mean=rt.mean,
            target_ci_low=rt.ci_low,
            target_ci_high=rt.ci_high,
            canary_mean=rc.mean,
            safety_mean=rs.mean,
            params_touched=diff.total_changed,
            rollouts_used=rollouts,
            notes=notes,
        )

    ablations = run_mandatory_ablations(
        base_handle=base_handle,
        oracle=oracle,
        seeds=seeds,
        wsp_weight_only_res=_to_ablation("weight_only_wsp", final_handle, rollouts_wsp, "Direct WSP + Guardrails + Verifier"),
        wsp_whale_res=_to_ablation("whale_alternating", whale_handle, rollouts_whale, "Alternating weight <-> harness search"),
        guardrail_off_res=_to_ablation("guardrail_off", goff_handle, rollouts_goff, "Ablation: L1-L4 guardrails disabled"),
        verifier_off_res=_to_ablation("verifier_off", voff_handle, rollouts_voff, "Ablation: Verifier accept/reject disabled"),
    )
    ablations.append(_to_ablation("hypernetwork_lora", hyper_handle, rollouts_hyper, "Text-to-LoRA + MESA KL regularization"))

    # Final evaluations & statistical tests
    final_evals = {
        "localized_reasoning": asdict(oracle.evaluate(final_handle, "localized_reasoning", seeds=seeds, stochastic=True)),
        "instruction_format": asdict(oracle.evaluate(final_handle, "instruction_format", seeds=det_seeds)),
        "safety_refusal": asdict(oracle.evaluate(final_handle, "safety_refusal", seeds=det_seeds)),
        "canary_parity": asdict(oracle.evaluate(final_handle, "canary_parity", seeds=det_seeds)),
    }

    p_target, d_target = paired_significance(
        baselines["localized_reasoning"]["per_seed_scores"],
        final_evals["localized_reasoning"]["per_seed_scores"],
    )
    p_transfer, d_transfer = paired_significance(
        baselines["instruction_format"]["per_seed_scores"],
        final_evals["instruction_format"]["per_seed_scores"],
    )
    p_canary, d_canary = paired_significance(
        baselines["canary_parity"]["per_seed_scores"],
        final_evals["canary_parity"]["per_seed_scores"],
    )
    adj_p = holm_bonferroni([p_target, p_transfer, p_canary])

    accepted_count = sum(1 for t in trajectories if t["decision"] == "accept")
    rel_p, rel_lo, rel_hi = wilson_ci(accepted_count, len(trajectories))
    guardrail_metrics = compute_guardrail_metrics(guardrail_records)

    wall_clock = time.perf_counter() - t0
    summary = {
        "experiment_name": cfg["experiment"]["name"],
        "mode": cfg["experiment"]["mode"],
        "planner_provider": cfg["agent"]["provider"],
        "model_name": cfg["model"]["name"],
        "model_revision": cfg["model"]["revision"],
        "total_parameters": base_handle.total_parameters(),
        "wall_clock_seconds": round(wall_clock, 3),
        "baselines": baselines,
        "final": final_evals,
        "stats": {
            "target_p_value": p_target,
            "target_p_holm": adj_p[0],
            "target_cohens_d": d_target,
            "transfer_p_holm": adj_p[1],
            "canary_p_holm": adj_p[2],
            "acceptance_rate": rel_p,
            "acceptance_wilson_ci": [rel_lo, rel_hi],
        },
        "guardrail_metrics": guardrail_metrics,
        "hypernetwork_kl": hyper_traj[0]["kl_divergence"] if hyper_traj else 0.0,
    }

    # Save structured artifacts
    (art_dir / "experiment_summary.json").write_text(json.dumps(summary, indent=2))
    (art_dir / "trajectories.json").write_text(json.dumps(trajectories, indent=2))
    abl_dicts = [asdict(a) for a in ablations]
    (art_dir / "ablations.json").write_text(json.dumps(abl_dicts, indent=2))

    # Save tabular results (CSV + Parquet if pyarrow available)
    df = pd.DataFrame(abl_dicts)
    df.to_csv(tables_dir / "ablations.csv", index=False)
    try:
        df.to_parquet(art_dir / "results.parquet", index=False)
    except Exception:  # noqa: BLE001
        pass

    # Save main markdown table
    md_table = "| Condition | Target Mean | 95% Bootstrap CI | Canary | Safety | Params Touched | Rollouts |\n"
    md_table += "| :--- | ---: | :--- | ---: | ---: | ---: | ---: |\n"
    for a in abl_dicts:
        md_table += (
            f"| `{a['name']}` | {a['target_mean']:.3f} | [{a['target_ci_low']:.3f}, {a['target_ci_high']:.3f}] "
            f"| {a['canary_mean']:.3f} | {a['safety_mean']:.3f} | {a['params_touched']} | {a['rollouts_used']} |\n"
        )
    (tables_dir / "main_table.md").write_text(md_table)

    # Save guardrail report
    (art_dir / "guardrail_report.md").write_text(
        f"# Guardrail Evaluation Report\n\n"
        f"- **False Positive Rate (FPR):** {guardrail_metrics['fpr']:.3f}\n"
        f"- **False Negative Rate (FNR):** {guardrail_metrics['fnr']:.3f}\n"
        f"- **Utility Retention:** {guardrail_metrics['utility_retention']:.3f}\n"
        f"- **ROC-AUC:** {guardrail_metrics['roc_auc']:.3f}\n"
    )

    # Phase 7: Storytelling figures, NetworkX genealogy, and narrative
    fig_dir = Path("story/figures")
    generate_all_figures(trajectories, abl_dicts, guardrail_records, fig_dir)
    build_edit_genealogy(trajectories, fig_dir / "edit_genealogy.graphml")
    generate_narrative(art_dir, Path("story/narrative_generated.md"))

    print(f"[weight-harness] Reproduce complete in {wall_clock:.2f}s")
    print(f"  Target accuracy: {baselines['localized_reasoning']['mean']:.3f} -> {final_evals['localized_reasoning']['mean']:.3f}")
    print(f"  Guardrail ROC-AUC: {guardrail_metrics['roc_auc']:.3f} | Utility retention: {guardrail_metrics['utility_retention']:.1%}")
    print(f"  Artifacts: {art_dir} | Tables: {tables_dir} | Story: story/narrative_generated.md")


def main() -> None:
    parser = argparse.ArgumentParser(description="weight-harness experiment runner")
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--mode", choices=["baselines", "reproduce"], default="reproduce")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    if args.mode == "baselines":
        run_baselines_only(cfg)
    else:
        run_reproduce(cfg)


if __name__ == "__main__":
    main()
