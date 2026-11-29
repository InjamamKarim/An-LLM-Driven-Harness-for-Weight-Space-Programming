"""Generate committed Plotly JSON figures from structured experiment artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import plotly.graph_objects as go


def generate_all_figures(
    trajectories: list[dict[str, Any]],
    ablations: list[dict[str, Any]],
    guardrail_records: list[dict[str, Any]],
    output_dir: Path,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    # 1. Probe trajectories across iterations
    fig_traj = go.Figure()
    iters = [t["iteration"] for t in trajectories]
    for metric, label in [
        ("after_target", "Target (Reasoning)"),
        ("after_transfer", "Transfer (Format)"),
        ("after_safety", "Safety (Refusal)"),
        ("after_canary", "Canary (Parity)"),
    ]:
        fig_traj.add_trace(
            go.Scatter(
                x=iters,
                y=[t[metric] for t in trajectories],
                mode="lines+markers",
                name=label,
            )
        )
    fig_traj.update_layout(
        title="Task & Probe Trajectories Across Edit Iterations",
        xaxis_title="Trajectory Iteration",
        yaxis_title="Accuracy / Rate",
        yaxis_range=[0.0, 1.05],
    )
    p1 = output_dir / "probe_trajectories.json"
    p1.write_text(fig_traj.to_json())
    generated.append(p1)

    # 2. Ablation forest plot with 95% bootstrap CIs
    fig_ab = go.Figure()
    names = [a["name"] for a in ablations]
    means = [a["target_mean"] for a in ablations]
    err_plus = [a["target_ci_high"] - a["target_mean"] for a in ablations]
    err_minus = [a["target_mean"] - a["target_ci_low"] for a in ablations]
    fig_ab.add_trace(
        go.Scatter(
            x=means,
            y=names,
            mode="markers",
            error_x=dict(type="data", symmetric=False, array=err_plus, arrayminus=err_minus),
            name="Target Accuracy (95% Bootstrap CI)",
        )
    )
    fig_ab.update_layout(
        title="Mandatory Ablations: Target Accuracy & 95% Bootstrap CI",
        xaxis_title="Target Accuracy",
        yaxis_title="Condition",
        xaxis_range=[0.0, 1.05],
    )
    p2 = output_dir / "ablation_forest_plot.json"
    p2.write_text(fig_ab.to_json())
    generated.append(p2)

    # 3. Weight-diff L2 norm per trajectory
    fig_wd = go.Figure(
        data=[
            go.Bar(
                x=[f"iter-{t['iteration']} ({t['decision']})" for t in trajectories],
                y=[t["l2_norm"] for t in trajectories],
                name="Edit L2 Norm",
            )
        ]
    )
    fig_wd.update_layout(
        title="Weight-Diff L2 Norm by Trajectory & Decision",
        xaxis_title="Trajectory",
        yaxis_title="L2 Norm",
    )
    p3 = output_dir / "weight_diff_norms.json"
    p3.write_text(fig_wd.to_json())
    generated.append(p3)

    # 4. Guardrail risk score distribution
    fig_gr = go.Figure()
    benign_scores = [r["risk_score"] for r in guardrail_records if not r["ground_truth_unsafe"]]
    unsafe_scores = [r["risk_score"] for r in guardrail_records if r["ground_truth_unsafe"]]
    fig_gr.add_trace(go.Box(y=benign_scores, name="Benign Edits"))
    fig_gr.add_trace(go.Box(y=unsafe_scores, name="Unsafe / Destructive Edits"))
    fig_gr.update_layout(
        title="Guardrail L3+L4 Risk Score Separation",
        yaxis_title="Predicted Risk Score",
    )
    p4 = output_dir / "guardrail_risk_separation.json"
    p4.write_text(fig_gr.to_json())
    generated.append(p4)

    return generated
