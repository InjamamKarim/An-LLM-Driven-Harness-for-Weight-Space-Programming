"""Interactive Streamlit dashboard for inspecting weight-space edits, XAI, and guardrails."""

from __future__ import annotations

import json
from pathlib import Path

try:
    import plotly.io as pio
    import streamlit as st
except ImportError:  # pragma: no cover
    st = None
    pio = None


def main() -> None:
    if st is None or pio is None:
        print("Install streamlit and plotly to launch the dashboard: streamlit run story/dashboard/app.py")
        return

    st.set_page_config(page_title="Weight-Harness Explorer", layout="wide")
    st.title("LLM-Driven Weight-Space Programming Harness")

    artifacts_dir = Path("experiments/pilot/artifacts")
    figures_dir = Path("story/figures")
    summary_path = artifacts_dir / "experiment_summary.json"
    if not summary_path.exists():
        st.warning("No experiment artifacts found. Run `make reproduce` first.")
        return

    summary = json.loads(summary_path.read_text())
    trajectories = json.loads((artifacts_dir / "trajectories.json").read_text())

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Target Accuracy", f"{summary['final']['localized_reasoning']['mean']:.3f}")
    col2.metric("Canary Accuracy", f"{summary['final']['canary_parity']['mean']:.3f}")
    col3.metric("Guardrail ROC-AUC", f"{summary['guardrail_metrics']['roc_auc']:.3f}")
    col4.metric("Utility Retention", f"{summary['guardrail_metrics']['utility_retention']:.1%}")

    st.subheader("Interactive Figures")
    for fname in ["probe_trajectories.json", "ablation_forest_plot.json", "weight_diff_norms.json"]:
        fpath = figures_dir / fname
        if fpath.exists():
            st.plotly_chart(pio.from_json(fpath.read_text()), use_container_width=True)

    st.subheader("Trajectory & XAI Inspector")
    for t in trajectories:
        with st.expander(f"Iteration {t['iteration']} — {t['decision']} (Δtarget={t['observed_target_delta']:+.3f})"):
            st.json(t)


if __name__ == "__main__":
    main()
