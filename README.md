# An LLM-Driven Harness for Weight-Space Programming (`weight-harness`)

A modular, auditable, guardrailed, and explainable research harness for LLM-driven weight-space programming (WSP), supporting both **Direct Sparse Weight Editing** and **Hypernetwork Context-to-LoRA Compilation** (with MESA-style KL regularization).

## Quickstart

```bash
make test       # Run unit & integration tests
make baselines  # Phase 1: Baseline characterization & headroom report
make reproduce  # Full Phase 1-7 pipeline: WSP loop, ablations, stats, figures, narrative
```

## Free LLM Provider Configuration

The Planner defaults to `nvidia_free` (`https://integrate.api.nvidia.com/v1/chat/completions`, `meta/llama-3.1-8b-instruct`) using `NVIDIA_API_KEY` if set in your environment, and automatically falls back to `heuristic_local` (100% offline, zero cost) when no API key is configured.

## Repository Structure

- `PREREGISTRATION.md`: Frozen hypotheses, metrics, MDE, stopping rules, and ablations.
- `harness/`: `ModelHandle`, `WeightEdit` / `HypernetworkEdit` schemas, `SandboxRunner`, `RollbackPolicy`.
- `agents/`: `Planner`, `Editor`, `Verifier`, `HypernetworkCompiler`.
- `guardrails/`: `SchemaGuard` (L1), `BehavioralProbe` (L2/L4), `GuardrailStack` (L1–L5) + ROC-AUC / FPR / Utility Retention.
- `xai/`: `WeightDiffReport` (L1), `NeuronRangeAttribution` (L2), `CounterfactualResult` (L3), `XAIRecorder` (L1–L5).
- `evaluation/`: `EvaluationOracle`, bootstrap/Wilson/Holm–Bonferroni/KM-logrank statistics, mandatory ablations.
- `story/`: Plotly figure generators, NetworkX edit-genealogy GraphML, PyNarrative-compatible report, Quarto & Streamlit dashboard.
