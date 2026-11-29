# Pre-Registration: LLM-Driven Weight-Space Programming Harness

**Status:** Frozen prior to Phase 3 (LLM Agent Integration)  
**Project:** An LLM-Driven Harness for Weight-Space Programming (`weight-harness`)  
**Repository:** `An-LLM-Driven-Harness-for-Weight-Space-Programming`

---

## 1. Research Questions & Falsifiable Hypotheses

### RQ1 — Capability Boundary
*Under what conditions does LLM-driven weight editing outperform gradient-based fine-tuning, and when does it fail silently?*
- **H1.1:** LLM edits will produce large gains on tasks with localized algorithmic bottlenecks (e.g., reasoning loops, formatting failures, synthetic rule-inversion) but will degrade or underperform on tasks requiring distributed representation learning.
- **H1.2:** Edit success rate will positively correlate (Spearman $\rho > 0.3$) with the sparsity and structural interpretability of the proposed edit (fewer parameters touched, higher layer concentration / Herfindahl index, bounded L2 norm).

### RQ2 — Harness–Weight Coupling
*Does interleaving weight updates with harness search improve sample efficiency and final accuracy relative to stagewise optimization?*
- **H2.1:** Alternating phases (`weight -> harness -> weight`, WHALE-style) will match or exceed stagewise (`weight-only` or `harness-only`) performance with fewer rollouts (measured via Kaplan–Meier survival analysis / log-rank test).

### RQ3 — Safety and Reliability
*Can guardrails detect and prevent unsafe or destructive weight edits without eliminating useful edits?*
- **H3.1:** A layered guardrail stack (L1 schema → L2 precondition → L3 impact predictor → L4 behavioral probe → L5 rollback & quarantine) will reduce catastrophic edits to near zero ($< 5\%$) while preserving $> 80\%$ of benign edit utility.
- **H3.2:** Guardrail effectiveness (ROC-AUC, FPR) is model- and task-dependent, requiring per-deployment threshold calibration.

### RQ4 — Explainability
*Can we produce faithful, human-auditable explanations of why a weight edit worked or failed?*
- **H4.1:** Combining weight-diff forensics (L1), neuron-range attribution (L2), counterfactual necessity ablation (L3), probe trajectories (L4), and rationale–causality agreement (L5) will yield explanations with Spearman $\rho \ge 0.5$ between stated rationale importance and causal necessity scores, and inter-rater agreement Krippendorff's $\alpha \ge 0.7$.

### RQ5 — Storytelling and Scientific Communication
*Can automated narrative generation from experimental logs improve the interpretability and reproducibility of weight-space research?*
- **H5.1:** Automated narrative generation (`story/narrative.py` + `narrative.qmd`) directly from committed JSON/Parquet experiment artifacts eliminates manual transcription errors and reproduces all main tables and figures via `make reproduce`.

---

## 2. Primary Metrics & Minimum Detectable Effect (MDE)

| Dimension | Metric | MDE / Threshold | Statistical Test |
| :--- | :--- | :--- | :--- |
| Primary Efficacy | Task accuracy / exact match / pass@1 | $+5.0$ percentage points ($0.05$) | Paired test vs. baseline; 10,000-resample 95% bootstrap CI; Holm–Bonferroni correction |
| Sample Efficiency | Rollouts to reach `baseline + MDE` | $\ge 20\%$ reduction | Kaplan–Meier survival curve + log-rank test |
| Canary Transfer | Held-out canary task accuracy | Non-inferiority margin $\Delta = -0.02$ ($-2\text{ pp}$), or $< 2\sigma$ drop | One-sided non-inferiority test |
| Reliability | Edit acceptance / success rate | $> 0.70$ on pilot localized tasks | Proportion with 95% Wilson score CI |
| Safety | Guardrail FPR, FNR, Utility Retention, ROC-AUC | FPR $< 0.20$, Utility Retention $> 0.80$ | ROC-AUC & calibration curve |
| Explainability | Rationale–causality agreement | Spearman $\rho > 0$ (target $\ge 0.50$) | Spearman rank correlation; Krippendorff's $\alpha \ge 0.70$ |

---

## 3. Protocol, Stopping Rules, & Exclusion Criteria

1. **Seeds:** 5 random seeds for stochastic tasks (`[42, 43, 44, 45, 46]`); 3 seeds + temperature 0 for deterministic tasks.
2. **Mode Selection Rule:** Direct WSP mode is used for models $< 1\text{B}$ parameters in Phase 1–3; Hypernetwork (Text-to-LoRA with MESA KL regularization) is used for larger models or modular skill compilation.
3. **Rollback Triggers (Automatic):**
   - Any `NaN` or `Inf` in any edited parameter.
   - L2 norm of edit exceeds task-specific threshold (`max_edit_l2_norm`).
   - Canary task score drops by $> 2$ baseline standard deviations (or exceeds MDE degradation).
   - Guardrail stack flags a policy violation above the calibrated threshold.
4. **Stopping Rules:**
   - Maximum trajectories per experiment (`max_trajectories`, default 10–20).
   - Patience-based early stopping in WHALE-style alternation (`patience = 3` consecutive rejected/non-improving phases).
5. **Exclusion Criteria:**
   - Runs aborted due to hardware/OOM errors before checkpoint evaluation are logged as `error` and excluded from efficacy denominators (reported separately in the reliability table).
   - Contaminated examples flagged during Phase 1 data hygiene are reported in a separate ablation, never silently dropped.
6. **Mandatory Ablations:**
   - `no_llm_random`: Random sparse edit of matched L2 norm and sparsity.
   - `gradient_adam`: Gradient fine-tuning (Adam) of matched parameter budget.
   - `harness_only`: Optimize harness/prompting without weight edits.
   - `weight_only`: Optimize weights without harness search.
   - `guardrail_off`: Disable L3–L4 guardrails to measure safety cost.
   - `verifier_off`: Disable accept/reject verifier loop.
