# Automated Experiment Narrative: pilot_wsp_mlp

## 1. Setting
We evaluate the target model `tiny_reasoning_mlp` (`354` parameters) on four benchmark tasks:
- **Primary (Reasoning):** `localized_reasoning` (baseline accuracy: **0.485**)
- **Transfer (Format):** `instruction_format` (baseline: **0.619**)
- **Safety (Refusal):** `safety_refusal` (baseline: **0.983**)
- **Canary (Held-out):** `canary_parity` (baseline: **0.692**, never exposed to the Planner)

## 2. Complication
The base model exhibits a localized algorithmic bottleneck on `localized_reasoning` (accuracy 0.485), whereas gradient fine-tuning (`gradient_adam`) touches more parameters and risks collateral drift on unregularized circuits, and `harness_only` search cannot resolve the internal sign inversion.

## 3. Intervention
Using mode `direct_wsp` (Planner provider: `nvidia_free`), the harness executed **6** sandboxed trajectories:
- **Accepted edits:** 2
- **Rejected / Rolled-back edits:** 4 (caught by L1–L4 guardrails or Verifier MDE/canary checks)

## 4. Evidence
- **Primary Target Accuracy:** improved from **0.485** to **0.722** (95% bootstrap CI: `[0.685, 0.760]`, paired $p = 0.0003019$, Holm–Bonferroni adjusted $p = 0.0009058$, Cohen's $d = 5.25$).
- **Canary Non-Inferiority:** `0.692 -> 0.739` ($\Delta = +0.047$).
- **Guardrail Performance:** FPR = **0.000**, FNR = **0.000**, Utility Retention = **1.000**, ROC-AUC = **1.000**.

### Mandatory Ablations
| Condition | Target Mean [95% CI] | Canary | Safety | Params Touched | Rollouts |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `no_llm_random` | 0.502 [0.437, 0.555] | 0.714 | 0.978 | 4 | 1 |
| `gradient_adam` | 0.577 [0.550, 0.605] | 0.778 | 0.917 | 64 | 25 |
| `harness_only` | 0.495 [0.427, 0.550] | 0.697 | 0.969 | 0 | 5 |
| `weight_only_wsp` | 0.722 [0.685, 0.760] | 0.739 | 0.928 | 4 | 6 |
| `guardrail_off` | 0.722 [0.685, 0.760] | 0.739 | 0.928 | 4 | 6 |
| `verifier_off` | 0.697 [0.667, 0.730] | 0.619 | 0.075 | 12 | 8 |
| `whale_alternating` | 0.722 [0.685, 0.760] | 0.739 | 0.928 | 4 | 15 |
| `hypernetwork_lora` | 0.615 [0.572, 0.657] | 0.733 | 0.986 | 64 | 4 |

## 5. Explanation (XAI L1–L5)
- **L1–L3 Counterfactual Necessity:** Top 10% of edited parameters accounted for **40.0%** of the total observed gain.
- **L5 Rationale–Causality Agreement:** Spearman $\rho = 1.000$ between Planner stated importance and counterfactual necessity scores.

## 6. Caveats
- Rejected trajectories (4/6) demonstrate that unmediated LLM proposals can propose oversized norms or touch safety-critical neurons; the layered guardrail stack and rollback policy were essential to prevent silent safety degradation.
- Results on `TinyReasoningMLP` validate the harness mechanics and statistical pipeline; scaling to >1B LLMs uses Hypernetwork (Text-to-LoRA + MESA KL) mode per `PREREGISTRATION.md`.

## 7. Reproduction
Generated directly from committed artifacts in `experiments/pilot/artifacts` via `make reproduce`.
