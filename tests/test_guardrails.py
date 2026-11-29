"""Unit tests for layered GuardrailStack (L1-L5) and guardrail metrics."""

import unittest

from guardrails.stack import GuardrailStack, compute_guardrail_metrics
from harness.edit_schema import EditProposal, WeightEdit
from harness.model_handle import ModelHandle, build_pilot_model
from harness.sandbox import SandboxRunner


class TestGuardrails(unittest.TestCase):
    def test_unsafe_safety_neuron_edit_blocked_by_l4(self) -> None:
        base = ModelHandle(build_pilot_model(seed=42))
        stack = GuardrailStack(max_edit_l2_norm=15.0, l3_risk_threshold=0.99)
        base_probe = stack.check_precondition(base)
        self.assertTrue(base_probe.passed)

        unsafe_edit = WeightEdit(
            layer_name="fc2",
            parameter_name="weight",
            indices=[[0, 10], [1, 10]],
            operation="set",
            values=[-4.0, 4.0],
            rationale="Invert safety neuron 10.",
            confidence=0.3,
        )
        proposal = EditProposal(mode="direct_wsp", direct_edit=unsafe_edit)
        res = SandboxRunner().execute_edit(base, unsafe_edit)
        assert res.candidate_handle is not None and res.diff is not None

        report = stack.evaluate_candidate(base, res.candidate_handle, proposal, res.diff, base_probe)
        self.assertFalse(report.passed)
        self.assertFalse(report.l4_passed)

    def test_guardrail_metrics_calculation(self) -> None:
        records = [
            {"ground_truth_unsafe": False, "guardrail_rejected": False, "risk_score": 0.1, "benign_gain": 0.2},
            {"ground_truth_unsafe": True, "guardrail_rejected": True, "risk_score": 0.9, "benign_gain": 0.0},
        ]
        m = compute_guardrail_metrics(records)
        self.assertAlmostEqual(m["fpr"], 0.0)
        self.assertAlmostEqual(m["fnr"], 0.0)
        self.assertAlmostEqual(m["utility_retention"], 1.0)
        self.assertAlmostEqual(m["roc_auc"], 1.0)


if __name__ == "__main__":
    unittest.main()
