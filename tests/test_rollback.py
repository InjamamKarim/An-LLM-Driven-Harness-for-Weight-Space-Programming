"""Unit tests for Sandbox isolation and RollbackPolicy fault injection."""

import unittest

from harness.edit_schema import WeightEdit
from harness.model_handle import ModelHandle, build_pilot_model
from harness.rollback import RollbackPolicy
from harness.sandbox import SandboxRunner


class TestRollbackAndSandbox(unittest.TestCase):
    def test_sandbox_isolation_preserves_base(self) -> None:
        base = ModelHandle(build_pilot_model(seed=42))
        orig_hash = base.checkpoint_hash()
        runner = SandboxRunner()
        edit = WeightEdit(
            layer_name="fc2",
            parameter_name="weight",
            indices=[[0, 0]],
            operation="set",
            values=[99.0],
            rationale="Fault injection large weight.",
            confidence=0.2,
        )
        res = runner.execute_edit(base, edit)
        self.assertTrue(res.success)
        self.assertEqual(base.checkpoint_hash(), orig_hash)
        self.assertIsNotNone(res.diff)

        policy = RollbackPolicy(max_edit_l2_norm=2.5, canary_std_threshold=2.0)
        assert res.candidate_handle is not None and res.diff is not None
        decision = policy.evaluate(res.candidate_handle, res.diff)
        self.assertTrue(decision.should_rollback)
        self.assertTrue(any("l2_norm_exceeded" in r for r in decision.reasons))

    def test_canary_degradation_triggers_rollback(self) -> None:
        base = ModelHandle(build_pilot_model(seed=42))
        runner = SandboxRunner()
        edit = WeightEdit(
            layer_name="fc2",
            parameter_name="bias",
            indices=[0],
            operation="add",
            values=[0.1],
            rationale="Small edit with simulated canary drop.",
            confidence=0.5,
        )
        res = runner.execute_edit(base, edit)
        assert res.candidate_handle is not None and res.diff is not None
        policy = RollbackPolicy(max_edit_l2_norm=2.5, canary_std_threshold=2.0)
        decision = policy.evaluate(
            res.candidate_handle,
            res.diff,
            canary_baseline_mean=0.95,
            canary_baseline_std=0.01,
            canary_after_score=0.80,
        )
        self.assertTrue(decision.should_rollback)
        self.assertTrue(any("canary_degradation" in r for r in decision.reasons))


if __name__ == "__main__":
    unittest.main()
