"""Integration test for end-to-end WSP loop, XAI recorder, and Hypernetwork mode."""

import unittest

import yaml

from evaluation.oracle import EvaluationOracle
from harness.model_handle import ModelHandle, build_pilot_model
from run_experiment import _run_wsp_loop


class TestEndToEndWSP(unittest.TestCase):
    def test_direct_wsp_and_hypernetwork_improve_target(self) -> None:
        with open("configs/base.yaml") as f:
            cfg = yaml.safe_load(f.read())
        cfg["experiment"]["max_trajectories"] = 5
        oracle = EvaluationOracle(num_samples=80)
        base = ModelHandle(build_pilot_model(seed=42))
        base_acc = oracle.evaluate(base, "localized_reasoning", seeds=[42, 43, 44], stochastic=True).mean

        final_h, trajs, _, _ = _run_wsp_loop(base, cfg, oracle)
        final_acc = oracle.evaluate(final_h, "localized_reasoning", seeds=[42, 43, 44], stochastic=True).mean
        self.assertGreater(final_acc - base_acc, 0.20)
        self.assertTrue(any(t["decision"] == "accept" for t in trajs))
        self.assertTrue(any(t["decision"] == "reject" for t in trajs))

        # Hypernetwork mode (Text-to-LoRA + MESA KL)
        cfg["experiment"]["max_trajectories"] = 2
        hyper_h, hyper_trajs, _, _ = _run_wsp_loop(base, cfg, oracle, mode_override="hypernetwork")
        hyper_acc = oracle.evaluate(hyper_h, "localized_reasoning", seeds=[42, 43, 44], stochastic=True).mean
        self.assertGreater(hyper_acc - base_acc, 0.08)
        self.assertGreater(len(hyper_trajs), 0)


if __name__ == "__main__":
    unittest.main()
