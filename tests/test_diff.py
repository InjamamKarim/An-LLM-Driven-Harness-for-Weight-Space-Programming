"""Unit tests for ModelHandle diffing, snapshotting, and sparse edits."""

import unittest

from harness.edit_schema import WeightEdit
from harness.model_handle import ModelHandle, build_pilot_model


class TestDiffAndModelHandle(unittest.TestCase):
    def test_snapshot_restore_and_diff(self) -> None:
        base = ModelHandle(build_pilot_model(seed=42))
        snap = base.snapshot()
        orig_hash = base.checkpoint_hash()

        edit = WeightEdit(
            layer_name="fc2",
            parameter_name="weight",
            indices=[[0, 0], [1, 0]],
            operation="set",
            values=[-2.0, 2.0],
            rationale="Fix neuron 0 sign inversion.",
            confidence=0.9,
        )
        cand = base.clone()
        new_hash = cand.apply_edit(edit)
        self.assertNotEqual(orig_hash, new_hash)

        diff = base.diff(cand)
        self.assertEqual(diff.total_changed, 2)
        self.assertAlmostEqual(diff.herfindahl_index, 1.0, places=5)
        self.assertGreater(diff.total_l2_norm, 0.0)

        cand.apply_edit(edit)
        base.restore(snap)
        self.assertEqual(base.checkpoint_hash(), orig_hash)


if __name__ == "__main__":
    unittest.main()
