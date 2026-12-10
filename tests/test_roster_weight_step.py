"""Dedicated unit tests for roster_weight_step micro-batch accumulation and epoch isolation."""

from __future__ import annotations

from decimal import Decimal
import unittest

from pilot_tide_accum.channel_rank_merge.types import RankGradientAccum
from pilot_tide_accum.roster_weight_step import (
    FeatureWeights,
    RosterWeightStepper,
    WeightSchedule,
)


def _make_accum(
    grads: tuple[str, str, str, str],
    active_count: int,
    epoch_version: int = 1,
) -> RankGradientAccum:
    denom = max(1, active_count)
    mean_g = tuple(float(Decimal(g) / Decimal(denom)) for g in grads)
    return RankGradientAccum(
        epoch_version=epoch_version,
        active_count=active_count,
        mean_gradients=(mean_g[0], mean_g[1], mean_g[2], mean_g[3]),
        grad_sum_q=grads,
        mean_loss=0.1,
        loss_sum_q="0.1",
        mean_score=0.5,
        score_sum_q="0.5",
    )


class TestRosterWeightStep(unittest.TestCase):
    """Verifies micro-batch == full-batch step parity, norm clipping, LR decay, and epoch purge."""

    def test_micro_batch_accumulation_matches_full_batch_weight_step_exactly(self) -> None:
        sched = WeightSchedule(base_lr=0.05, decay_rate=0.95, weight_decay=1e-4, max_grad_norm=3.0)
        init = FeatureWeights(epoch_version=1)

        s_full = RosterWeightStepper(initial_weights=init, schedule=sched)
        full_acc = _make_accum(("1.2", "-0.6", "0.9", "0.3"), active_count=6, epoch_version=1)
        res_full = s_full.step_single(full_acc)

        s_micro = RosterWeightStepper(initial_weights=init, schedule=sched)
        s_micro.accumulate(_make_accum(("0.4", "-0.2", "0.3", "0.1"), active_count=2, epoch_version=1))
        s_micro.accumulate(_make_accum(("0.8", "-0.4", "0.6", "0.2"), active_count=4, epoch_version=1))
        res_micro = s_micro.apply_step()

        self.assertEqual(res_full.updated_weights.as_tuple(), res_micro.updated_weights.as_tuple())
        self.assertEqual(res_micro.diagnostics.micro_batches_folded, 2)
        self.assertEqual(res_micro.diagnostics.active_samples, 6)

    def test_gradient_norm_clipping_enforces_bound(self) -> None:
        sched = WeightSchedule(base_lr=0.1, max_grad_norm=1.0, weight_decay=0.0)
        stepper = RosterWeightStepper(initial_weights=FeatureWeights(epoch_version=1), schedule=sched)
        huge = _make_accum(("30.0", "40.0", "0.0", "0.0"), active_count=1, epoch_version=1)
        result = stepper.step_single(huge)
        self.assertTrue(result.diagnostics.was_clipped)
        self.assertAlmostEqual(result.diagnostics.raw_grad_norm, 50.0, places=6)
        self.assertAlmostEqual(result.diagnostics.clipped_grad_norm, 1.0, places=6)
        self.assertAlmostEqual(result.updated_weights.draft_margin, 0.45 - 0.1 * 0.6, places=6)
        self.assertAlmostEqual(result.updated_weights.current_velocity, -0.25 - 0.1 * 0.8, places=6)

    def test_learning_rate_decay_decreases_monotonically_with_floor(self) -> None:
        sched = WeightSchedule(base_lr=0.1, decay_rate=0.5, min_lr=0.02)
        self.assertAlmostEqual(sched.effective_lr(0), 0.1)
        self.assertAlmostEqual(sched.effective_lr(1), 0.05)
        self.assertAlmostEqual(sched.effective_lr(2), 0.025)
        self.assertAlmostEqual(sched.effective_lr(10), 0.02)

    def test_stale_epoch_gradient_rejected_on_accumulate(self) -> None:
        stepper = RosterWeightStepper(initial_weights=FeatureWeights(epoch_version=2))
        stale = _make_accum(("0.1", "0.1", "0.1", "0.1"), active_count=2, epoch_version=1)
        with self.assertRaises(ValueError):
            stepper.accumulate(stale)

    def test_switch_epoch_purges_uncommitted_stale_buffer(self) -> None:
        stepper = RosterWeightStepper(initial_weights=FeatureWeights(epoch_version=1))
        stepper.accumulate(_make_accum(("1.5", "-0.5", "0.5", "0.2"), active_count=5, epoch_version=1))
        self.assertEqual(stepper.buffer.active_count, 5)
        purged = stepper.switch_epoch(2)
        self.assertEqual(purged, 5)
        self.assertEqual(stepper.buffer.active_count, 0)
        self.assertEqual(stepper.weights.epoch_version, 2)
        self.assertEqual(stepper.weights.step_index, 0)

    def test_zero_active_samples_step_is_noop_without_nan(self) -> None:
        stepper = RosterWeightStepper(initial_weights=FeatureWeights(epoch_version=1))
        empty = _make_accum(("0.0", "0.0", "0.0", "0.0"), active_count=0, epoch_version=1)
        res = stepper.step_single(empty)
        self.assertEqual(res.previous_weights, res.updated_weights)
        self.assertEqual(res.diagnostics.active_samples, 0)
        self.assertFalse(res.diagnostics.was_clipped)

    def test_feature_weights_serialization_roundtrip(self) -> None:
        orig = FeatureWeights(
            epoch_version=4,
            step_index=7,
            draft_margin=0.51,
            current_velocity=-0.31,
            tug_readiness=0.22,
            pilot_recency=0.14,
        )
        restored = FeatureWeights.from_dict(orig.to_dict())
        self.assertEqual(orig, restored)


if __name__ == "__main__":
    unittest.main()
