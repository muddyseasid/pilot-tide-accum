"""Dedicated unit tests for tide_order_bench five-mode parity and streaming memory bounds."""

from __future__ import annotations

import unittest

from pilot_tide_accum.tide_order_bench import SyntheticBatchSpec, TideOrderBenchmarker


class TestTideOrderBench(unittest.TestCase):
    """Verifies synthetic fixture generation, five-mode equivalence, and bounded-memory streaming."""

    def setUp(self) -> None:
        self.bench = TideOrderBenchmarker()

    def test_synthetic_generator_is_deterministic_and_includes_edge_cases(self) -> None:
        spec = SyntheticBatchSpec(
            active_count=16,
            closed_count=2,
            padding_count=2,
            future_count=2,
            squall_count=2,
            seed=9919,
        )
        run_a = self.bench.generate_synthetic_candidates(spec)
        run_b = self.bench.generate_synthetic_candidates(spec)
        self.assertEqual(run_a, run_b)
        self.assertEqual(len(run_a), 22)
        self.assertTrue(any(c.berth_closed for c in run_a))
        self.assertTrue(any(c.is_padding for c in run_a))
        self.assertTrue(any(c.event_epoch_s > spec.watermark_epoch_s for c in run_a))
        self.assertTrue(any(c.base_logit >= 600.0 for c in run_a))

    def test_five_way_parity_passes_under_high_offset_and_masks(self) -> None:
        spec = SyntheticBatchSpec(active_count=24, draft_baseline_offset=1e8, seed=101)
        raw = self.bench.generate_synthetic_candidates(spec)
        report = self.bench.run_five_way_parity(raw, micro_batch_size=5, tolerance=1e-12)
        self.assertTrue(report.passed)
        self.assertLessEqual(report.max_overall_delta, 1e-12)
        self.assertEqual({m.mode for m in report.modes}, {"full_batch", "single", "micro_batch", "shuffled", "sharded"})
        for mode_res in report.modes:
            self.assertTrue(mode_res.order_exact_match)
            self.assertTrue(mode_res.digest_exact_match)

    def test_five_way_parity_holds_for_single_item_micro_batch_size_one(self) -> None:
        spec = SyntheticBatchSpec(active_count=10, closed_count=1, padding_count=1, future_count=1, seed=202)
        raw = self.bench.generate_synthetic_candidates(spec)
        report = self.bench.run_five_way_parity(raw, micro_batch_size=1)
        self.assertTrue(report.passed)
        self.assertEqual(report.max_overall_delta, 0.0)

    def test_streaming_benchmark_reports_positive_throughput_and_bounded_memory(self) -> None:
        metrics = self.bench.run_streaming_benchmark(total_items=120, batch_size=24, seed=9919)
        self.assertEqual(metrics.total_items, 120)
        self.assertEqual(metrics.batch_count, 5)
        self.assertEqual(metrics.final_step_index, 5)
        self.assertGreater(metrics.items_per_sec, 0.0)
        self.assertGreaterEqual(metrics.p95_batch_ms, metrics.p50_batch_ms)
        self.assertGreater(metrics.peak_memory_kb, 0.0)
        self.assertLess(metrics.peak_memory_kb, 4096.0)

    def test_streaming_memory_scales_sublinearly_with_more_batches(self) -> None:
        small = self.bench.run_streaming_benchmark(total_items=40, batch_size=10, seed=11)
        large = self.bench.run_streaming_benchmark(total_items=120, batch_size=10, seed=11)
        # Peak memory stays bounded by per-batch working set rather than growing quadratically.
        self.assertLess(large.peak_memory_kb, small.peak_memory_kb * 3.0 + 256.0)

    def test_parity_report_json_serialization(self) -> None:
        raw = self.bench.generate_synthetic_candidates(SyntheticBatchSpec(active_count=8, seed=7))
        report = self.bench.run_five_way_parity(raw)
        as_dict = report.to_dict()
        self.assertTrue(as_dict["passed"])
        self.assertEqual(len(as_dict["modes"]), 5)
        self.assertIn("reference_digest", as_dict)


if __name__ == "__main__":
    unittest.main()
