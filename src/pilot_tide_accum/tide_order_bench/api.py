"""Five-mode rerank parity verifier and bounded-memory streaming benchmark runner."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Sequence

from pilot_tide_accum.berth_tide_ingest.api import BerthTideIngestor
from pilot_tide_accum.berth_tide_ingest.types import IngestPolicy, TideBerthCandidate
from pilot_tide_accum.channel_rank_merge.api import ChannelRankMerger
from pilot_tide_accum.channel_rank_merge.types import MergedRankResult
from pilot_tide_accum.draft_margin_norm.api import DraftMarginNormalizer
from pilot_tide_accum.draft_margin_norm.types import ChannelStats
from pilot_tide_accum.roster_weight_step.api import RosterWeightStepper
from pilot_tide_accum.roster_weight_step.types import FeatureWeights, WeightSchedule
from pilot_tide_accum.squall_shift_guard.api import SquallShiftGuard
from pilot_tide_accum.squall_shift_guard.types import SquallGuardPolicy
from pilot_tide_accum.tide_order_bench.types import (
    BenchmarkMetrics,
    FiveWayParityReport,
    ParityModeResult,
    SyntheticBatchSpec,
)

_SECTORS = ("NORTH_CH", "DEEP_BASIN", "EAST_FAIRWAY", "OUTER_ANCHOR")
_TIDE_WINDOWS = ("TW-AM-01", "TW-AM-02", "TW-PM-01", "TW-PM-02")


def _stats_delta(left: ChannelStats, right: ChannelStats) -> float:
    pairs = (
        (left.draft_margin, right.draft_margin),
        (left.current_velocity, right.current_velocity),
        (left.tug_readiness, right.tug_readiness),
        (left.pilot_recency, right.pilot_recency),
    )
    return max((max(abs(a.mean - b.mean), abs(a.variance - b.variance)) for a, b in pairs), default=0.0)


def _weights_delta(left: FeatureWeights, right: FeatureWeights) -> float:
    return max(abs(a - b) for a, b in zip(left.as_tuple(), right.as_tuple()))


def _percentile(sorted_values: Sequence[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    idx = min(len(sorted_values) - 1, max(0, int(math.ceil(pct * len(sorted_values))) - 1))
    return sorted_values[idx]


class TideOrderBenchmarker:
    """Executes deterministic five-mode parity suites and streaming memory benchmarks."""

    def __init__(self) -> None:
        self._ingestor = BerthTideIngestor()
        self._normalizer = DraftMarginNormalizer()
        self._guard = SquallShiftGuard()
        self._merger = ChannelRankMerger()

    def generate_synthetic_candidates(self, spec: SyntheticBatchSpec | None = None) -> list[TideBerthCandidate]:
        """Create realistic port pilotage rosters with offsets, masks, squalls, and watermarks."""
        cfg = spec or SyntheticBatchSpec()
        rng = random.Random(cfg.seed)
        items: list[TideBerthCandidate] = []

        for idx in range(cfg.active_count):
            sector = _SECTORS[idx % len(_SECTORS)]
            tw = _TIDE_WINDOWS[idx % len(_TIDE_WINDOWS)]
            is_squall = idx < cfg.squall_count
            base_logit = (
                cfg.extreme_logit_magnitude if idx == 0
                else (-cfg.extreme_logit_magnitude if idx == 1 else round(rng.uniform(-4.5, 4.5), 5))
            )
            items.append(
                TideBerthCandidate(
                    vessel_id=f"MV-PORT-{idx + 1:04d}", berth_id=f"B-{sector[:2]}-{(idx % 12) + 1:02d}",
                    pilot_id=f"PILOT-{(idx % 18) + 101:03d}", tide_window_id=tw, channel_sector=sector,
                    event_epoch_s=cfg.watermark_epoch_s - rng.randint(60, 7200),
                    draft_margin_m=cfg.draft_baseline_offset + round(rng.uniform(0.35, 3.85), 6),
                    current_velocity_kn=round(rng.uniform(0.4, 3.6), 5),
                    tug_readiness=round(rng.uniform(0.55, 1.0), 5),
                    pilot_recency_score=round(rng.uniform(0.2, 0.98), 5),
                    rank_label=round(rng.uniform(0.15, 0.95), 5), base_logit=base_logit,
                    gust_knots=round(rng.uniform(36.0, 44.0), 2) if is_squall else round(rng.uniform(6.0, 22.0), 2),
                    tide_drift_m=round(rng.uniform(0.95, 1.35), 3) if is_squall else round(rng.uniform(-0.35, 0.35), 3),
                )
            )

        for idx in range(cfg.closed_count):
            items.append(
                TideBerthCandidate(
                    vessel_id=f"MV-CLOSED-{idx + 1:03d}", berth_id=f"B-CL-{idx + 1:02d}", pilot_id=f"PILOT-9{idx:02d}",
                    tide_window_id=_TIDE_WINDOWS[idx % len(_TIDE_WINDOWS)], channel_sector=_SECTORS[idx % len(_SECTORS)],
                    event_epoch_s=cfg.watermark_epoch_s - 300, draft_margin_m=cfg.draft_baseline_offset + 50.0,
                    current_velocity_kn=9.5, tug_readiness=0.0, pilot_recency_score=0.0,
                    rank_label=0.0, base_logit=12.0, berth_closed=True,
                )
            )
        for _ in range(cfg.padding_count):
            items.append(
                TideBerthCandidate(
                    vessel_id="", berth_id="", pilot_id="", tide_window_id="TW-PAD", channel_sector="NORTH_CH",
                    event_epoch_s=cfg.watermark_epoch_s - 120, draft_margin_m=9999.0, current_velocity_kn=99.0,
                    tug_readiness=0.0, pilot_recency_score=0.0, rank_label=0.0, base_logit=999.0, is_padding=True,
                )
            )
        for idx in range(cfg.future_count):
            items.append(
                TideBerthCandidate(
                    vessel_id=f"MV-FUTURE-{idx + 1:03d}", berth_id=f"B-FU-{idx + 1:02d}", pilot_id=f"PILOT-8{idx:02d}",
                    tide_window_id="TW-FUTURE", channel_sector="DEEP_BASIN",
                    event_epoch_s=cfg.watermark_epoch_s + 600 + idx * 120,
                    draft_margin_m=cfg.draft_baseline_offset + 12.0, current_velocity_kn=4.5,
                    tug_readiness=0.9, pilot_recency_score=0.9, rank_label=1.0, base_logit=5.0,
                )
            )
        return items

    def _execute_topology(
        self,
        mode: str,
        partitions: Sequence[Sequence[TideBerthCandidate]],
        ingest_policy: IngestPolicy,
        squall_policy: SquallGuardPolicy,
        initial_weights: FeatureWeights,
        schedule: WeightSchedule,
    ) -> tuple[ChannelStats, MergedRankResult, FeatureWeights, int]:
        norm_parts = [self._ingestor.ingest(f"{mode}-p{i}", p, policy=ingest_policy) for i, p in enumerate(partitions)]
        merged_stats = self._normalizer.merge_stats(
            self._normalizer.collect_stats(b.records, epoch_version=ingest_policy.epoch_version) for b in norm_parts
        )
        scaled_parts = [(b.batch_id, self._normalizer.transform(b.records, merged_stats)) for b in norm_parts]
        all_scaled = [row for _, rows in scaled_parts for row in rows]
        squall_report = self._guard.evaluate(all_scaled, policy=squall_policy)
        isolated_keys = squall_report.isolated_keys()

        shard_summaries = [
            self._merger.summarize_shard(
                pid, rows, weights=initial_weights.as_tuple(),
                epoch_version=ingest_policy.epoch_version, isolated_keys=isolated_keys,
            )
            for pid, rows in scaled_parts
        ]
        merged_rank = self._merger.merge_shards(shard_summaries)
        stepper = RosterWeightStepper(initial_weights=initial_weights, schedule=schedule)
        for shard in shard_summaries:
            stepper.accumulate(self._merger.merge_shards([shard]).gradient_accum)
        step_result = stepper.apply_step(schedule=schedule)
        return merged_stats, merged_rank, step_result.updated_weights, squall_report.isolated_count

    def run_five_way_parity(
        self,
        raw_candidates: Sequence[TideBerthCandidate],
        ingest_policy: IngestPolicy | None = None,
        squall_policy: SquallGuardPolicy | None = None,
        initial_weights: FeatureWeights | None = None,
        schedule: WeightSchedule | None = None,
        micro_batch_size: int = 5,
        tolerance: float = 1e-12,
        shuffle_seed: int = 2026,
    ) -> FiveWayParityReport:
        """Verify equivalence across single, micro, full, shuffled, and sharded topologies."""
        i_pol = ingest_policy or IngestPolicy(epoch_version=1, watermark_epoch_s=1_760_000_000)
        s_pol = squall_policy or SquallGuardPolicy(epoch_version=i_pol.epoch_version)
        weights = initial_weights or FeatureWeights(epoch_version=i_pol.epoch_version)
        sched = schedule or WeightSchedule()

        raw_list = list(raw_candidates)
        shuffled = list(raw_list)
        random.Random(shuffle_seed).shuffle(shuffled)
        by_sector: dict[str, list[TideBerthCandidate]] = {}
        for item in raw_list:
            by_sector.setdefault(item.channel_sector, []).append(item)

        step = max(1, micro_batch_size)
        topologies: dict[str, list[list[TideBerthCandidate]]] = {
            "full_batch": [raw_list],
            "single": [[item] for item in raw_list],
            "micro_batch": [raw_list[i : i + step] for i in range(0, len(raw_list), step)],
            "shuffled": [shuffled],
            "sharded": [by_sector[sec] for sec in sorted(by_sector)],
        }
        ref_stats, ref_rank, ref_w, ref_iso = self._execute_topology(
            "full_batch", topologies["full_batch"], i_pol, s_pol, weights, sched
        )

        mode_results: list[ParityModeResult] = []
        max_overall = 0.0
        for name, parts in topologies.items():
            stats, rank_res, upd_w, iso_cnt = (
                (ref_stats, ref_rank, ref_w, ref_iso) if name == "full_batch"
                else self._execute_topology(name, parts, i_pol, s_pol, weights, sched)
            )
            p_delta = self._merger.parity_delta(ref_rank, rank_res)
            s_delta = _stats_delta(ref_stats, stats)
            w_delta = _weights_delta(ref_w, upd_w)
            max_overall = max(max_overall, s_delta, p_delta["max_grad_delta"], p_delta["loss_delta"], w_delta)
            mode_results.append(
                ParityModeResult(
                    name, rank_res.gradient_accum.active_count, iso_cnt, s_delta,
                    p_delta["max_grad_delta"], w_delta, p_delta["loss_delta"],
                    p_delta["order_exact_match"], p_delta["digest_exact_match"], rank_res.canonical_digest,
                )
            )
        passed = max_overall <= tolerance and all(m.order_exact_match and m.digest_exact_match for m in mode_results)
        return FiveWayParityReport(i_pol.epoch_version, tolerance, passed, max_overall, ref_rank.canonical_digest, tuple(mode_results))

    def run_streaming_benchmark(self, total_items: int = 400, batch_size: int = 40, seed: int = 9919) -> BenchmarkMetrics:
        """Stream fixed-size micro-batches with bounded memory and record O(N) performance."""
        target = max(1, total_items)
        chunk = max(1, min(batch_size, target))
        batches = math.ceil(target / chunk)
        i_pol = IngestPolicy(epoch_version=1, watermark_epoch_s=1_760_000_000)
        s_pol = SquallGuardPolicy(epoch_version=1)
        stepper = RosterWeightStepper(initial_weights=FeatureWeights(epoch_version=1))
        latencies: list[float] = []

        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        tracemalloc.reset_peak()

        t_start = time.perf_counter()
        processed = 0
        for b_idx in range(batches):
            cur_n = min(chunk, target - processed)
            t0 = time.perf_counter()
            raw = self.generate_synthetic_candidates(
                SyntheticBatchSpec(
                    active_count=cur_n, closed_count=int(cur_n >= 4), padding_count=int(cur_n >= 4),
                    future_count=int(cur_n >= 4), squall_count=int(cur_n >= 8), seed=seed + b_idx,
                )
            )
            norm_b = self._ingestor.ingest(f"bench-{b_idx}", raw, policy=i_pol)
            report = self._normalizer.normalize_batch(norm_b)
            squall = self._guard.evaluate(report.rows, policy=s_pol)
            shard = self._merger.summarize_shard(
                f"bench-{b_idx}", report.rows, weights=stepper.weights.as_tuple(),
                epoch_version=1, isolated_keys=squall.isolated_keys(),
            )
            stepper.step_single(self._merger.merge_shards([shard]).gradient_accum, squall_report=squall)
            latencies.append((time.perf_counter() - t0) * 1000.0)
            processed += cur_n

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()

        sorted_lat = sorted(latencies)
        return BenchmarkMetrics(
            total_items=processed, batch_size=chunk, batch_count=batches, elapsed_ms=elapsed_ms,
            items_per_sec=processed / max(elapsed_ms / 1000.0, 1e-6),
            p50_batch_ms=_percentile(sorted_lat, 0.50), p95_batch_ms=_percentile(sorted_lat, 0.95),
            peak_memory_kb=peak_bytes / 1024.0, bytes_per_item=peak_bytes / max(processed, 1),
            final_step_index=stepper.weights.step_index,
        )
