"""Contracts for five-mode equivalence diagnostics and streaming memory benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SyntheticBatchSpec:
    """Parameters governing synthetic port pilotage roster generation."""

    active_count: int = 36
    closed_count: int = 4
    padding_count: int = 3
    future_count: int = 3
    squall_count: int = 3
    draft_baseline_offset: float = 100_000_000.0
    extreme_logit_magnitude: float = 650.0
    watermark_epoch_s: int = 1_760_000_000
    seed: int = 9919


@dataclass(frozen=True)
class ParityModeResult:
    """Measured outputs and deltas for one execution topology against full-batch reference."""

    mode: str
    active_count: int
    isolated_count: int
    max_stats_delta: float
    max_grad_delta: float
    max_weight_delta: float
    loss_delta: float
    order_exact_match: bool
    digest_exact_match: bool
    canonical_digest: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize parity mode diagnostics to JSON."""
        return {
            "mode": self.mode,
            "active_count": self.active_count,
            "isolated_count": self.isolated_count,
            "max_stats_delta": self.max_stats_delta,
            "max_grad_delta": self.max_grad_delta,
            "max_weight_delta": self.max_weight_delta,
            "loss_delta": self.loss_delta,
            "order_exact_match": self.order_exact_match,
            "digest_exact_match": self.digest_exact_match,
            "canonical_digest": self.canonical_digest,
        }


@dataclass(frozen=True)
class FiveWayParityReport:
    """Aggregate five-mode numerical parity report across single/micro/full/shuffled/sharded."""

    epoch_version: int
    tolerance: float
    passed: bool
    max_overall_delta: float
    reference_digest: str
    modes: tuple[ParityModeResult, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize full five-way report to JSON."""
        return {
            "epoch_version": self.epoch_version,
            "tolerance": self.tolerance,
            "passed": self.passed,
            "max_overall_delta": self.max_overall_delta,
            "reference_digest": self.reference_digest,
            "modes": [m.to_dict() for m in self.modes],
        }


@dataclass(frozen=True)
class BenchmarkMetrics:
    """Throughput, latency percentile, and tracemalloc peak memory metrics."""

    total_items: int
    batch_size: int
    batch_count: int
    elapsed_ms: float
    items_per_sec: float
    p50_batch_ms: float
    p95_batch_ms: float
    peak_memory_kb: float
    bytes_per_item: float
    final_step_index: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize streaming benchmark metrics to JSON."""
        return {
            "total_items": self.total_items,
            "batch_size": self.batch_size,
            "batch_count": self.batch_count,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "items_per_sec": round(self.items_per_sec, 2),
            "p50_batch_ms": round(self.p50_batch_ms, 3),
            "p95_batch_ms": round(self.p95_batch_ms, 3),
            "peak_memory_kb": round(self.peak_memory_kb, 2),
            "bytes_per_item": round(self.bytes_per_item, 2),
            "final_step_index": self.final_step_index,
        }
