"""Five-mode rerank equivalence verifier and O(N) streaming latency/memory benchmark."""

from pilot_tide_accum.tide_order_bench.api import TideOrderBenchmarker
from pilot_tide_accum.tide_order_bench.types import (
    BenchmarkMetrics,
    FiveWayParityReport,
    ParityModeResult,
    SyntheticBatchSpec,
)

__all__ = [
    "BenchmarkMetrics",
    "FiveWayParityReport",
    "ParityModeResult",
    "SyntheticBatchSpec",
    "TideOrderBenchmarker",
]
