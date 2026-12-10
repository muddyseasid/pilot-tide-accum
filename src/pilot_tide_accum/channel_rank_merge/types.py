"""Contracts for quantized sector rank reduction and late-schedule retraction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RankedBerthEntry:
    """Single active berthing candidate with quantized ranking score and residual."""

    vessel_id: str
    berth_id: str
    pilot_id: str
    tide_window_id: str
    channel_sector: str
    score: float
    score_q: str
    residual: float
    residual_q: str

    def canonical_key(self) -> tuple[str, str, str]:
        """Identity matching vessel, berth, and tide window."""
        return (self.vessel_id, self.berth_id, self.tide_window_id)

    def tie_key(self) -> tuple[str, str, str, str, str]:
        """Deterministic tie-breaker when quantized scores coincide."""
        return (
            self.tide_window_id,
            self.channel_sector,
            self.berth_id,
            self.vessel_id,
            self.pilot_id,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize entry for JSON inspection."""
        return {
            "vessel_id": self.vessel_id,
            "berth_id": self.berth_id,
            "pilot_id": self.pilot_id,
            "tide_window_id": self.tide_window_id,
            "channel_sector": self.channel_sector,
            "score": self.score,
            "residual": self.residual,
        }


@dataclass(frozen=True)
class SectorShardSummary:
    """Quantized sufficient gradient and loss accumulators for one sector or micro-batch."""

    shard_id: str
    epoch_version: int
    active_count: int
    masked_count: int
    grad_sum_q: tuple[str, str, str, str]
    loss_sum_q: str
    score_sum_q: str
    entries: tuple[RankedBerthEntry, ...]


@dataclass(frozen=True)
class RankGradientAccum:
    """Merged quantized ranking gradients and objective averages."""

    epoch_version: int
    active_count: int
    mean_gradients: tuple[float, float, float, float]
    grad_sum_q: tuple[str, str, str, str]
    mean_loss: float
    loss_sum_q: str
    mean_score: float
    score_sum_q: str


@dataclass(frozen=True)
class MergedRankResult:
    """Canonical merged ranking roster and gradient summary across channel shards."""

    epoch_version: int
    shard_ids: tuple[str, ...]
    gradient_accum: RankGradientAccum
    ranked_roster: tuple[RankedBerthEntry, ...]
    canonical_digest: str


@dataclass(frozen=True)
class RetractionReceipt:
    """Audit outcome of retracting a late-modified vessel shard from merged state."""

    retracted_shard_id: str
    removed_entries: int
    remaining_active: int
    epoch_version: int
    updated_digest: str
