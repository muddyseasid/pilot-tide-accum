"""Typed records and policy definitions for tidal berth roster ingestion."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from typing import Any, Mapping


class CandidateStatus(str, Enum):
    """Lifecycle disposition of a berthing roster candidate after ingestion."""

    ACTIVE = "active"
    CLOSED_CHANNEL = "closed_channel"
    EMPTY_BERTH = "empty_berth"
    SENTINEL_DRAFT = "sentinel_draft"
    FUTURE_WATERMARK = "future_watermark"
    DUPLICATE_KEY = "duplicate_key"


@dataclass(frozen=True)
class IngestPolicy:
    """Versioned admission rules applied when normalizing incoming roster batches."""

    epoch_version: int = 1
    watermark_epoch_s: int = 1_800_000_000
    sentinel_floor_m: float = -900.0
    closed_sectors: frozenset[str] = frozenset()
    max_batch_size: int = 8192

    def with_epoch(self, epoch_version: int, watermark_epoch_s: int | None = None) -> IngestPolicy:
        """Return a policy copy bound to a new tidal rule epoch."""
        return replace(
            self,
            epoch_version=epoch_version,
            watermark_epoch_s=self.watermark_epoch_s if watermark_epoch_s is None else watermark_epoch_s,
        )


@dataclass(frozen=True)
class TideBerthCandidate:
    """Canonical representation of one vessel-pilot-berth tidal window candidate."""

    vessel_id: str
    berth_id: str
    pilot_id: str
    tide_window_id: str
    channel_sector: str
    event_epoch_s: int
    draft_margin_m: float
    current_velocity_kn: float
    tug_readiness: float
    pilot_recency_score: float
    rank_label: float
    base_logit: float
    gust_knots: float = 0.0
    tide_drift_m: float = 0.0
    berth_closed: bool = False
    is_padding: bool = False
    active_mask: bool = True
    mask_weight: float = 1.0
    status: CandidateStatus = CandidateStatus.ACTIVE

    def canonical_key(self) -> tuple[str, str, str]:
        """Deduplication identity across vessel, berth, and tide window."""
        return (self.vessel_id, self.berth_id, self.tide_window_id)

    def sort_key(self) -> tuple[str, str, str, str, str]:
        """Order-independent canonical sort tuple."""
        return (
            self.tide_window_id,
            self.channel_sector,
            self.berth_id,
            self.vessel_id,
            self.pilot_id,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize candidate fields for JSON transport and audit digests."""
        return {
            "vessel_id": self.vessel_id,
            "berth_id": self.berth_id,
            "pilot_id": self.pilot_id,
            "tide_window_id": self.tide_window_id,
            "channel_sector": self.channel_sector,
            "event_epoch_s": self.event_epoch_s,
            "draft_margin_m": self.draft_margin_m,
            "current_velocity_kn": self.current_velocity_kn,
            "tug_readiness": self.tug_readiness,
            "pilot_recency_score": self.pilot_recency_score,
            "rank_label": self.rank_label,
            "base_logit": self.base_logit,
            "gust_knots": self.gust_knots,
            "tide_drift_m": self.tide_drift_m,
            "berth_closed": self.berth_closed,
            "is_padding": self.is_padding,
            "active_mask": self.active_mask,
            "mask_weight": self.mask_weight,
            "status": self.status.value,
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> TideBerthCandidate:
        """Construct a candidate from an untrusted dictionary payload."""
        status_raw = raw.get("status", CandidateStatus.ACTIVE.value)
        status = status_raw if isinstance(status_raw, CandidateStatus) else CandidateStatus(str(status_raw))
        return cls(
            vessel_id=str(raw.get("vessel_id", "")).strip(),
            berth_id=str(raw.get("berth_id", "")).strip(),
            pilot_id=str(raw.get("pilot_id", "")).strip(),
            tide_window_id=str(raw.get("tide_window_id", "")).strip(),
            channel_sector=str(raw.get("channel_sector", "MAIN")).strip() or "MAIN",
            event_epoch_s=int(raw.get("event_epoch_s", 0)),
            draft_margin_m=float(raw.get("draft_margin_m", 0.0)),
            current_velocity_kn=float(raw.get("current_velocity_kn", 0.0)),
            tug_readiness=float(raw.get("tug_readiness", 0.0)),
            pilot_recency_score=float(raw.get("pilot_recency_score", 0.0)),
            rank_label=float(raw.get("rank_label", 0.0)),
            base_logit=float(raw.get("base_logit", 0.0)),
            gust_knots=float(raw.get("gust_knots", 0.0)),
            tide_drift_m=float(raw.get("tide_drift_m", 0.0)),
            berth_closed=bool(raw.get("berth_closed", False)),
            is_padding=bool(raw.get("is_padding", False)),
            active_mask=bool(raw.get("active_mask", True)),
            mask_weight=float(raw.get("mask_weight", 1.0)),
            status=status,
        )


@dataclass(frozen=True)
class IngestAudit:
    """Summary counters produced while normalizing a tidal berth batch."""

    epoch_version: int
    watermark_epoch_s: int
    total_received: int
    active_count: int
    masked_closed: int
    masked_padding: int
    masked_sentinel: int
    fenced_future: int
    deduplicated: int
    canonical_digest: str


@dataclass(frozen=True)
class NormalizedRosterBatch:
    """Causally filtered, masked, and canonically ordered batch ready for scaling."""

    batch_id: str
    epoch_version: int
    records: tuple[TideBerthCandidate, ...]
    audit: IngestAudit
    sectors: tuple[str, ...]
