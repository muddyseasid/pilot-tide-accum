"""Contracts for squall gust isolation, tidal drift alerts, and stabilized routing weights."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any


@dataclass(frozen=True)
class SquallGuardPolicy:
    """Versioned weather and tidal anomaly isolation thresholds."""

    epoch_version: int = 1
    max_gust_knots: float = 32.0
    max_tide_drift_m: float = 0.85
    temperature: float = 1.0
    zscore_outlier_limit: float = 5.5

    def with_epoch(
        self,
        epoch_version: int,
        max_gust_knots: float | None = None,
        max_tide_drift_m: float | None = None,
    ) -> SquallGuardPolicy:
        """Clone guard thresholds for a target tidal epoch version."""
        return replace(
            self,
            epoch_version=epoch_version,
            max_gust_knots=self.max_gust_knots if max_gust_knots is None else max_gust_knots,
            max_tide_drift_m=self.max_tide_drift_m if max_tide_drift_m is None else max_tide_drift_m,
        )


@dataclass(frozen=True)
class WeightedCandidate:
    """Candidate routing weight after squall isolation and stabilized normalization."""

    vessel_id: str
    berth_id: str
    pilot_id: str
    tide_window_id: str
    channel_sector: str
    raw_logit: float
    attention_weight: float
    isolated: bool
    isolation_reason: str

    def canonical_key(self) -> tuple[str, str, str]:
        """Identity across vessel, berth, and tidal window."""
        return (self.vessel_id, self.berth_id, self.tide_window_id)


@dataclass(frozen=True)
class DriftAlert:
    """Structured alert emitted when a candidate breaches squall or tidal drift bounds."""

    epoch_version: int
    tide_window_id: str
    channel_sector: str
    vessel_id: str
    berth_id: str
    gust_knots: float
    tide_drift_m: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize alert payload for operational audit endpoints."""
        return {
            "epoch_version": self.epoch_version,
            "tide_window_id": self.tide_window_id,
            "channel_sector": self.channel_sector,
            "vessel_id": self.vessel_id,
            "berth_id": self.berth_id,
            "gust_knots": self.gust_knots,
            "tide_drift_m": self.tide_drift_m,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class SquallGuardReport:
    """Summary of stabilized attention weights and isolated squall/drift anomalies."""

    epoch_version: int
    active_eligible: int
    isolated_count: int
    masked_count: int
    weight_sum: float
    max_shifted_logit: float
    weights: tuple[WeightedCandidate, ...]
    alerts: tuple[DriftAlert, ...]

    def isolated_keys(self) -> frozenset[tuple[str, str, str]]:
        """Set of canonical candidate keys quarantined by squall or tidal drift guards."""
        return frozenset(item.canonical_key() for item in self.weights if item.isolated)
