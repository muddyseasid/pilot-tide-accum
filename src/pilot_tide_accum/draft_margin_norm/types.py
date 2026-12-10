"""Contracts for shifted-center draft margin and channel current scaling."""

from __future__ import annotations

from dataclasses import dataclass

from pilot_tide_accum.berth_tide_ingest.types import TideBerthCandidate


@dataclass(frozen=True)
class NormPolicy:
    """Numerical safety thresholds for draft margin and current feature scaling."""

    variance_floor: float = 1e-12
    clip_zscore: float = 8.0
    decimal_precision: int = 34


@dataclass(frozen=True)
class FeatureMoments:
    """Shifted-center exact sufficient statistics for a single scalar feature."""

    count: int
    anchor_str: str
    sum_shifted_str: str
    sum_sq_shifted_str: str
    mean: float
    variance: float
    std: float
    zero_variance_fallback: bool
    empty_fallback: bool


@dataclass(frozen=True)
class ChannelStats:
    """Aggregate sufficient statistics across the four pilotage ranking signals."""

    epoch_version: int
    active_count: int
    masked_count: int
    draft_margin: FeatureMoments
    current_velocity: FeatureMoments
    tug_readiness: FeatureMoments
    pilot_recency: FeatureMoments

    @property
    def has_empty_window(self) -> bool:
        """True when zero active candidates were observed in the tidal window."""
        return self.active_count == 0

    @property
    def zero_variance_features(self) -> tuple[str, ...]:
        """Names of features that triggered zero-variance protection."""
        flags = (
            ("draft_margin", self.draft_margin.zero_variance_fallback),
            ("current_velocity", self.current_velocity.zero_variance_fallback),
            ("tug_readiness", self.tug_readiness.zero_variance_fallback),
            ("pilot_recency", self.pilot_recency.zero_variance_fallback),
        )
        return tuple(name for name, flagged in flags if flagged)


@dataclass(frozen=True)
class ScaledFeatureRow:
    """Normalized 4-dimensional ranking feature vector paired with its candidate."""

    candidate: TideBerthCandidate
    draft_margin_z: float
    current_velocity_z: float
    tug_readiness_z: float
    pilot_recency_z: float
    active_mask: bool
    mask_weight: float

    def feature_vector(self) -> tuple[float, float, float, float]:
        """Return the ordered 4-tuple of normalized ranking features."""
        return (
            self.draft_margin_z,
            self.current_velocity_z,
            self.tug_readiness_z,
            self.pilot_recency_z,
        )


@dataclass(frozen=True)
class DraftMarginReport:
    """Normalized feature batch along with exact sufficient statistics."""

    batch_id: str
    epoch_version: int
    stats: ChannelStats
    rows: tuple[ScaledFeatureRow, ...]
