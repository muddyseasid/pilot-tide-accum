"""Contracts for micro-batch ranking feature weights and gradient step diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class WeightSchedule:
    """Learning rate decay, L2 regularization, and norm clipping parameters."""

    base_lr: float = 0.05
    decay_rate: float = 0.96
    weight_decay: float = 1e-4
    max_grad_norm: float = 2.5
    min_lr: float = 1e-4

    def effective_lr(self, step_index: int) -> float:
        """Compute exponentially decayed learning rate bounded by min_lr."""
        decayed = self.base_lr * (self.decay_rate ** max(0, step_index))
        return decayed if decayed >= self.min_lr else self.min_lr


@dataclass(frozen=True)
class FeatureWeights:
    """Four-signal pilotage rerank model weights tagged with active rule epoch."""

    epoch_version: int = 1
    step_index: int = 0
    draft_margin: float = 0.45
    current_velocity: float = -0.25
    tug_readiness: float = 0.20
    pilot_recency: float = 0.10

    def as_tuple(self) -> tuple[float, float, float, float]:
        """Return ordered 4-tuple matching normalized feature vector layout."""
        return (
            self.draft_margin,
            self.current_velocity,
            self.tug_readiness,
            self.pilot_recency,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize weights for snapshots and HTTP state payloads."""
        return {
            "epoch_version": self.epoch_version,
            "step_index": self.step_index,
            "draft_margin": self.draft_margin,
            "current_velocity": self.current_velocity,
            "tug_readiness": self.tug_readiness,
            "pilot_recency": self.pilot_recency,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> FeatureWeights:
        """Deserialize weights from JSON snapshot state."""
        return cls(
            epoch_version=int(raw.get("epoch_version", 1)),
            step_index=int(raw.get("step_index", 0)),
            draft_margin=float(raw.get("draft_margin", 0.45)),
            current_velocity=float(raw.get("current_velocity", -0.25)),
            tug_readiness=float(raw.get("tug_readiness", 0.20)),
            pilot_recency=float(raw.get("pilot_recency", 0.10)),
        )


@dataclass(frozen=True)
class AccumulatorBuffer:
    """Quantized pending gradient buffer held across micro-batches within one epoch."""

    epoch_version: int
    active_count: int
    micro_batches: int
    isolated_count: int
    grad_sum_q: tuple[str, str, str, str]


@dataclass(frozen=True)
class StepDiagnostics:
    """Observability metrics emitted when applying an accumulated weight update."""

    epoch_version: int
    step_index: int
    effective_lr: float
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    active_samples: int
    micro_batches_folded: int
    isolated_count: int
    stale_samples_purged: int


@dataclass(frozen=True)
class WeightStepResult:
    """Before/after weights and diagnostics for one optimizer step."""

    previous_weights: FeatureWeights
    updated_weights: FeatureWeights
    diagnostics: StepDiagnostics
