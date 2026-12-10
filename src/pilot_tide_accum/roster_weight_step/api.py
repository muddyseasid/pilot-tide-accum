"""Quantized micro-batch gradient accumulation, L2 norm clipping, and epoch isolation."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN, localcontext
import math

from pilot_tide_accum.channel_rank_merge.types import RankGradientAccum
from pilot_tide_accum.roster_weight_step.types import (
    AccumulatorBuffer,
    FeatureWeights,
    StepDiagnostics,
    WeightSchedule,
    WeightStepResult,
)
from pilot_tide_accum.squall_shift_guard.types import SquallGuardReport

_Q24 = Decimal("1E-24")
_ZERO = Decimal("0").quantize(_Q24)


def _q24(value: Decimal) -> Decimal:
    return value.quantize(_Q24, rounding=ROUND_HALF_EVEN)


class RosterWeightStepper:
    """Maintains epoch-isolated ranking weights and exact micro-batch gradient buffers."""

    def __init__(
        self,
        initial_weights: FeatureWeights | None = None,
        schedule: WeightSchedule | None = None,
    ) -> None:
        self._weights = initial_weights or FeatureWeights()
        self._schedule = schedule or WeightSchedule()
        self._buffer = self._empty_buffer(self._weights.epoch_version)
        self._last_purged = 0

    @staticmethod
    def _empty_buffer(epoch_version: int) -> AccumulatorBuffer:
        zero_s = str(_ZERO)
        return AccumulatorBuffer(
            epoch_version=epoch_version,
            active_count=0,
            micro_batches=0,
            isolated_count=0,
            grad_sum_q=(zero_s, zero_s, zero_s, zero_s),
        )

    @property
    def weights(self) -> FeatureWeights:
        """Current active ranking feature weights."""
        return self._weights

    @property
    def buffer(self) -> AccumulatorBuffer:
        """Pending quantized micro-batch gradient buffer."""
        return self._buffer

    def switch_epoch(
        self,
        new_epoch_version: int,
        restored_weights: FeatureWeights | None = None,
    ) -> int:
        """Switch active epoch version and purge any stale unapplied gradient buffer."""
        purged = self._buffer.active_count
        self._last_purged = purged
        if restored_weights is not None:
            self._weights = FeatureWeights(
                epoch_version=new_epoch_version,
                step_index=restored_weights.step_index,
                draft_margin=restored_weights.draft_margin,
                current_velocity=restored_weights.current_velocity,
                tug_readiness=restored_weights.tug_readiness,
                pilot_recency=restored_weights.pilot_recency,
            )
        else:
            self._weights = FeatureWeights(
                epoch_version=new_epoch_version,
                step_index=0,
                draft_margin=self._weights.draft_margin,
                current_velocity=self._weights.current_velocity,
                tug_readiness=self._weights.tug_readiness,
                pilot_recency=self._weights.pilot_recency,
            )
        self._buffer = self._empty_buffer(new_epoch_version)
        return purged

    def accumulate(
        self,
        grad_accum: RankGradientAccum,
        squall_report: SquallGuardReport | None = None,
    ) -> AccumulatorBuffer:
        """Fold one micro-batch or shard gradient summary into the epoch buffer."""
        if grad_accum.epoch_version != self._weights.epoch_version:
            raise ValueError(
                f"Stale epoch gradient rejected: got epoch {grad_accum.epoch_version}, "
                f"active epoch is {self._weights.epoch_version}"
            )
        if squall_report is not None and squall_report.epoch_version != self._weights.epoch_version:
            raise ValueError(
                f"Squall report epoch {squall_report.epoch_version} does not match "
                f"active epoch {self._weights.epoch_version}"
            )

        with localcontext() as ctx:
            ctx.prec = 34
            merged_q = tuple(
                str(_q24(Decimal(self._buffer.grad_sum_q[idx]) + Decimal(grad_accum.grad_sum_q[idx])))
                for idx in range(4)
            )

        added_isolated = 0 if squall_report is None else squall_report.isolated_count
        self._buffer = AccumulatorBuffer(
            epoch_version=self._weights.epoch_version,
            active_count=self._buffer.active_count + grad_accum.active_count,
            micro_batches=self._buffer.micro_batches + 1,
            isolated_count=self._buffer.isolated_count + added_isolated,
            grad_sum_q=(merged_q[0], merged_q[1], merged_q[2], merged_q[3]),
        )
        return self._buffer

    def apply_step(self, schedule: WeightSchedule | None = None) -> WeightStepResult:
        """Apply one norm-clipped, decayed update from the quantized buffer."""
        active_sched = schedule or self._schedule
        prev = self._weights
        buf = self._buffer
        eff_lr = active_sched.effective_lr(prev.step_index)

        if buf.active_count <= 0:
            diag = StepDiagnostics(
                epoch_version=prev.epoch_version,
                step_index=prev.step_index,
                effective_lr=eff_lr,
                raw_grad_norm=0.0,
                clipped_grad_norm=0.0,
                was_clipped=False,
                active_samples=0,
                micro_batches_folded=buf.micro_batches,
                isolated_count=buf.isolated_count,
                stale_samples_purged=self._last_purged,
            )
            self._buffer = self._empty_buffer(prev.epoch_version)
            self._last_purged = 0
            return WeightStepResult(previous_weights=prev, updated_weights=prev, diagnostics=diag)

        with localcontext() as ctx:
            ctx.prec = 34
            denom = Decimal(buf.active_count)
            mean_g = [_q24(Decimal(g) / denom) for g in buf.grad_sum_q]
            sq_sum = sum((g * g for g in mean_g), Decimal("0"))
            raw_norm = math.sqrt(float(sq_sum))

            was_clipped = raw_norm > active_sched.max_grad_norm and raw_norm > 0.0
            if was_clipped:
                scale = Decimal.from_float(active_sched.max_grad_norm / raw_norm)
                clipped_g = [_q24(g * scale) for g in mean_g]
                clipped_norm = active_sched.max_grad_norm
            else:
                clipped_g = mean_g
                clipped_norm = raw_norm

            lr_dec = Decimal.from_float(eff_lr)
            wd_dec = Decimal.from_float(active_sched.weight_decay)
            old_vec = [Decimal.from_float(v) for v in prev.as_tuple()]
            new_vec = [
                float(_q24(old_vec[i] - lr_dec * (clipped_g[i] + wd_dec * old_vec[i])))
                for i in range(4)
            ]

        updated = FeatureWeights(
            epoch_version=prev.epoch_version,
            step_index=prev.step_index + 1,
            draft_margin=new_vec[0],
            current_velocity=new_vec[1],
            tug_readiness=new_vec[2],
            pilot_recency=new_vec[3],
        )
        diag = StepDiagnostics(
            epoch_version=updated.epoch_version,
            step_index=updated.step_index,
            effective_lr=eff_lr,
            raw_grad_norm=raw_norm,
            clipped_grad_norm=clipped_norm,
            was_clipped=was_clipped,
            active_samples=buf.active_count,
            micro_batches_folded=buf.micro_batches,
            isolated_count=buf.isolated_count,
            stale_samples_purged=self._last_purged,
        )
        self._weights = updated
        self._buffer = self._empty_buffer(updated.epoch_version)
        self._last_purged = 0
        return WeightStepResult(previous_weights=prev, updated_weights=updated, diagnostics=diag)

    def step_single(
        self,
        grad_accum: RankGradientAccum,
        squall_report: SquallGuardReport | None = None,
        schedule: WeightSchedule | None = None,
    ) -> WeightStepResult:
        """Accumulate one batch and immediately commit a single weight update."""
        self.accumulate(grad_accum, squall_report=squall_report)
        return self.apply_step(schedule=schedule)
