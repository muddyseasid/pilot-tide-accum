"""Shifted-center moment calculation and high-offset safe feature scaling."""

from __future__ import annotations

from decimal import Decimal, localcontext
import math
from typing import Iterable, Sequence

from pilot_tide_accum.berth_tide_ingest.types import NormalizedRosterBatch, TideBerthCandidate
from pilot_tide_accum.draft_margin_norm.types import (
    ChannelStats,
    DraftMarginReport,
    FeatureMoments,
    NormPolicy,
    ScaledFeatureRow,
)


def _to_dec(value: float) -> Decimal:
    return Decimal.from_float(value)


def _finalize_moments(
    count: int,
    anchor: Decimal,
    sum_shifted: Decimal,
    sum_sq_shifted: Decimal,
    policy: NormPolicy,
) -> FeatureMoments:
    """Compute finite mean, variance, and std from shifted sufficient sums."""
    if count <= 0:
        return FeatureMoments(0, "0", "0", "0", 0.0, 0.0, 1.0, False, True)

    with localcontext() as ctx:
        ctx.prec = max(60, policy.decimal_precision)
        n_dec = Decimal(count)
        mean_dec = anchor + (sum_shifted / n_dec)
        var_dec = (sum_sq_shifted - (sum_shifted * sum_shifted) / n_dec) / n_dec
        if var_dec < Decimal("0"):
            var_dec = Decimal("0")
        mean_f, var_f = float(mean_dec), float(var_dec)
        anc_s = format(anchor.normalize(), "f")
        s1_s = format(sum_shifted.normalize(), "f")
        s2_s = format(sum_sq_shifted.normalize(), "f")
        if var_f <= policy.variance_floor:
            return FeatureMoments(count, anc_s, s1_s, s2_s, mean_f, 0.0, 1.0, True, False)
        return FeatureMoments(count, anc_s, s1_s, s2_s, mean_f, var_f, math.sqrt(var_f), False, False)


def _collect_scalar(values: Sequence[float], policy: NormPolicy) -> FeatureMoments:
    if not values:
        return _finalize_moments(0, Decimal("0"), Decimal("0"), Decimal("0"), policy)
    with localcontext() as ctx:
        ctx.prec = max(60, policy.decimal_precision)
        dec_vals = sorted(_to_dec(v) for v in values)
        anchor = dec_vals[0]
        s1 = s2 = Decimal("0")
        for val in dec_vals:
            diff = val - anchor
            s1 += diff
            s2 += diff * diff
        return _finalize_moments(len(dec_vals), anchor, s1, s2, policy)


def _merge_scalar(left: FeatureMoments, right: FeatureMoments, policy: NormPolicy) -> FeatureMoments:
    """Associatively and commutatively combine two shifted sufficient statistics."""
    if left.count == 0:
        return right
    if right.count == 0:
        return left

    with localcontext() as ctx:
        ctx.prec = max(60, policy.decimal_precision)
        a_l, a_r = Decimal(left.anchor_str), Decimal(right.anchor_str)
        target_anchor = a_l if a_l <= a_r else a_r

        def _reanchor(m: FeatureMoments, anc: Decimal) -> tuple[Decimal, Decimal]:
            s1, s2 = Decimal(m.sum_shifted_str), Decimal(m.sum_sq_shifted_str)
            delta = anc - target_anchor
            if delta == 0:
                return s1, s2
            n_dec = Decimal(m.count)
            return s1 + n_dec * delta, s2 + Decimal("2") * delta * s1 + n_dec * delta * delta

        ns1_l, ns2_l = _reanchor(left, a_l)
        ns1_r, ns2_r = _reanchor(right, a_r)
        return _finalize_moments(left.count + right.count, target_anchor, ns1_l + ns1_r, ns2_l + ns2_r, policy)


class DraftMarginNormalizer:
    """Computes high-offset-safe feature moments and masked z-scores for pilotage rosters."""

    def __init__(self, policy: NormPolicy | None = None) -> None:
        self._policy = policy or NormPolicy()

    def collect_stats(self, records: Sequence[TideBerthCandidate], epoch_version: int = 1) -> ChannelStats:
        active = [r for r in records if r.active_mask and r.mask_weight > 0.0]
        return ChannelStats(
            epoch_version=epoch_version,
            active_count=len(active),
            masked_count=len(records) - len(active),
            draft_margin=_collect_scalar([r.draft_margin_m for r in active], self._policy),
            current_velocity=_collect_scalar([r.current_velocity_kn for r in active], self._policy),
            tug_readiness=_collect_scalar([r.tug_readiness for r in active], self._policy),
            pilot_recency=_collect_scalar([r.pilot_recency_score for r in active], self._policy),
        )

    def merge_stats(self, shards: Iterable[ChannelStats]) -> ChannelStats:
        shard_list = list(shards)
        if not shard_list:
            empty = _finalize_moments(0, Decimal("0"), Decimal("0"), Decimal("0"), self._policy)
            return ChannelStats(1, 0, 0, empty, empty, empty, empty)

        acc = shard_list[0]
        for nxt in shard_list[1:]:
            if nxt.epoch_version != acc.epoch_version:
                raise ValueError(f"Mismatched epochs during stats merge: {acc.epoch_version} != {nxt.epoch_version}")
            acc = ChannelStats(
                epoch_version=acc.epoch_version,
                active_count=acc.active_count + nxt.active_count,
                masked_count=acc.masked_count + nxt.masked_count,
                draft_margin=_merge_scalar(acc.draft_margin, nxt.draft_margin, self._policy),
                current_velocity=_merge_scalar(acc.current_velocity, nxt.current_velocity, self._policy),
                tug_readiness=_merge_scalar(acc.tug_readiness, nxt.tug_readiness, self._policy),
                pilot_recency=_merge_scalar(acc.pilot_recency, nxt.pilot_recency, self._policy),
            )
        return acc

    def _scale_value(self, raw_val: float, moments: FeatureMoments) -> float:
        if moments.empty_fallback or moments.zero_variance_fallback:
            return 0.0
        with localcontext() as ctx:
            ctx.prec = max(60, self._policy.decimal_precision)
            mean_dec = Decimal(moments.anchor_str) + (Decimal(moments.sum_shifted_str) / Decimal(moments.count))
            z = float(_to_dec(raw_val) - mean_dec) / moments.std
        bound = self._policy.clip_zscore
        return bound if z > bound else (-bound if z < -bound else z)

    def transform(self, records: Sequence[TideBerthCandidate], stats: ChannelStats) -> tuple[ScaledFeatureRow, ...]:
        scaled: list[ScaledFeatureRow] = []
        for rec in records:
            if not rec.active_mask or rec.mask_weight <= 0.0:
                scaled.append(ScaledFeatureRow(rec, 0.0, 0.0, 0.0, 0.0, False, 0.0))
            else:
                scaled.append(
                    ScaledFeatureRow(
                        rec,
                        self._scale_value(rec.draft_margin_m, stats.draft_margin),
                        self._scale_value(rec.current_velocity_kn, stats.current_velocity),
                        self._scale_value(rec.tug_readiness, stats.tug_readiness),
                        self._scale_value(rec.pilot_recency_score, stats.pilot_recency),
                        True,
                        rec.mask_weight,
                    )
                )
        return tuple(scaled)

    def normalize_batch(self, batch: NormalizedRosterBatch, reference_stats: ChannelStats | None = None) -> DraftMarginReport:
        stats = reference_stats or self.collect_stats(batch.records, epoch_version=batch.epoch_version)
        return DraftMarginReport(batch.batch_id, batch.epoch_version, stats, self.transform(batch.records, stats))
