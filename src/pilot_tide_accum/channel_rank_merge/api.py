"""24-digit Decimal quantized rank-feature accumulation and exact shard merging."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN, localcontext
import hashlib
import json
import math
from typing import Iterable, Sequence

from pilot_tide_accum.channel_rank_merge.types import (
    MergedRankResult,
    RankGradientAccum,
    RankedBerthEntry,
    RetractionReceipt,
    SectorShardSummary,
)
from pilot_tide_accum.draft_margin_norm.types import ScaledFeatureRow

QUANT_24 = Decimal("1E-24")
_ZERO_Q = Decimal("0").quantize(QUANT_24)
_DEFAULT_WEIGHTS: tuple[float, float, float, float] = (0.45, -0.25, 0.20, 0.10)


def _q24(value: Decimal) -> Decimal:
    return value.quantize(QUANT_24, rounding=ROUND_HALF_EVEN)


def _float_to_q24(value: float) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = 34
        return _q24(Decimal.from_float(value))


def _canonical_roster_sort(entries: Iterable[RankedBerthEntry]) -> tuple[RankedBerthEntry, ...]:
    return tuple(sorted(entries, key=lambda e: (-Decimal(e.score_q), e.tie_key())))


def _roster_digest(
    epoch_version: int,
    grad_sum_q: tuple[str, str, str, str],
    loss_sum_q: str,
    roster: Sequence[RankedBerthEntry],
) -> str:
    payload = {
        "epoch": epoch_version,
        "grad_sum_q": list(grad_sum_q),
        "loss_sum_q": loss_sum_q,
        "order": [[e.vessel_id, e.berth_id, e.tide_window_id, e.score_q] for e in roster],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


class ChannelRankMerger:
    """Accumulates ranking gradients and merges multi-sector rosters with exact parity."""

    def __init__(self, logit_blend: float = 0.20) -> None:
        self._logit_blend = logit_blend

    def summarize_shard(
        self,
        shard_id: str,
        scaled_rows: Sequence[ScaledFeatureRow],
        weights: tuple[float, float, float, float] = _DEFAULT_WEIGHTS,
        epoch_version: int = 1,
        isolated_keys: frozenset[tuple[str, str, str]] = frozenset(),
    ) -> SectorShardSummary:
        """Compute 24-digit quantized gradient sums and ranked entries for one shard."""
        with localcontext() as ctx:
            ctx.prec = 34
            w_dec = tuple(_float_to_q24(w) for w in weights)
            blend_dec = _float_to_q24(self._logit_blend)
            grad_sums = [_ZERO_Q, _ZERO_Q, _ZERO_Q, _ZERO_Q]
            loss_sum = _ZERO_Q
            score_sum = _ZERO_Q
            entries: list[RankedBerthEntry] = []
            masked_count = 0

            ordered = sorted(
                scaled_rows,
                key=lambda r: (0 if r.active_mask else 1, r.candidate.sort_key(), r.candidate.event_epoch_s),
            )
            for row in ordered:
                cand = row.candidate
                if (not row.active_mask) or row.mask_weight <= 0.0 or (cand.canonical_key() in isolated_keys):
                    masked_count += 1
                    continue
                feats = tuple(_float_to_q24(x) for x in row.feature_vector())
                logit_scaled = _float_to_q24(math.tanh(cand.base_logit / 10.0))
                score_q = _q24(
                    w_dec[0] * feats[0] + w_dec[1] * feats[1]
                    + w_dec[2] * feats[2] + w_dec[3] * feats[3]
                    + blend_dec * logit_scaled
                )
                residual_q = _q24(score_q - _float_to_q24(cand.rank_label))
                loss_sum = _q24(loss_sum + _q24(residual_q * residual_q))
                score_sum = _q24(score_sum + score_q)
                for idx in range(4):
                    grad_sums[idx] = _q24(grad_sums[idx] + _q24(Decimal("2") * residual_q * feats[idx]))
                entries.append(
                    RankedBerthEntry(
                        cand.vessel_id, cand.berth_id, cand.pilot_id, cand.tide_window_id,
                        cand.channel_sector, float(score_q), str(score_q), float(residual_q), str(residual_q),
                    )
                )

            return SectorShardSummary(
                shard_id=shard_id,
                epoch_version=epoch_version,
                active_count=len(entries),
                masked_count=masked_count,
                grad_sum_q=(str(grad_sums[0]), str(grad_sums[1]), str(grad_sums[2]), str(grad_sums[3])),
                loss_sum_q=str(loss_sum),
                score_sum_q=str(score_sum),
                entries=_canonical_roster_sort(entries),
            )

    def _build_merged(
        self,
        epoch_version: int,
        shard_ids: tuple[str, ...],
        active_count: int,
        grad_sums: list[Decimal],
        loss_sum: Decimal,
        score_sum: Decimal,
        entries: Sequence[RankedBerthEntry],
    ) -> MergedRankResult:
        with localcontext() as ctx:
            ctx.prec = 34
            grad_q = (str(_q24(grad_sums[0])), str(_q24(grad_sums[1])), str(_q24(grad_sums[2])), str(_q24(grad_sums[3])))
            loss_q_s, score_q_s = str(_q24(loss_sum)), str(_q24(score_sum))
            if active_count > 0:
                denom = Decimal(active_count)
                mg = tuple(float(_q24(g / denom)) for g in grad_sums)
                mean_grads = (mg[0], mg[1], mg[2], mg[3])
                mean_loss, mean_score = float(_q24(loss_sum / denom)), float(_q24(score_sum / denom))
            else:
                mean_grads, mean_loss, mean_score = (0.0, 0.0, 0.0, 0.0), 0.0, 0.0
            ordered = _canonical_roster_sort(entries)
            digest = _roster_digest(epoch_version, grad_q, loss_q_s, ordered)
            accum = RankGradientAccum(epoch_version, active_count, mean_grads, grad_q, mean_loss, loss_q_s, mean_score, score_q_s)
            return MergedRankResult(epoch_version, tuple(sorted(shard_ids)), accum, ordered, digest)

    def merge_shards(self, shards: Iterable[SectorShardSummary]) -> MergedRankResult:
        """Associatively and commutatively reduce multiple sector shards."""
        shard_list = sorted(shards, key=lambda s: s.shard_id)
        if not shard_list:
            return self.empty_result(epoch_version=1)
        epoch = shard_list[0].epoch_version
        with localcontext() as ctx:
            ctx.prec = 34
            grad_sums = [_ZERO_Q] * 4
            loss_sum, score_sum, active_count = _ZERO_Q, _ZERO_Q, 0
            all_entries: list[RankedBerthEntry] = []
            for shard in shard_list:
                if shard.epoch_version != epoch:
                    raise ValueError(f"Epoch mismatch on shard {shard.shard_id}: {shard.epoch_version} != {epoch}")
                active_count += shard.active_count
                for idx in range(4):
                    grad_sums[idx] = _q24(grad_sums[idx] + Decimal(shard.grad_sum_q[idx]))
                loss_sum = _q24(loss_sum + Decimal(shard.loss_sum_q))
                score_sum = _q24(score_sum + Decimal(shard.score_sum_q))
                all_entries.extend(shard.entries)
            return self._build_merged(epoch, tuple(s.shard_id for s in shard_list), active_count, grad_sums, loss_sum, score_sum, all_entries)

    def empty_result(self, epoch_version: int = 1) -> MergedRankResult:
        """Build the canonical zero-contribution merged result for an epoch."""
        return self._build_merged(epoch_version, (), 0, [_ZERO_Q] * 4, _ZERO_Q, _ZERO_Q, ())

    def retract_shard(
        self,
        merged: MergedRankResult,
        retracted: SectorShardSummary,
    ) -> tuple[MergedRankResult, RetractionReceipt]:
        """Retract a previously merged vessel shard with zero residual drift."""
        if retracted.epoch_version != merged.epoch_version:
            raise ValueError(f"Retraction epoch mismatch: {retracted.epoch_version} != {merged.epoch_version}")
        retracted_keys = {e.canonical_key() for e in retracted.entries}
        with localcontext() as ctx:
            ctx.prec = 34
            remaining = [e for e in merged.ranked_roster if e.canonical_key() not in retracted_keys]
            removed = len(merged.ranked_roster) - len(remaining)
            if removed == 0 and retracted.active_count > 0:
                raise KeyError(f"Shard {retracted.shard_id} entries not present in merged result")
            new_grads = [
                _q24(Decimal(merged.gradient_accum.grad_sum_q[i]) - Decimal(retracted.grad_sum_q[i]))
                for i in range(4)
            ]
            new_loss = _q24(Decimal(merged.gradient_accum.loss_sum_q) - Decimal(retracted.loss_sum_q))
            new_score = _q24(Decimal(merged.gradient_accum.score_sum_q) - Decimal(retracted.score_sum_q))
            rem_shards = tuple(s for s in merged.shard_ids if s != retracted.shard_id)
            updated = self._build_merged(
                merged.epoch_version, rem_shards, max(0, merged.gradient_accum.active_count - retracted.active_count),
                new_grads, new_loss, new_score, remaining,
            )
            return updated, RetractionReceipt(
                retracted.shard_id, removed, updated.gradient_accum.active_count,
                updated.epoch_version, updated.canonical_digest,
            )

    def parity_delta(self, left: MergedRankResult, right: MergedRankResult) -> dict[str, object]:
        """Measure maximum numerical delta and exact ranking order parity between two reductions."""
        grad_diffs = [abs(a - b) for a, b in zip(left.gradient_accum.mean_gradients, right.gradient_accum.mean_gradients)]
        return {
            "max_grad_delta": max(grad_diffs, default=0.0),
            "loss_delta": abs(left.gradient_accum.mean_loss - right.gradient_accum.mean_loss),
            "score_delta": abs(left.gradient_accum.mean_score - right.gradient_accum.mean_score),
            "order_exact_match": [e.canonical_key() for e in left.ranked_roster] == [e.canonical_key() for e in right.ranked_roster],
            "digest_exact_match": left.canonical_digest == right.canonical_digest,
        }
