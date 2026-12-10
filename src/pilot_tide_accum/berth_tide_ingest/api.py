"""Ingestion service enforcing causal tidal watermarks, berth masking, and canonical ordering."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import replace
from typing import Any, Iterable, Mapping, Sequence

from pilot_tide_accum.berth_tide_ingest.types import (
    CandidateStatus,
    IngestAudit,
    IngestPolicy,
    NormalizedRosterBatch,
    TideBerthCandidate,
)


def _is_finite_candidate(item: TideBerthCandidate) -> bool:
    return all(
        math.isfinite(v)
        for v in (
            item.draft_margin_m, item.current_velocity_kn, item.tug_readiness,
            item.pilot_recency_score, item.rank_label, item.base_logit,
            item.gust_knots, item.tide_drift_m,
        )
    )


def _finite_or_zero(value: float) -> float:
    return value if math.isfinite(value) else 0.0


def _sanitize_masked_record(item: TideBerthCandidate, status: CandidateStatus) -> TideBerthCandidate:
    return replace(
        item,
        draft_margin_m=_finite_or_zero(item.draft_margin_m),
        current_velocity_kn=_finite_or_zero(item.current_velocity_kn),
        tug_readiness=_finite_or_zero(item.tug_readiness),
        pilot_recency_score=_finite_or_zero(item.pilot_recency_score),
        rank_label=_finite_or_zero(item.rank_label),
        base_logit=_finite_or_zero(item.base_logit),
        gust_knots=_finite_or_zero(item.gust_knots),
        tide_drift_m=_finite_or_zero(item.tide_drift_m),
        active_mask=False,
        mask_weight=0.0,
        status=status,
    )


class BerthTideIngestor:
    """Normalizes incoming vessel-pilot tidal roster batches deterministically."""

    def __init__(self, default_policy: IngestPolicy | None = None) -> None:
        self._default_policy = default_policy or IngestPolicy()

    def ingest(
        self,
        batch_id: str,
        raw_items: Iterable[TideBerthCandidate | Mapping[str, Any]],
        policy: IngestPolicy | None = None,
    ) -> NormalizedRosterBatch:
        """Apply watermark fencing, closed/empty masking, deduplication, and canonical sort."""
        pol = policy or self._default_policy
        parsed: list[TideBerthCandidate] = []
        for entry in raw_items:
            if isinstance(entry, TideBerthCandidate):
                parsed.append(entry)
            elif isinstance(entry, Mapping):
                parsed.append(TideBerthCandidate.from_mapping(entry))
            else:
                raise TypeError(f"Unsupported candidate entry type: {type(entry).__name__}")

        if len(parsed) > pol.max_batch_size:
            raise ValueError(f"Batch size {len(parsed)} exceeds configured limit {pol.max_batch_size}")

        pre_sorted = sorted(
            parsed,
            key=lambda c: (
                c.sort_key(), c.event_epoch_s, int(c.is_padding), int(c.berth_closed),
                round(c.draft_margin_m, 9) if math.isfinite(c.draft_margin_m) else -1e18,
                round(c.base_logit, 9) if math.isfinite(c.base_logit) else -1e18,
            ),
        )

        seen_keys: dict[tuple[str, str, str], TideBerthCandidate] = {}
        padding_rows: list[TideBerthCandidate] = []
        deduplicated = fenced_future = masked_closed = masked_padding = masked_sentinel = 0

        for cand in pre_sorted:
            if cand.is_padding or not cand.berth_id or not cand.vessel_id:
                masked_padding += 1
                padding_rows.append(_sanitize_masked_record(cand, CandidateStatus.EMPTY_BERTH))
                continue
            if cand.event_epoch_s > pol.watermark_epoch_s:
                fenced_future += 1
                continue
            key = cand.canonical_key()
            if key in seen_keys:
                deduplicated += 1
                continue
            if cand.berth_closed or cand.channel_sector in pol.closed_sectors:
                masked_closed += 1
                seen_keys[key] = _sanitize_masked_record(cand, CandidateStatus.CLOSED_CHANNEL)
            elif not _is_finite_candidate(cand) or cand.draft_margin_m <= pol.sentinel_floor_m:
                masked_sentinel += 1
                seen_keys[key] = _sanitize_masked_record(cand, CandidateStatus.SENTINEL_DRAFT)
            elif not cand.active_mask or cand.mask_weight <= 0.0:
                masked_padding += 1
                seen_keys[key] = _sanitize_masked_record(cand, CandidateStatus.EMPTY_BERTH)
            else:
                seen_keys[key] = replace(cand, active_mask=True, mask_weight=1.0, status=CandidateStatus.ACTIVE)

        ordered = tuple(
            sorted((*seen_keys.values(), *padding_rows), key=lambda c: (0 if c.active_mask else 1, c.sort_key(), c.event_epoch_s))
        )
        active_count = sum(1 for item in ordered if item.active_mask)
        sectors = tuple(sorted({item.channel_sector for item in ordered if item.active_mask}))
        audit = IngestAudit(
            pol.epoch_version, pol.watermark_epoch_s, len(parsed), active_count,
            masked_closed, masked_padding, masked_sentinel, fenced_future, deduplicated,
            self.canonical_fingerprint(ordered, pol.epoch_version),
        )
        return NormalizedRosterBatch(batch_id, pol.epoch_version, ordered, audit, sectors)

    def split_by_sector(self, batch: NormalizedRosterBatch) -> dict[str, tuple[TideBerthCandidate, ...]]:
        grouped: dict[str, list[TideBerthCandidate]] = {}
        for item in batch.records:
            grouped.setdefault(item.channel_sector, []).append(item)
        return {sector: tuple(rows) for sector, rows in sorted(grouped.items())}

    def verify_causal_fence(self, batch: NormalizedRosterBatch, watermark_epoch_s: int) -> bool:
        return all((not rec.active_mask) or rec.event_epoch_s <= watermark_epoch_s for rec in batch.records)

    def canonical_fingerprint(self, records: Sequence[TideBerthCandidate], epoch_version: int) -> str:
        active_payload = [
            {
                "k": list(r.sort_key()), "ts": r.event_epoch_s, "dm": round(r.draft_margin_m, 9),
                "cv": round(r.current_velocity_kn, 9), "tr": round(r.tug_readiness, 9),
                "pr": round(r.pilot_recency_score, 9), "lb": round(r.rank_label, 9), "lg": round(r.base_logit, 9),
            }
            for r in records if r.active_mask
        ]
        encoded = json.dumps({"epoch": epoch_version, "active": active_payload}, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()
