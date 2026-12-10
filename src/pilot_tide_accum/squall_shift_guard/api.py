"""Squall gust isolation and overflow/underflow-safe ranking weight normalization."""

from __future__ import annotations

from decimal import Decimal, localcontext
import math
from typing import Sequence

from pilot_tide_accum.draft_margin_norm.types import ScaledFeatureRow
from pilot_tide_accum.squall_shift_guard.types import (
    DriftAlert,
    SquallGuardPolicy,
    SquallGuardReport,
    WeightedCandidate,
)


def _classify_isolation(row: ScaledFeatureRow, policy: SquallGuardPolicy) -> str:
    """Determine whether an active row must be isolated due to squall or tide drift."""
    cand = row.candidate
    gust_breach = cand.gust_knots > policy.max_gust_knots
    drift_breach = abs(cand.tide_drift_m) > policy.max_tide_drift_m
    z_breach = abs(row.draft_margin_z) > policy.zscore_outlier_limit

    reasons: list[str] = []
    if gust_breach:
        reasons.append("squall_gust")
    if drift_breach:
        reasons.append("tide_drift")
    if z_breach:
        reasons.append("draft_outlier")
    return "+".join(reasons)


def _stabilized_probabilities(scaled_logits: Sequence[float]) -> tuple[list[float], float]:
    """Compute overflow- and underflow-safe normalized exponential weights."""
    if not scaled_logits:
        return [], 0.0

    max_logit = max(scaled_logits)
    shifted_exps: list[Decimal] = []
    with localcontext() as ctx:
        ctx.prec = 34
        denom = Decimal("0")
        for val in scaled_logits:
            delta = val - max_logit
            # Clamping extreme negative deltas avoids subnormal drift while preserving exact peak mass.
            exp_val = 0.0 if delta < -740.0 else math.exp(delta)
            dec_val = Decimal.from_float(exp_val)
            shifted_exps.append(dec_val)
            denom += dec_val

        if denom <= Decimal("0"):
            uniform = 1.0 / len(scaled_logits)
            return [uniform for _ in scaled_logits], max_logit

        probs = [float(term / denom) for term in shifted_exps]
    return probs, max_logit


class SquallShiftGuard:
    """Isolates squall/drift anomalies and normalizes candidate routing weights safely."""

    def __init__(self, default_policy: SquallGuardPolicy | None = None) -> None:
        self._default_policy = default_policy or SquallGuardPolicy()

    def evaluate(
        self,
        rows: Sequence[ScaledFeatureRow],
        policy: SquallGuardPolicy | None = None,
    ) -> SquallGuardReport:
        """Apply squall/drift quarantine and compute stabilized weights for eligible rows."""
        active_policy = policy or self._default_policy
        temp = max(active_policy.temperature, 1e-6)

        ordered = sorted(
            rows,
            key=lambda r: (0 if r.active_mask else 1, r.candidate.sort_key(), r.candidate.event_epoch_s),
        )
        eligible_indices: list[int] = []
        eligible_logits: list[float] = []
        statuses: list[tuple[bool, str]] = []
        alerts: list[DriftAlert] = []
        masked_count = 0
        isolated_count = 0

        for idx, row in enumerate(ordered):
            cand = row.candidate
            if (not row.active_mask) or row.mask_weight <= 0.0:
                masked_count += 1
                statuses.append((False, "masked"))
                continue

            reason = _classify_isolation(row, active_policy)
            if reason:
                isolated_count += 1
                statuses.append((True, reason))
                alerts.append(
                    DriftAlert(
                        epoch_version=active_policy.epoch_version,
                        tide_window_id=cand.tide_window_id,
                        channel_sector=cand.channel_sector,
                        vessel_id=cand.vessel_id,
                        berth_id=cand.berth_id,
                        gust_knots=cand.gust_knots,
                        tide_drift_m=cand.tide_drift_m,
                        reason=reason,
                    )
                )
                continue

            statuses.append((False, "eligible"))
            eligible_indices.append(idx)
            eligible_logits.append(cand.base_logit / temp)

        probs, max_logit = _stabilized_probabilities(eligible_logits)
        prob_by_idx = dict(zip(eligible_indices, probs))

        weighted: list[WeightedCandidate] = []
        for idx, row in enumerate(ordered):
            cand = row.candidate
            isolated, reason = statuses[idx]
            weight = prob_by_idx.get(idx, 0.0)
            weighted.append(
                WeightedCandidate(
                    vessel_id=cand.vessel_id,
                    berth_id=cand.berth_id,
                    pilot_id=cand.pilot_id,
                    tide_window_id=cand.tide_window_id,
                    channel_sector=cand.channel_sector,
                    raw_logit=cand.base_logit,
                    attention_weight=weight,
                    isolated=isolated,
                    isolation_reason=reason,
                )
            )

        weight_sum = math.fsum(item.attention_weight for item in weighted)
        return SquallGuardReport(
            epoch_version=active_policy.epoch_version,
            active_eligible=len(eligible_indices),
            isolated_count=isolated_count,
            masked_count=masked_count,
            weight_sum=weight_sum,
            max_shifted_logit=max_logit,
            weights=tuple(weighted),
            alerts=tuple(alerts),
        )

    def filter_eligible_rows(
        self,
        rows: Sequence[ScaledFeatureRow],
        report: SquallGuardReport,
    ) -> tuple[ScaledFeatureRow, ...]:
        """Return only active rows not quarantined by the given squall guard report."""
        isolated = report.isolated_keys()
        return tuple(
            row
            for row in rows
            if row.active_mask and row.mask_weight > 0.0 and row.candidate.canonical_key() not in isolated
        )

    def summarize_sector_risk(self, report: SquallGuardReport) -> dict[str, dict[str, float]]:
        """Aggregate isolated counts and active weight mass per channel sector."""
        summary: dict[str, dict[str, float]] = {}
        for item in report.weights:
            bucket = summary.setdefault(
                item.channel_sector,
                {"eligible": 0.0, "isolated": 0.0, "weight_mass": 0.0},
            )
            if item.isolated:
                bucket["isolated"] += 1.0
            elif item.isolation_reason == "eligible":
                bucket["eligible"] += 1.0
                bucket["weight_mass"] += item.attention_weight
        return summary
