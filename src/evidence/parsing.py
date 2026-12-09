"""Parse action and temporal evidence returned by the model."""
from __future__ import annotations

from typing import List, Optional
from .intervals import Evidence, Interval
from .score_io import extract_json_obj


def _evidence_items(text: str) -> list:
    obj = extract_json_obj(text)
    items = obj.get("evidence") if isinstance(obj, dict) else None
    return items if isinstance(items, list) else []


def parse_evidence_output(text: str, side: str, region: Interval) -> List[Evidence]:
    items = _evidence_items(text)
    expected_dims = [
        "participant_presence",
        "interaction_or_spatial_relation",
        "action_observation",
        "temporal_continuity",
    ]

    out: List[Evidence] = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            continue

        span = region

        ev_id = str(item.get("id") or f"{side[0].upper()}{idx + 1}")
        dim = str(item.get("dimension") or item.get("evidence_type") or item.get("type") or "").strip()
        if not dim:
            dim = expected_dims[idx] if idx < len(expected_dims) else "unspecified"

        visual_fact = str(item.get("visual_fact") or item.get("fact") or item.get("evidence") or "")
        reasoning = str(item.get("reasoning") or item.get("rationale") or "")

        if not visual_fact.strip():
            continue

        raw = dict(item)
        raw["time_span_for_scoring"] = span.as_list()
        raw["dimension_effective"] = dim

        out.append(
            Evidence(
                side=side,
                evidence_id=ev_id,
                time_span=span,
                evidence_type=dim,
                visual_fact=visual_fact,
                reasoning=reasoning,
                raw=raw,
            )
        )

    return out


def parse_single_temporal_evidence(text: str, side: str, region: Interval) -> Optional[Evidence]:
    items = _evidence_items(text)
    for item in items:
        if not isinstance(item, dict):
            continue
        dim = str(item.get("dimension") or item.get("evidence_type") or "").strip()
        fact = str(item.get("visual_fact") or item.get("fact") or "")
        if dim in ("", "temporal_continuity") and fact.strip():
            raw = dict(item, dimension_effective="temporal_continuity", time_span_for_scoring=region.as_list())
            break
    else:
        # Historical fallback uses the first item and omits the scoring span in raw.
        if not items or not isinstance(items[0], dict):
            return None
        item = items[0]
        fact = str(item.get("visual_fact") or item.get("fact") or "")
        if not fact.strip():
            return None
        raw = dict(item, dimension_effective="temporal_continuity")

    return Evidence(
        side=side,
        evidence_id=str(item.get("id") or f"{side[0].upper()}1"),
        time_span=region,
        evidence_type="temporal_continuity",
        visual_fact=fact,
        reasoning=str(item.get("reasoning") or item.get("rationale") or ""),
        raw=raw,
    )
