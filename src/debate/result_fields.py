"""Output fields and call counts for the full debate."""
from __future__ import annotations

from typing import Any, Dict, List, Optional
from evidence.intervals import Interval


def count_model_calls_from_region_logs(region_logs: List[Dict[str, Any]]) -> int:
    total = 0
    for log in region_logs:
        if "num_model_calls" in log:
            total += int(log.get("num_model_calls") or 0)
            continue
        # Estimate calls for older logs that lack an explicit count.
        if log.get("debate_skipped"):
            continue
        n = 0
        if log.get("raw_affirmative_output_dims_1_3") is not None:
            n += 2  # One call for each side.
        scores = log.get("evidence_scores") or []
        # Each evidence item has a visual score and a text score.
        n += 2 * len(scores)
        tc = log.get("dim4_temporal_continuity") or {}
        if isinstance(tc, dict) and not tc.get("skipped"):
            if tc.get("raw_affirmative_tc") is not None:
                n += 2
        total += n
    return total


def build_result_fields(
    *,
    consensus: Optional[Interval],
    disputed_raw: List[Interval],
    region_logs: List[Dict[str, Any]],
    final_interval: Interval,
    reconstruction_mode: str,
    timing: Dict[str, float],
) -> Dict[str, Any]:
    processed = []
    for log in region_logs:
        region = log.get("region") or [0.0, 0.0]
        include_score = log.get("include_score")
        if include_score is None:
            if log.get("include_region"):
                include_score = float(log.get("affirmative_score") or 1.0)
            else:
                include_score = float(log.get("affirmative_score") or 0.0)
        decision = log.get("decision")
        if decision not in ("include", "exclude"):
            decision = "include" if log.get("include_region") else "exclude"
        processed.append(
            {
                "start": float(region[0]),
                "end": float(region[1]),
                "include_score": float(include_score),
                "decision": decision,
                "region_key": log.get("region_key"),
            }
        )
    used_fallback = "fallback" in str(reconstruction_mode).lower()
    return {
        "variant": "full",
        "ablation_variant": "full",
        "consensus_region": consensus.as_list() if consensus else None,
        "disputed_regions": [r.as_list() for r in disputed_raw],
        "processed_clips": processed,
        "final_temporal_span": final_interval.as_list(),
        "used_fallback": used_fallback,
        "num_processed_clips": len(processed),
        "num_model_calls": count_model_calls_from_region_logs(region_logs),
        "runtime_sec": float(timing.get("total") or 0.0),
    }
