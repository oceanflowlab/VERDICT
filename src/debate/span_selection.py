"""Pick the final interval from scored alternatives."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from evidence.intervals import EPS, Interval, include_net_score, interval_from_decision, reconstruct_final_interval, reconstruct_final_with_span_pick


def _included_intervals(decisions: Dict[str, Dict[str, Any]], min_region_len: float) -> List[Interval]:
    out: List[Interval] = []
    for rk, dec in decisions.items():
        if not bool(dec.get("include_region", False)):
            continue
        r = interval_from_decision(rk, dec)
        if r is not None and r.valid(min_region_len):
            out.append(r)
    return sorted(out, key=lambda x: (x.start, x.end))


def _longest_contiguous_chain(included: List[Interval], gap_tol: float) -> Optional[Interval]:
    if not included:
        return None
    best: Optional[Interval] = None
    best_dur = -1.0
    chain_start, chain_end = included[0].start, included[0].end
    for r in included[1:]:
        if r.start - chain_end <= gap_tol + EPS:
            chain_end = max(chain_end, r.end)
        else:
            dur = chain_end - chain_start
            if dur > best_dur:
                best_dur = dur
                best = Interval(chain_start, chain_end)
            chain_start, chain_end = r.start, r.end
    dur = chain_end - chain_start
    if dur > best_dur:
        best = Interval(chain_start, chain_end)
    return best


def _current_final(
    i1: Interval,
    i2: Interval,
    dec: Dict[str, Dict[str, Any]],
    min_len: float,
    extra_spans: Optional[List[Interval]] = None,
) -> Tuple[Interval, str]:
    spans = [i1, i2] + list(extra_spans or [])
    if not dec:
        return Interval(
            sum(s.start for s in spans) / len(spans),
            sum(s.end for s in spans) / len(spans),
        ), "no_dispute"
    fin, _, mode = reconstruct_final_interval(
        i1, i2, dec, min_region_len=min_len, extra_spans=extra_spans
    )
    return fin, mode


def _union_current_chain_capped(
    current: Interval,
    chain: Optional[Interval],
    i1: Interval,
    i2: Interval,
    min_len: float,
    extra_spans: Optional[List[Interval]] = None,
) -> Optional[Interval]:
    """Combine the current span and the chain, then clip to the outer bounds of the candidates."""
    if chain is None:
        return None
    merged = Interval(min(current.start, chain.start), max(current.end, chain.end))
    spans = [i1, i2] + list(extra_spans or [])
    cap = Interval(min(s.start for s in spans), max(s.end for s in spans))
    inter = merged.intersect(cap)
    if inter is None or not inter.valid(min_len):
        return None
    return inter


def refined_merge_pick4(
    i1: Interval,
    i2: Interval,
    dec: Dict[str, Dict[str, Any]],
    min_len: float,
    *,
    extra_spans: Optional[List[Interval]] = None,
) -> Tuple[Interval, str]:
    """Frozen F2: compare the reconstructed span, input spans and two-second gap union."""
    extras = list(extra_spans or [])
    fin, mode = _current_final(i1, i2, dec, min_len, extra_spans=extras)
    if not dec:
        return fin, mode
    base = fin
    chain = _longest_contiguous_chain(_included_intervals(dec, min_len), 2.0)
    union_span = _union_current_chain_capped(
        base, chain, i1, i2, min_len, extra_spans=extras
    )

    cands = [base, i1, i2] + extras
    if union_span is not None:
        cands.append(union_span)

    best = max(cands, key=lambda span: include_net_score(span, dec))
    if best is base:
        return base, mode
    tag = "+pick4"
    if union_span is not None and best is union_span:
        tag += "_union"
    elif best is i1 or best is i2 or any(best is s for s in extras):
        tag += "_span"
    return best, mode + tag


@lru_cache(maxsize=1)
def _three_input_settings():
    path = Path(__file__).resolve().parents[2] / "config.json"
    return json.loads(path.read_text(encoding="utf-8"))["three_input"]


def select_prediction(candidates, decisions, min_region_len=0.05):
    """Return the reported interval, intermediate span pick and selection mode."""
    spans = [Interval(*pair) for pair in candidates]
    if len(spans) not in (2, 3):
        raise ValueError("Expected two or three upstream intervals")
    base, _, mode = reconstruct_final_with_span_pick(
        spans[0], spans[1], decisions, min_region_len, spans[2:]
    )
    if len(spans) == 2:
        return base, base, mode

    import numpy as np
    regions = list(decisions.values())
    endpoints = [*candidates, base.as_list(), *(log["region"] for log in regions)]
    points = np.array(sorted({float(t) for pair in endpoints for t in pair}))
    if len(points) < 2:
        return base, base, "three_input_degenerate"
    mid = (points[:-1] + points[1:]) / 2
    coverage = np.array([sum(a <= t <= b for a, b in candidates) for t in mid])
    settings = _three_input_settings()
    smoothing = settings["proposal_pseudocount"]
    prior = (coverage + smoothing) / (len(spans) + 2 * smoothing)
    evidence = []
    for t in mid:
        shares = []
        for log in regions:
            a, b = log["region"]
            yes, no = log["affirmative_score"], log["negative_score"]
            if a <= t <= b and yes + no > 0:
                shares.append(yes / (yes + no))
        evidence.append(np.mean(shares) if shares else 0.5)
    epsilon = settings["evidence_probability_clip"]
    prob = np.clip(evidence, epsilon, 1 - epsilon)
    threshold = settings["inclusion_threshold"]
    log_odds = (settings["proposal_log_odds_weight"] * np.log(prior / (1 - prior))
                + np.log(prob / (1 - prob)) - np.log(threshold / (1 - threshold)))
    weights = np.diff(points) * log_odds
    # Start-major order breaks exact ties by earliest start, then earliest end.
    best_score = -np.inf
    best = base
    for i, start in enumerate(points[:-1]):
        ends = points[i + 1:]
        mask = (mid >= start) & (mid <= ends[:, None])
        scores = mask @ weights
        j = int(np.argmax(scores))
        if scores[j] > best_score:
            best_score = scores[j]
            best = Interval(float(start), float(ends[j]))
    return best, base, "three_input_vote_evidence"
