"""Temporal intervals, candidate parsing, dispute resolution, and evidence records."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

EPS = 1e-6
DEBATE_PIPELINE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_JSON = str(
    DEBATE_PIPELINE_ROOT / "results" / "single_action_input.json"
)
DEFAULT_OUTPUT_JSON = str(
    DEBATE_PIPELINE_ROOT / "results" / "single_action_output.json"
)
DEFAULT_MODEL_PATH = "Qwen/Qwen3-VL-8B-Instruct"
DEFAULT_SAM2_PREDICTED_BBOX_JSON = "assets/HCSTVG_v2_predicted_bbox_all.json"


@dataclass(frozen=True)
class Interval:
    start: float
    end: float

    def valid(self, min_len: float = 1e-3) -> bool:
        return self.end - self.start >= min_len

    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def mid(self) -> float:
        return (self.start + self.end) / 2.0

    def contains_mid_of(self, other: "Interval") -> bool:
        m = other.mid()
        return self.start - EPS <= m <= self.end + EPS

    def intersect(self, other: "Interval") -> Optional["Interval"]:
        s = max(self.start, other.start)
        e = min(self.end, other.end)
        if e - s <= EPS:
            return None
        return Interval(s, e)

    def clamp_to(self, other: "Interval") -> "Interval":
        s = max(self.start, other.start)
        e = min(self.end, other.end)
        if e - s <= EPS:
            return other
        return Interval(s, e)

    def as_list(self) -> List[float]:
        return [float(self.start), float(self.end)]


def temporal_iou_interval(pred: Interval, gt: Interval) -> float:
    """Compute intersection over union in time, matching exp_*.tiou in subset_0501.json."""
    inter = max(0.0, min(pred.end, gt.end) - max(pred.start, gt.start))
    union = pred.duration() + gt.duration() - inter
    if union <= EPS:
        return 0.0
    return inter / union


def interval_from_gt_fields(sample: Dict[str, Any]) -> Optional[Interval]:
    try:
        if "gt_start" in sample and "gt_end" in sample:
            return Interval(float(sample["gt_start"]), float(sample["gt_end"]))
    except Exception:
        return None
    return None


def compute_tiou_eval_fields(
    sample: Dict[str, Any],
    final_interval: Optional[Interval],
    candidate_i1: Optional[Interval] = None,
    candidate_i2: Optional[Interval] = None,
) -> Dict[str, Optional[float]]:
    gt = interval_from_gt_fields(sample)
    out: Dict[str, Optional[float]] = {
        "tiou_span_1_vs_gt": None,
        "tiou_span_2_vs_gt": None,
        "tiou_final_vs_gt": None,
    }
    if gt is None:
        return out
    if candidate_i1 is None or candidate_i2 is None:
        try:
            c1, c2 = extract_two_spans(sample)
            if candidate_i1 is None:
                candidate_i1 = c1
            if candidate_i2 is None:
                candidate_i2 = c2
        except Exception:
            pass
    if candidate_i1 is not None:
        try:
            out["tiou_span_1_vs_gt"] = temporal_iou_interval(candidate_i1, gt)
        except Exception:
            pass
    if candidate_i2 is not None:
        try:
            out["tiou_span_2_vs_gt"] = temporal_iou_interval(candidate_i2, gt)
        except Exception:
            pass
    if final_interval is not None:
        try:
            out["tiou_final_vs_gt"] = temporal_iou_interval(final_interval, gt)
        except Exception:
            pass
    return out


def _to_interval(x: Any) -> Optional[Interval]:
    if x is None:
        return None
    if isinstance(x, Interval):
        return x
    if isinstance(x, dict):
        for a, b in [("start", "end"), ("s", "t"), ("pred_start", "pred_end")]:
            if a in x and b in x:
                try:
                    return Interval(float(x[a]), float(x[b]))
                except Exception:
                    return None
    if isinstance(x, (list, tuple)) and len(x) >= 2:
        try:
            return Interval(float(x[0]), float(x[1]))
        except Exception:
            return None
    return None


def extract_candidate_spans(sample: Dict[str, Any], min_n: int = 2) -> List[Interval]:
    """
    Extract 2+ candidate spans. Prefer sample['candidates'] list (keeps all entries).
    Falls back to pairwise field names (exactly two).
    """
    candidate_keys = ["candidates", "candidate_spans", "time_spans", "spans", "pred_spans"]
    for k in candidate_keys:
        if k in sample and isinstance(sample[k], list) and len(sample[k]) >= min_n:
            out: List[Interval] = []
            for item in sample[k]:
                iv = _to_interval(item)
                if iv is None or not iv.valid():
                    out = []
                    break
                out.append(iv)
            if len(out) >= min_n:
                return out

    pair_keys = [
        ("exp_0", "exp_30"),
        ("exp_m10", "exp_30"),
        ("span1", "span2"),
        ("time_span1", "time_span2"),
        ("time_span_1", "time_span_2"),
        ("candidate1", "candidate2"),
        ("cand1", "cand2"),
        ("pred_span1", "pred_span2"),
        ("pred_span_1", "pred_span_2"),
    ]
    for k1, k2 in pair_keys:
        if k1 in sample and k2 in sample:
            i1, i2 = _to_interval(sample[k1]), _to_interval(sample[k2])
            if i1 and i2 and i1.valid() and i2.valid():
                return [i1, i2]

    explicit_sets = [
        ("span1_start", "span1_end", "span2_start", "span2_end"),
        ("s1", "t1", "s2", "t2"),
        ("start1", "end1", "start2", "end2"),
        ("pred1_start", "pred1_end", "pred2_start", "pred2_end"),
    ]
    for a, b, c, d in explicit_sets:
        if all(k in sample for k in [a, b, c, d]):
            i1 = Interval(float(sample[a]), float(sample[b]))
            i2 = Interval(float(sample[c]), float(sample[d]))
            if i1.valid() and i2.valid():
                return [i1, i2]

    raise ValueError(
        "Cannot find candidate spans. Supported keys include candidates[], span1/span2, "
        "or span1_start/span1_end/span2_start/span2_end."
    )


def extract_two_spans(sample: Dict[str, Any]) -> Tuple[Interval, Interval]:
    """Backward-compatible: first two candidate spans."""
    spans = extract_candidate_spans(sample, min_n=2)
    return spans[0], spans[1]


def consensus_of_spans(
    spans: List[Interval],
    min_len: float = 1e-3,
) -> Optional[Interval]:
    """Intersection of all spans (k-way consensus)."""
    if not spans:
        return None
    cur: Optional[Interval] = spans[0]
    for sp in spans[1:]:
        if cur is None:
            return None
        cur = cur.intersect(sp)
    if cur is None or not cur.valid(min_len):
        return None
    return cur


def extract_query_and_video(sample: Dict[str, Any]) -> Tuple[str, str]:
    query = sample.get("query") or sample.get("caption") or sample.get("description")
    video_path = sample.get("video_path") or sample.get("video") or sample.get("path")
    if not query:
        raise ValueError("Missing query field.")
    if not video_path:
        raise ValueError("Missing video_path field.")
    return str(query), str(video_path)


def decompose_disputed_regions_n(
    spans: List[Interval],
    min_region_len: float = 0.05,
) -> List[Interval]:
    """
    Disputed = Union \\ Consensus cells: covered by >=1 span but not by all k spans.
    For k=2 this matches the classic XOR / exactly-one definition.
    """
    if len(spans) < 2:
        return []
    k = len(spans)
    pts = sorted({float(p) for sp in spans for p in (sp.start, sp.end)})
    regions: List[Interval] = []
    for a, b in zip(pts[:-1], pts[1:]):
        cell = Interval(a, b)
        if not cell.valid(min_region_len):
            continue
        cover = sum(1 for sp in spans if sp.contains_mid_of(cell))
        if 1 <= cover < k:
            regions.append(cell)
    return regions


def split_disputed_regions_into_clips(
    regions: List[Interval],
    clip_len: float = 2.0,
    min_region_len: float = 0.05,
) -> List[Interval]:
    """
    Split each non-consensus/disputed region into fixed-length atomic clips.
    """
    if clip_len <= 0:
        return list(regions)

    out: List[Interval] = []
    for r in regions:
        if not r.valid(min_region_len):
            continue
        cur = float(r.start)
        while cur < r.end - EPS:
            nxt = min(float(r.end), cur + float(clip_len))
            cell = Interval(cur, nxt)
            if cell.valid(min_region_len):
                out.append(cell)
            cur = nxt
    return out

def reconstruct_final_interval(
    i1: Interval,
    i2: Interval,
    region_decisions: Dict[str, Dict[str, Any]],
    min_region_len: float = 0.5,
    extra_spans: Optional[List[Interval]] = None,
) -> Tuple[Interval, List[Interval], str]:
    """
    Clip-level reconstruction.

    Rule:
    1. Use the intersection of all candidate spans as the anchor consensus region.
    2. Expand left/right only through consecutive included clips adjacent to the consensus.
    """
    spans = [i1, i2] + list(extra_spans or [])
    consensus = consensus_of_spans(spans, min_len=min_region_len)

    if consensus is None:
        chosen = choose_more_compatible_candidate(i1, i2, region_decisions, extra_spans)
        return chosen, [chosen], "fallback_no_consensus_choose_more_compatible_candidate"

    final_start, final_end = consensus.start, consensus.end

    clips: List[Tuple[Interval, Dict[str, Any]]] = []
    for key, dec in region_decisions.items():
        r = interval_from_decision(key, dec)
        if r is None or not r.valid(min_region_len):
            continue
        clips.append((r, dec))

    # Prefer true region coords (not rounded region_key) so boundary clips that
    # abut consensus are classified as left/right, not dropped as "overlap".
    left_clips = [
        (r, dec)
        for r, dec in clips
        if r.end <= consensus.start + EPS
    ]
    right_clips = [
        (r, dec)
        for r, dec in clips
        if r.start >= consensus.end - EPS
    ]

    # Extend each side from the consensus outward through adjacent clips.
    left_clips.sort(key=lambda x: x[0].end, reverse=True)
    cursor = consensus.start
    included_left: List[Interval] = []

    for r, dec in left_clips:
        if abs(r.end - cursor) > 1e-3:
            continue

        if bool(dec.get("include_region", False)):
            final_start = r.start
            cursor = r.start
            included_left.append(r)
        else:
            break

    right_clips.sort(key=lambda x: x[0].start)
    cursor = consensus.end
    included_right: List[Interval] = []

    for r, dec in right_clips:
        if abs(r.start - cursor) > 1e-3:
            continue

        if bool(dec.get("include_region", False)):
            final_end = r.end
            cursor = r.end
            included_right.append(r)
        else:
            break

    final_interval = Interval(final_start, final_end)

    components = (
        list(reversed(included_left))
        + [consensus]
        + included_right
    )
    components = merge_intervals(components)

    return final_interval, components, "anchored_contiguous_clip_expansion"


def include_net_score(span: Interval, region_decisions: Dict[str, Dict[str, Any]]) -> float:
    """Sum affirmative minus negative scores over the disputed regions covered by the span."""
    score = 0.0
    for key, dec in region_decisions.items():
        region = interval_from_decision(key, dec)
        if region is None:
            continue
        mid = region.mid()
        if span.start - EPS <= mid <= span.end + EPS:
            score += float(dec.get("affirmative_score", 0.0)) - float(dec.get("negative_score", 0.0))
    return score


def reconstruct_final_with_span_pick(
    i1: Interval,
    i2: Interval,
    region_decisions: Dict[str, Dict[str, Any]],
    min_region_len: float = 0.5,
    extra_spans: Optional[List[Interval]] = None,
) -> Tuple[Interval, List[Interval], str]:
    """Reconstruct the interval, then choose the reconstructed or candidate span with the highest net inclusion score."""
    spans = [i1, i2] + list(extra_spans or [])
    if not region_decisions:
        mid = Interval(
            sum(s.start for s in spans) / len(spans),
            sum(s.end for s in spans) / len(spans),
        )
        return mid, [mid], "no_dispute"

    final_interval, components, mode = reconstruct_final_interval(
        i1, i2, region_decisions, min_region_len=min_region_len, extra_spans=extra_spans
    )
    best = max([final_interval] + spans, key=lambda c: include_net_score(c, region_decisions))
    if best is final_interval:
        return final_interval, components, mode
    return best, [best], mode + "+span_pick"


def choose_more_compatible_candidate(
    i1: Interval,
    i2: Interval,
    region_decisions: Dict[str, Dict[str, Any]],
    extra_spans: Optional[List[Interval]] = None,
) -> Interval:
    """
    Score each original candidate according to region decisions:
    - If candidate contains a disputed region, it agrees with Affirmative/include.
    - If candidate excludes a disputed region, it agrees with Negative/exclude.
    """
    spans = [i1, i2] + list(extra_spans or [])
    scores = [0.0] * len(spans)
    for key, dec in region_decisions.items():
        region = interval_from_decision(key, dec)
        if region is None:
            continue
        aff = float(dec.get("affirmative_score", 0.0))
        neg = float(dec.get("negative_score", 0.0))
        for index, span in enumerate(spans):
            scores[index] += aff if span.contains_mid_of(region) else neg
    # max keeps the first input in a tie.
    return spans[max(range(len(spans)), key=scores.__getitem__)]


def merge_intervals(intervals: List[Interval], gap_tol: float = 1e-4) -> List[Interval]:
    if not intervals:
        return []
    intervals = sorted(intervals, key=lambda x: x.start)
    merged = [intervals[0]]
    for cur in intervals[1:]:
        last = merged[-1]
        if cur.start - last.end <= gap_tol:
            merged[-1] = Interval(last.start, max(last.end, cur.end))
        else:
            merged.append(cur)
    return merged


def region_key(region: Interval) -> str:
    return f"{region.start:.3f}-{region.end:.3f}"


def parse_region_key(key: str) -> Optional[Interval]:
    m = re.match(r"^([0-9.\-]+)-([0-9.\-]+)$", key)
    if not m:
        return None
    try:
        return Interval(float(m.group(1)), float(m.group(2)))
    except Exception:
        return None


def interval_from_decision(
    key: str,
    dec: Optional[Dict[str, Any]] = None,
) -> Optional[Interval]:
    """Prefer true ``region`` coords over rounded ``region_key`` geometry.

    ``region_key`` is only a stable dict index (3-decimal string). Using it as
    geometry can push a consensus-abutting clip slightly past the boundary and
    break contiguous expansion (false adjacency_break).
    """
    if isinstance(dec, dict):
        reg = dec.get("region")
        if isinstance(reg, (list, tuple)) and len(reg) >= 2:
            try:
                return Interval(float(reg[0]), float(reg[1]))
            except (TypeError, ValueError):
                pass
    return parse_region_key(key)


@dataclass
class Evidence:
    side: str  # affirmative / negative
    evidence_id: str
    time_span: Interval
    evidence_type: str
    visual_fact: str
    reasoning: str
    raw: Dict[str, Any]


@dataclass
class EvidenceScore:
    side: str
    evidence_id: str
    time_span: List[float]
    evidence_type: str
    visual_fact: str
    reasoning: str
    video_score: float
    text_score: float
    score: float
    video_judgments: List[Dict[str, Any]]
    text_judgment: Dict[str, Any]
