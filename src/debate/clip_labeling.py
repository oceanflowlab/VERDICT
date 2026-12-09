"""Label each two-second disputed clip with its sub-event."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from evidence.intervals import EPS, Interval, region_key


def find_covering_segment(
    disputed: Interval,
    segmentation: List[Dict[str, Any]],
) -> Optional[int]:
    """Return the index of the sub-event with the longest overlap with the disputed clip."""
    best_idx: Optional[int] = None
    best_overlap = 0.0
    for seg in segmentation:
        seg_interval = Interval(float(seg["start"]), float(seg["end"]))
        overlap = seg_interval.intersect(disputed)
        if overlap is None:
            continue
        overlap_dur = overlap.duration()
        if overlap_dur > best_overlap:
            best_overlap = overlap_dur
            best_idx = int(seg["sub_event_index"])
    return best_idx


def clip_owner_agent_index(
    clip: Interval,
    *spans: Interval,
) -> int:
    """
    Owner index among candidate spans.
    Prefer exclusive owner (exactly one covers mid). If 2-of-k cover (3-way disputed),
    pick the covering span with smallest duration (tighter claim).
    """
    if len(spans) < 2:
        raise ValueError("need at least two spans for owner assignment")
    m = clip.mid()
    covering = [
        i for i, sp in enumerate(spans)
        if sp.start - EPS <= m <= sp.end + EPS
    ]
    if len(covering) == 1:
        return covering[0]
    if len(covering) >= 2:
        return min(covering, key=lambda i: spans[i].duration())
    raise ValueError(
        f"clip {clip.as_list()} not owned by any candidate; check decompose/split logic."
    )


@dataclass
class ClipDebateMeta:
    clip: Interval
    region_key: str
    owner_agent_index: int
    owner_agent_label: str
    sub_event_index: Optional[int]
    debate_query: str
    source_agent: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "region": self.clip.as_list(),
            "region_key": self.region_key,
            "owner_agent_index": self.owner_agent_index,
            "owner_agent_label": self.owner_agent_label,
            "sub_event_index": self.sub_event_index,
            "debate_query": self.debate_query,
            "source_agent": self.source_agent,
        }


def resolve_debate_query(
    sub_event_index: Optional[int],
    sub_events: Sequence[str],
    fallback_query: str,
) -> str:
    if sub_event_index is None:
        return fallback_query
    if 0 <= sub_event_index < len(sub_events):
        return str(sub_events[sub_event_index]).strip() or fallback_query
    return fallback_query


def agent_labels(candidate_labels: Optional[Sequence[str]], count: int) -> List[str]:
    labels = list(candidate_labels or [])
    labels.extend(f"agent_{i}" for i in range(len(labels), count))
    return labels


def build_clip_debate_metadata(
    disputed_clips: List[Interval],
    i1: Interval,
    i2: Interval,
    segmentation_b: List[Dict[str, Any]],
    segmentation_c: List[Dict[str, Any]],
    sub_events: Sequence[str],
    original_query: str,
    candidate_labels: Optional[Sequence[str]] = None,
    extra_spans: Optional[Sequence[Interval]] = None,
    extra_segmentations: Optional[Sequence[List[Dict[str, Any]]]] = None,
) -> List[ClipDebateMeta]:
    spans: List[Interval] = [i1, i2] + list(extra_spans or [])
    labels = agent_labels(candidate_labels, len(spans))
    segs: List[List[Dict[str, Any]]] = [segmentation_b, segmentation_c]
    if extra_segmentations:
        segs.extend(list(extra_segmentations))
    while len(segs) < len(spans):
        segs.append([])
    out: List[ClipDebateMeta] = []

    for clip in disputed_clips:
        owner = clip_owner_agent_index(clip, *spans)
        seg_list = segs[owner]
        label_idx = find_covering_segment(clip, seg_list)
        debate_q = resolve_debate_query(label_idx, sub_events, original_query)
        agent_label = labels[owner] if owner < len(labels) else f"agent_{owner}"

        out.append(
            ClipDebateMeta(
                clip=clip,
                region_key=region_key(clip),
                owner_agent_index=owner,
                owner_agent_label=agent_label,
                sub_event_index=label_idx,
                debate_query=debate_q,
                source_agent=agent_label,
            )
        )
    return out
