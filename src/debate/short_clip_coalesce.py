"""Merge short disputed clips with their neighbors and include isolated short clips automatically."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

from evidence.intervals import EPS, Interval


@dataclass(frozen=True)
class ShortClipCoalescePlan:
    """Partition coalesced clips by whether they require a debate."""
    debate_clips: List[Interval]
    auto_include_clips: List[Interval]
    atomic_clips: List[Interval]
    n_merges: int


def _adjacent(a: Interval, b: Interval, tol: float) -> bool:
    return abs(a.end - b.start) <= tol or abs(b.end - a.start) <= tol


def coalesce_short_disputed_clips(
    clips: List[Interval],
    short_max_len: float = 0.2,
    adjacency_tol: float = 1e-3,
) -> ShortClipCoalescePlan:
    """Merge adjacent disputed clips when either is at most short_max_len long.

    Repeat until no further merge is possible. Send the merged clips to debate
    and include isolated short clips automatically.
    """
    if not clips:
        return ShortClipCoalescePlan([], [], [], 0)

    atomic = sorted(clips, key=lambda c: (c.start, c.end))
    working = list(atomic)
    n_merges = 0
    changed = True
    while changed:
        changed = False
        nxt: List[Interval] = []
        i = 0
        while i < len(working):
            if i + 1 < len(working):
                a, b = working[i], working[i + 1]
                if _adjacent(a, b, adjacency_tol):
                    short_a = a.duration() <= short_max_len + EPS
                    short_b = b.duration() <= short_max_len + EPS
                    if short_a or short_b:
                        merged = Interval(min(a.start, b.start), max(a.end, b.end))
                        nxt.append(merged)
                        i += 2
                        n_merges += 1
                        changed = True
                        continue
            nxt.append(working[i])
            i += 1
        working = nxt

    debate: List[Interval] = []
    auto_include: List[Interval] = []
    for clip in working:
        if clip.duration() <= short_max_len + EPS:
            auto_include.append(clip)
        else:
            debate.append(clip)

    return ShortClipCoalescePlan(
        debate_clips=debate,
        auto_include_clips=auto_include,
        atomic_clips=atomic,
        n_merges=n_merges,
    )
