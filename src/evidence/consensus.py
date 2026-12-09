"""Construct temporal continuity intervals and sample evidence around consensus."""
from __future__ import annotations

from typing import List, Optional, Tuple

from .intervals import EPS, Interval
from .video_media import sample_times


def extend_toward_consensus(
    clip: Interval,
    consensus: Optional[Interval],
    *,
    extend_sec: float = 2.0,
    video_duration: float,
) -> Interval:
    """Extend the disputed clip toward the consensus interval by extend_sec for the video judge."""
    full = Interval(0.0, float(video_duration))
    clip = clip.clamp_to(full)
    ext = max(0.0, float(extend_sec))

    if consensus is None or not consensus.valid():
        s = max(full.start, clip.start - ext * 0.5)
        e = min(full.end, clip.end + ext * 0.5)
        return Interval(s, e).clamp_to(full)

    cons = consensus.clamp_to(full)
    clip_mid = clip.mid()
    if clip_mid >= cons.end - EPS:
        s = max(full.start, clip.start - ext)
        e = clip.end
    elif clip_mid <= cons.start + EPS:
        s = clip.start
        e = min(full.end, clip.end + ext)
    else:
        to_left = abs(clip.start - cons.end)
        to_right = abs(clip.end - cons.start)
        if to_left <= to_right:
            s = max(full.start, clip.start - ext)
            e = clip.end
        else:
            s = clip.start
            e = min(full.end, clip.end + ext)

    return Interval(s, e).clamp_to(full)


def continuity_bridge_interval(
    clip: Interval,
    consensus: Interval,
    *,
    min_span_sec: float = 2.0,
    video_duration: float,
) -> Optional[Interval]:
    """Bridge the disputed clip and the consensus boundary for continuity scoring.

    For a clip to the right of consensus, use [consensus.end, clip.end],
    including any gap. For a clip to the left, use [clip.start, consensus.start].
    If the intervals touch and the bridge is too short, extend it into consensus
    to reach min_span_sec. The bridge tests continuity independently of the query.
    """
    full = Interval(0.0, float(video_duration))
    clip = clip.clamp_to(full)
    cons = consensus.clamp_to(full)
    span = max(0.0, float(min_span_sec))

    if clip.start >= cons.end - EPS:
        start, end = cons.end, clip.end
    elif clip.end <= cons.start + EPS:
        start, end = clip.start, cons.start
    else:
        to_left = abs(clip.start - cons.end)
        to_right = abs(clip.end - cons.start)
        if to_left <= to_right:
            start, end = cons.end, clip.end
        else:
            start, end = clip.start, cons.start

    bridge = Interval(start, end).clamp_to(full)
    if not bridge.valid():
        return None

    if bridge.duration() < span:
        if clip.start >= cons.end - EPS:
            start = max(cons.start, end - span)
        elif clip.end <= cons.start + EPS:
            end = min(cons.end, start + span)
        else:
            if end == clip.end:
                start = max(cons.start, end - span)
            else:
                end = min(cons.end, start + span)
        bridge = Interval(start, end).clamp_to(full)

    return bridge if bridge.valid() else None

# Keep the legacy name for compatibility.
def evidence_image_interval(
    clip: Interval,
    consensus: Optional[Interval],
    *,
    consensus_context_sec: float = 2.0,
    video_duration: float,
) -> Interval:
    """Return the continuity bridge for evidence-image logging, falling back to the clip."""
    full = Interval(0.0, float(video_duration))
    clip = clip.clamp_to(full)

    if consensus is None or not consensus.valid():
        s = max(full.start, clip.start - consensus_context_sec * 0.5)
        e = min(full.end, clip.end + consensus_context_sec * 0.5)
        return Interval(s, e).clamp_to(full)

    bridge = continuity_bridge_interval(
        clip,
        consensus,
        min_span_sec=consensus_context_sec,
        video_duration=video_duration,
    )
    if bridge is None:
        return clip.clamp_to(full)
    return bridge


def sample_times_fixed_fps(
    interval: Interval,
    fps: float,
    video_duration: float,
    max_frames: Optional[int] = None,
) -> List[float]:
    """Sample the interval at a fixed frame rate, capped at max_frames when supplied."""
    s = max(0.0, min(float(video_duration), interval.start))
    e = max(0.0, min(float(video_duration), interval.end))
    if e - s <= EPS:
        return [max(0.0, min(float(video_duration), (s + e) / 2.0))]

    step = 1.0 / max(float(fps), 0.25)
    times: List[float] = []
    t = s + 0.5 * step
    while t < e - EPS:
        times.append(t)
        if max_frames is not None and len(times) >= int(max_frames):
            break
        t += step
    if not times:
        times = [max(s, min(e, (s + e) / 2.0))]
    return times


def _in_interval(t: float, iv: Interval) -> bool:
    return iv.start - EPS <= t <= iv.end + EPS


def sample_evidence_times(
    clip: Interval,
    consensus: Optional[Interval],
    *,
    n_clip_frames: int,
    n_consensus_frames: int,
    consensus_context_sec: float,
    consensus_context_fps: float,
    video_duration: float,
) -> Tuple[List[float], List[float], Optional[Interval]]:
    """Return clip times, bridge times outside the clip, and the continuity bridge.

    Sample n_clip + n_consensus frames across the bridge at the requested rate
    and ensure that the disputed clip itself has evenly spaced samples.
    """
    clip_times = sample_times(clip, k=n_clip_frames, video_duration=video_duration)

    bridge: Optional[Interval] = None
    bridge_only_times: List[float] = []
    if consensus is None or not consensus.valid():
        return clip_times, bridge_only_times, None

    bridge = continuity_bridge_interval(
        clip,
        consensus,
        min_span_sec=consensus_context_sec,
        video_duration=video_duration,
    )
    if bridge is None:
        return clip_times, bridge_only_times, None

    total_cap = max(1, int(n_clip_frames) + int(n_consensus_frames))
    bridge_all = sample_times_fixed_fps(
        bridge,
        fps=consensus_context_fps,
        video_duration=video_duration,
        max_frames=total_cap,
    )
    if len(bridge_all) < total_cap:
        extra = sample_times(bridge, k=total_cap, video_duration=video_duration)
        for t in extra:
            if all(abs(t - x) > 0.02 for x in bridge_all):
                bridge_all.append(t)
            if len(bridge_all) >= total_cap:
                break
        bridge_all = sorted(bridge_all)[:total_cap]

    for t in bridge_all:
        if not _in_interval(t, clip):
            bridge_only_times.append(t)

    return clip_times, bridge_only_times, bridge


def merged_evidence_times(
    clip: Interval,
    consensus: Optional[Interval],
    *,
    n_clip_frames: int,
    n_consensus_frames: int,
    consensus_context_sec: float,
    consensus_context_fps: float,
    video_duration: float,
) -> Tuple[List[float], Optional[Interval], Optional[Interval]]:
    clip_t, bridge_t, bridge = sample_evidence_times(
        clip,
        consensus,
        n_clip_frames=n_clip_frames,
        n_consensus_frames=n_consensus_frames,
        consensus_context_sec=consensus_context_sec,
        consensus_context_fps=consensus_context_fps,
        video_duration=video_duration,
    )
    ev_win = evidence_image_interval(
        clip,
        consensus,
        consensus_context_sec=consensus_context_sec,
        video_duration=video_duration,
    )
    merged = sorted(set(clip_t + bridge_t), key=lambda x: x)
    return merged, ev_win, bridge
