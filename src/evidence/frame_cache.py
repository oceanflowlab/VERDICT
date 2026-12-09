"""Read all requested frame IDs for a clip through one VideoCapture handle."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .consensus import extend_toward_consensus, merged_evidence_times
from .intervals import Interval
from .video_media import VideoMeta, sample_times, time_to_fid


@dataclass
class ClipFrameCache:
    video_path: str
    meta: VideoMeta
    _by_request: Dict[int, Tuple[np.ndarray, int]]

    @classmethod
    def build(
        cls,
        video_path: str,
        meta: VideoMeta,
        fids: Sequence[int],
        *,
        max_fid_backtrack: int = 64,
    ) -> "ClipFrameCache":
        unique = sorted(
            {max(0, min(meta.total_frames - 1, int(f))) for f in fids}
        )
        by_request: Dict[int, Tuple[np.ndarray, int]] = {}
        if not unique:
            return cls(video_path, meta, by_request)

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")
        back = max(0, int(max_fid_backtrack))
        try:
            for fid_req in unique:
                lower = max(0, fid_req - back)
                frame: Optional[np.ndarray] = None
                fid_used = fid_req
                last_tried = fid_req
                for cur in range(fid_req, lower - 1, -1):
                    last_tried = cur
                    cap.set(cv2.CAP_PROP_POS_FRAMES, cur)
                    ok, fr = cap.read()
                    if ok and fr is not None:
                        frame = fr.copy()
                        fid_used = cur
                        break
                if frame is None:
                    raise RuntimeError(
                        f"Cannot read frame fid={fid_req} from {video_path} "
                        f"(tried fids {fid_req} down to {last_tried})"
                    )
                by_request[fid_req] = (frame, fid_used)
        finally:
            cap.release()
        return cls(video_path, meta, by_request)

    def get(self, fid: int, max_fid_backtrack: int = 64) -> Tuple[np.ndarray, int]:
        fid0 = max(0, min(self.meta.total_frames - 1, int(fid)))
        hit = self._by_request.get(fid0)
        if hit is not None:
            return hit[0].copy(), hit[1]
        from .video_media import read_frame

        return read_frame(self.video_path, fid0, max_fid_backtrack=max_fid_backtrack)

    def __len__(self) -> int:
        return len(self._by_request)


def collect_debate_clip_fids(
    clip: Interval,
    consensus: Optional[Interval],
    meta: VideoMeta,
    args: argparse.Namespace,
    *,
    skip_dim4: bool = False,
) -> List[int]:
    """Collect the frame IDs a clip’s debate may read, before deduplication."""
    fids: set[int] = set()
    gen_k = int(getattr(args, "gen_frames_per_region", 8))
    verify_k = int(getattr(args, "verify_frames_per_evidence", 4))
    extend_sec = float(getattr(args, "judge_extend_sec", 2.0))

    for t in sample_times(clip, k=gen_k, video_duration=meta.duration):
        fids.add(time_to_fid(t, meta))

    for t in sample_times(clip, k=verify_k, video_duration=meta.duration):
        fids.add(time_to_fid(t, meta))

    if skip_dim4:
        return sorted(fids)

    times, _, _ = merged_evidence_times(
        clip,
        consensus,
        n_clip_frames=int(getattr(args, "gen_frames_in_clip", 6)),
        n_consensus_frames=int(getattr(args, "gen_frames_in_consensus", 4)),
        consensus_context_sec=float(getattr(args, "evidence_consensus_context_sec", 2.0)),
        consensus_context_fps=float(getattr(args, "evidence_consensus_context_fps", 2.0)),
        video_duration=meta.duration,
    )
    for t in times:
        fids.add(time_to_fid(t, meta))

    judge_window = extend_toward_consensus(
        clip, consensus, extend_sec=extend_sec, video_duration=meta.duration
    )
    fid_start, fid_end = (time_to_fid(t, meta) for t in (judge_window.start, judge_window.end))
    if fid_end < fid_start:
        fid_start, fid_end = fid_end, fid_start
    for fid in range(fid_start, fid_end + 1):
        fids.add(fid)

    return sorted(fids)


def build_debate_clip_frame_cache(
    video_path: str,
    meta: VideoMeta,
    clip: Interval,
    consensus: Optional[Interval],
    args: argparse.Namespace,
) -> ClipFrameCache:
    fids = collect_debate_clip_fids(
        clip,
        consensus,
        meta,
        args,
        skip_dim4=bool(getattr(args, "skip_dim4_tc", False)),
    )
    return ClipFrameCache.build(video_path, meta, fids)
