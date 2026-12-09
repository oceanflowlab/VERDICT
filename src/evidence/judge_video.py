"""Build judge MP4s with red subject ellipses and stars on frames sampled within the disputed clip."""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from .intervals import Interval
from .score_io import sam2_bbox_xyxy_at_fid
from .video_media import (
    VideoMeta,
    annotate_frame,
    read_frame,
    resolve_evidence_subject_bbox,
    sample_times,
    time_to_fid,
)
from overlays import bbox_to_ellipse_params_from_bbox, draw_ellipse_on_frame

from . import get_debate_tmpdir

from .consensus import evidence_image_interval, merged_evidence_times


@dataclass
class BuiltJudgeVideo:
    path: str
    window: Interval
    clip: Interval
    consensus: Optional[Interval]
    fps_used: float
    n_frames: int
    starred_fids: List[int]
    is_temporary: bool


def _ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def _open_ffmpeg_h264_writer(path: str, width: int, height: int, fps: float) -> subprocess.Popen:
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        f"{fps:.6f}",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-an",
        path,
    ]
    return subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )


def _close_ffmpeg_h264_writer(proc: subprocess.Popen, path_for_log: str = "") -> None:
    if proc.stdin:
        try:
            proc.stdin.close()
        except BrokenPipeError:
            pass
    err_bytes = b""
    if proc.stderr:
        try:
            err_bytes = proc.stderr.read()
        except Exception:
            err_bytes = b""
        finally:
            proc.stderr.close()
    proc.wait()
    if proc.returncode != 0:
        err = err_bytes.decode("utf-8", errors="replace")
        raise RuntimeError(
            f"ffmpeg H.264 encode failed ({path_for_log}): {err.strip()[:400]}"
        )

_DIM4_1080P_MAX_FRAMES = 6


def _is_1080p_meta(meta: VideoMeta) -> bool:
    return int(meta.width) >= 1920 and int(meta.height) >= 1080


def _subsample_sorted_times(times: Sequence[float], max_frames: int) -> List[float]:
    if len(times) <= max_frames:
        return list(times)
    n = len(times)
    if max_frames <= 1:
        return [times[n // 2]]
    out: List[float] = []
    for i in range(max_frames):
        idx = int(round(i * (n - 1) / (max_frames - 1)))
        t = times[idx]
        if not out or t != out[-1]:
            out.append(t)
    return out


def _dim4_sampling_for_meta(
    meta: VideoMeta,
    n_clip_frames: int,
    n_consensus_frames: int,
) -> Tuple[int, int, Optional[int]]:
    """At 1080p, halve the clip and consensus samples and send at most six frames to the dimension-4 evidence step."""
    n_clip = max(1, int(n_clip_frames))
    n_cons = max(1, int(n_consensus_frames))
    if not _is_1080p_meta(meta):
        return n_clip, n_cons, None
    return max(1, n_clip // 2), max(1, n_cons // 2), _DIM4_1080P_MAX_FRAMES


def _starred_fids_for_clip(
    clip: Interval,
    meta: VideoMeta,
    n_star_samples: int,
) -> Set[int]:
    """Sample evidence frames evenly within the disputed clip and mark them with a star."""
    times = sample_times(clip, k=n_star_samples, video_duration=meta.duration)
    return {time_to_fid(t, meta) for t in times}


def _in_disputed_clip(t_sec: float, clip: Interval) -> bool:
    return clip.start - 1e-3 <= t_sec <= clip.end + 1e-3


def _draw_prominent_star(frame_bgr: np.ndarray) -> np.ndarray:
    """Draw a large bright yellow star with a black outline in the lower-right corner."""
    out = frame_bgr.copy()
    h, w = out.shape[:2]
    scale = max(h, w) / 720.0
    font_scale = 4.2 * scale
    thickness_fill = max(7, int(10 * scale))
    thickness_outline = thickness_fill + max(4, int(5 * scale))
    box = int(max(100, min(h, w) * 0.14))

    x0, y0 = w - box - 6, h - box - 6
    x1, y1 = w - 6, h - 6
    overlay = out.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.72, out, 0.28, 0, out)
    cv2.rectangle(out, (x0, y0), (x1, y1), (0, 255, 255), max(2, int(3 * scale)))

    org = (x0 + int(box * 0.22), y1 - int(box * 0.12))
    cv2.putText(
        out, "*", org, cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0),
        thickness_outline, cv2.LINE_AA,
    )
    cv2.putText(
        out, "*", org, cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 255, 255),
        thickness_fill, cv2.LINE_AA,
    )
    return out


def _draw_red_ellipse(
    frame_bgr: np.ndarray,
    sam2_row: Optional[Sequence[Any]],
    fid: int,
) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    out = frame_bgr.copy()
    if not sam2_row:
        return out
    bbox = sam2_bbox_xyxy_at_fid(sam2_row, fid, w, h)
    if bbox is None:
        return out
    ep = bbox_to_ellipse_params_from_bbox(bbox, w, h)
    if ep is not None:
        draw_ellipse_on_frame(out, ep, color=(0, 0, 255), thickness=2)
    return out


def _draw_disputed_clip_frame(
    frame_bgr: np.ndarray,
    clip: Interval,
    t_sec: float,
) -> np.ndarray:
    """Mark every disputed-clip frame with a top banner, cyan border, and star."""
    out = frame_bgr.copy()
    h, w = out.shape[:2]
    scale = max(h, w) / 720.0
    border = max(3, int(4 * scale))
    cv2.rectangle(out, (border, border), (w - border - 1, h - border - 1), (0, 255, 255), border)

    label = f"t={t_sec:.2f}s | DISPUTED (non-consensus) [{clip.start:.2f},{clip.end:.2f}] *"
    cv2.rectangle(out, (8, 8), (min(w - 8, 8 + 10 * len(label)), 52), (0, 0, 0), -1)
    cv2.putText(
        out, label, (14, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.62 * scale,
        (0, 255, 255), max(2, int(2 * scale)), cv2.LINE_AA,
    )
    return _draw_prominent_star(out)


def _draw_context_bar(
    frame_bgr: np.ndarray,
    window: Interval,
    clip: Interval,
    consensus: Optional[Interval],
    t_sec: float,
) -> np.ndarray:
    out = frame_bgr.copy()
    h, w = out.shape[:2]
    cons_txt = (
        f"consensus [{consensus.start:.2f},{consensus.end:.2f}]"
        if consensus is not None
        else "consensus N/A"
    )
    label = (
        f"t={t_sec:.2f}s | CONTEXT (consensus side) | judge [{window.start:.2f},{window.end:.2f}] | "
        f"disputed [{clip.start:.2f},{clip.end:.2f}] | {cons_txt}"
    )
    cv2.rectangle(out, (8, 8), (min(w - 8, 8 + 9 * len(label)), 52), (0, 0, 0), -1)
    cv2.putText(out, label, (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)
    return out


def build_judge_video_mp4(
    video_path: str,
    meta: VideoMeta,
    window: Interval,
    clip: Interval,
    consensus: Optional[Interval],
    sam2_row: Optional[Sequence[Any]],
    *,
    output_path: Optional[str] = None,
    export_fps: Optional[float] = None,
    frame_cache: Optional[Any] = None,
) -> BuiltJudgeVideo:
    """Export the frames in [window.start, window.end] as an annotated MP4.

    Draw a red subject ellipse when a SAM2 box exists. Mark disputed frames with
    a cyan border, DISPUTED banner, and lower-right star. Give the remaining
    frames a CONTEXT banner and no star.
    """
    fps_out = float(export_fps if export_fps is not None else meta.fps)
    if fps_out <= 0:
        fps_out = 2.0

    fid_start, fid_end = (time_to_fid(t, meta) for t in (window.start, window.end))
    if fid_end < fid_start:
        fid_start, fid_end = fid_end, fid_start

    clip_fids_in_window: List[int] = []

    tmp = output_path is None
    if tmp:
        scratch = get_debate_tmpdir()
        fd, output_path = tempfile.mkstemp(
            suffix=".mp4", prefix="tc_judge_", dir=scratch
        )
        os.close(fd)

    assert output_path is not None
    parent = os.path.dirname(os.path.abspath(output_path))
    if parent:
        os.makedirs(parent, exist_ok=True)

    use_ffmpeg = _ffmpeg_available()
    if not use_ffmpeg:
        import warnings

        warnings.warn(
            "ffmpeg 未找到，Judge MP4 将用 OpenCV mp4v 编码，浏览器可能无法播放；请安装 ffmpeg",
            stacklevel=2,
        )
    cv_writer: Optional[cv2.VideoWriter] = None
    ff_writer: Optional[subprocess.Popen] = None
    n_written = 0

    try:
        for fid in range(fid_start, fid_end + 1):
            frame, fid_used = read_frame(video_path, fid, frame_cache=frame_cache)
            t_sec = fid_used / meta.fps
            in_clip = _in_disputed_clip(t_sec, clip)
            vis = _draw_red_ellipse(frame, sam2_row, fid_used)
            if in_clip:
                vis = _draw_disputed_clip_frame(vis, clip, t_sec)
                clip_fids_in_window.append(fid_used)
            else:
                vis = _draw_context_bar(vis, window, clip, consensus, t_sec)

            if cv_writer is None and ff_writer is None:
                h, w = vis.shape[:2]
                if use_ffmpeg:
                    ff_writer = _open_ffmpeg_h264_writer(output_path, w, h, fps_out)
                else:
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    cv_writer = cv2.VideoWriter(output_path, fourcc, fps_out, (w, h))

            if ff_writer is not None and ff_writer.stdin is not None:
                ff_writer.stdin.write(vis.tobytes())
            elif cv_writer is not None:
                cv_writer.write(vis)
            n_written += 1
    finally:
        if cv_writer is not None:
            cv_writer.release()
        if ff_writer is not None:
            _close_ffmpeg_h264_writer(ff_writer, path_for_log=output_path)

    if n_written == 0:
        raise RuntimeError(f"No frames written for judge video: {output_path}")

    return BuiltJudgeVideo(
        path=output_path,
        window=window,
        clip=clip,
        consensus=consensus,
        fps_used=fps_out,
        n_frames=n_written,
        starred_fids=sorted(set(clip_fids_in_window)),
        is_temporary=tmp,
    )


def build_evidence_generation_images(
    sample: Dict[str, Any],
    video_path: str,
    meta: VideoMeta,
    clip: Interval,
    consensus: Optional[Interval],
    *,
    n_clip_frames: int,
    n_consensus_frames: int,
    consensus_context_sec: float,
    consensus_context_fps: float = 2.0,
    frame_cache: Optional[Any] = None,
    sam2_bbox_row: Optional[Sequence[Any]] = None,
) -> Tuple[List[Any], List[Dict[str, Any]], Interval]:
    """Return PIL images, frame metadata, and the evidence window.

    Sample the disputed clip and the adjacent consensus band at a fixed frame
    rate. Prefer sam2_bbox_row for the subject ellipse (SAM2 or supervised union).
    """
    from PIL import Image

    n_clip, n_cons, max_total = _dim4_sampling_for_meta(
        meta, n_clip_frames, n_consensus_frames
    )
    times, ev_win, cons_band = merged_evidence_times(
        clip,
        consensus,
        n_clip_frames=n_clip,
        n_consensus_frames=n_cons,
        consensus_context_sec=consensus_context_sec,
        consensus_context_fps=consensus_context_fps,
        video_duration=meta.duration,
    )
    if max_total is not None and len(times) > max_total:
        times = _subsample_sorted_times(times, max_total)
    clip_star_fids = _starred_fids_for_clip(clip, meta, n_clip)

    images: List[Any] = []
    infos: List[Dict[str, Any]] = []
    for t in times:
        fid_req = time_to_fid(t, meta)
        frame, fid = read_frame(video_path, fid_req, frame_cache=frame_cache)
        in_clip = clip.start - 1e-3 <= t <= clip.end + 1e-3
        in_bridge = cons_band is not None and cons_band.start - 1e-3 <= t <= cons_band.end + 1e-3
        in_consensus = (
            consensus is not None
            and consensus.start - 1e-3 <= t <= consensus.end + 1e-3
        )
        in_gap = in_bridge and not in_clip and not in_consensus
        in_cons_tail = in_bridge and in_consensus and not in_clip
        mark_star = in_clip and fid in clip_star_fids
        h, w = frame.shape[:2]
        bbox = resolve_evidence_subject_bbox(
            sample, fid, meta, sam2_bbox_row, frame_w=w, frame_h=h
        )
        pil: Image.Image = annotate_frame(
            frame,
            timestamp=t,
            region=clip,
            bbox=bbox,
            mark_star=mark_star,
        )
        if mark_star:
            role = "disputed_clip_sample"
        elif in_clip:
            role = "disputed_clip"
        elif in_gap:
            role = "continuity_gap"
        elif in_cons_tail:
            role = "continuity_consensus_tail"
        elif in_bridge:
            role = "continuity_bridge"
        else:
            role = "other"
        images.append(pil)
        infos.append(
            {
                "time": t,
                "fid": fid,
                "role": role,
                "has_subject_bbox": bbox is not None,
                "in_disputed_clip": in_clip,
                "in_continuity_bridge": in_bridge,
                "in_gap_after_consensus": in_gap,
                "is_starred_sample": mark_star,
                "evidence_window": ev_win.as_list(),
                "continuity_bridge": cons_band.as_list() if cons_band else None,
            }
        )
    return images, infos, ev_win
