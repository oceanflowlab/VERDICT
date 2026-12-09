"""Read video metadata and frames, draw overlays, and prepare SAM2-annotated judge images."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

from overlays import (
    bbox_to_ellipse_params_from_bbox,
    draw_ellipse_on_frame,
)

from .intervals import Interval
from .score_io import sam2_bbox_xyxy_at_fid

@dataclass
class VideoMeta:
    fps: float
    total_frames: int
    duration: float
    width: int
    height: int


def get_video_meta(video_path: str) -> VideoMeta:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    if fps <= 0 or total <= 0:
        raise RuntimeError(f"Invalid video metadata: fps={fps}, total_frames={total}, path={video_path}")
    return VideoMeta(fps=fps, total_frames=total, duration=total / fps, width=width, height=height)


def time_to_fid(t: float, meta: VideoMeta) -> int:
    fid = int(round(float(t) * meta.fps))
    return max(0, min(meta.total_frames - 1, fid))


def read_frame(
    video_path: str,
    fid: int,
    max_fid_backtrack: int = 64,
    frame_cache: Optional[Any] = None,
) -> Tuple[np.ndarray, int]:
    """Seek to a frame, retrying earlier frame IDs if OpenCV fails to decode it.

    This handles inaccurate frame counts and imprecise seeks near the end of
    MKV files. Return the BGR frame and the frame ID actually decoded.
    """
    if frame_cache is not None:
        return frame_cache.get(fid, max_fid_backtrack=max_fid_backtrack)

    fid0 = int(fid)
    back = max(0, int(max_fid_backtrack))
    lower = max(0, fid0 - back)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    try:
        last_tried = fid0
        for cur in range(fid0, lower - 1, -1):
            last_tried = cur
            cap.set(cv2.CAP_PROP_POS_FRAMES, cur)
            ok, frame = cap.read()
            if ok and frame is not None:
                return frame, cur
        raise RuntimeError(
            f"Cannot read frame fid={fid0} from {video_path} "
            f"(tried fids {fid0} down to {last_tried})"
        )
    finally:
        cap.release()


def sample_times(interval: Interval, k: int, video_duration: float, min_gap: float = 0.02) -> List[float]:
    s = max(0.0, min(video_duration, interval.start))
    e = max(0.0, min(video_duration, interval.end))
    if e < s:
        s, e = e, s
    if e - s <= min_gap:
        return [max(0.0, min(video_duration, (s + e) / 2.0))]
    k = max(1, int(k))
    return [s + (idx + 0.5) * (e - s) / k for idx in range(k)]


def get_subject_bbox(sample: Dict[str, Any], fid: int, meta: VideoMeta) -> Optional[List[float]]:
    """
    Try to retrieve subject bbox for an absolute frame id.

    Supported formats:
    1. subject_bbox as dict: {"123": [x1,y1,x2,y2], ...}
    2. subject_bbox as list of length total_frames: bbox[fid]
    3. subject_bbox as list aligned with used_start_fid: bbox[fid - used_start_fid]
    4. subject_bbox as list of dicts: [{"fid": 123, "bbox": [...]}, ...]
    """
    boxes = sample.get("subject_bbox") or sample.get("subject_boxes") or sample.get("bbox")
    if boxes is None:
        return None

    def norm(b: Any) -> Optional[List[float]]:
        if b is None:
            return None
        if isinstance(b, dict):
            for key in ["bbox", "box", "subject_bbox"]:
                if key in b:
                    return norm(b[key])
            return None
        if isinstance(b, (list, tuple)) and len(b) >= 4:
            try:
                vals = [float(b[0]), float(b[1]), float(b[2]), float(b[3])]
            except Exception:
                return None
            x1, y1, x2, y2 = vals
            if x2 <= x1 or y2 <= y1:
                return None
            # Treat coordinates up to 1.5 as normalized, allowing slight overshoot.
            if max(vals) <= 1.5:
                vals = [x1 * meta.width, y1 * meta.height, x2 * meta.width, y2 * meta.height]
            return vals
        return None

    if isinstance(boxes, dict):
        for key in [str(fid), fid]:
            if key in boxes:
                return norm(boxes[key])
        return None

    if isinstance(boxes, list):
        if boxes and isinstance(boxes[0], dict) and ("fid" in boxes[0] or "frame_id" in boxes[0]):
            for item in boxes:
                item_fid = item.get("fid", item.get("frame_id"))
                try:
                    if int(item_fid) == int(fid):
                        return norm(item)
                except Exception:
                    continue
            return None

        # Try the absolute frame ID before the clip-relative index.
        if 0 <= fid < len(boxes):
            b = norm(boxes[fid])
            if b is not None:
                return b

        used_start = sample.get("used_start_fid", sample.get("start_fid", 0))
        try:
            idx = int(fid) - int(used_start)
        except Exception:
            idx = -1
        if 0 <= idx < len(boxes):
            return norm(boxes[idx])

    return None


def resolve_evidence_subject_bbox(
    sample: Dict[str, Any],
    fid: int,
    meta: VideoMeta,
    sam2_bbox_row: Optional[Sequence[Any]] = None,
    *,
    frame_w: Optional[int] = None,
    frame_h: Optional[int] = None,
) -> Optional[List[float]]:
    """Look up the indexed SAM2 or supervised-union box for evidence images, falling back to sample.subject_bbox when the index has no row."""
    w = int(frame_w if frame_w is not None else meta.width)
    h = int(frame_h if frame_h is not None else meta.height)
    if sam2_bbox_row is not None:
        return sam2_bbox_xyxy_at_fid(sam2_bbox_row, int(fid), w, h)
    return get_subject_bbox(sample, fid, meta)


def annotate_frame(
    frame_bgr: np.ndarray,
    timestamp: float,
    region: Interval,
    bbox: Optional[List[float]] = None,
    mark_star: bool = True,
) -> Image.Image:
    """Draw the timestamp, disputed-region marker, and optional red subject ellipse.

    Set DEBATE_EVIDENCE_DRAW_ELLIPSE=0 to hide the ellipse on evidence images.
    Judge images are rendered separately.
    """
    import os

    img = frame_bgr.copy()
    h, w = img.shape[:2]

    draw_ellipse = os.environ.get("DEBATE_EVIDENCE_DRAW_ELLIPSE", "1").strip().lower() not in {
        "0",
        "false",
        "off",
        "no",
    }
    if draw_ellipse and bbox is not None:
        ellipse_params = bbox_to_ellipse_params_from_bbox(bbox, w, h)
        if ellipse_params is not None:
            draw_ellipse_on_frame(img, ellipse_params, color=(0, 0, 255), thickness=2)

    label = f"t={timestamp:.2f}s | disputed [{region.start:.2f}, {region.end:.2f}]"
    cv2.rectangle(img, (8, 8), (min(w - 8, 8 + 13 * len(label)), 48), (0, 0, 0), -1)
    cv2.putText(img, label, (16, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)

    # OpenCV Hershey fonts use an ASCII asterisk for the star.
    if mark_star:
        cv2.rectangle(img, (w - 95, h - 95), (w - 8, h - 8), (0, 0, 0), -1)
        cv2.putText(img, "*", (w - 72, h - 25), cv2.FONT_HERSHEY_SIMPLEX, 2.7, (0, 255, 255), 5, cv2.LINE_AA)

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return Image.fromarray(img_rgb)


def video_score_judge_frame_to_pil(frame_bgr: np.ndarray) -> Image.Image:
    """Build the judge image from the decoded frame with the SAM2 ellipse and any temporal continuity trail, omitting the evidence banner and star."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def bbox_center_xyxy(bbox: Sequence[float]) -> Tuple[float, float]:
    x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    return (0.5 * (x1 + x2), 0.5 * (y1 + y2))


def trail_frame_ids_backward_from_anchor(
    anchor_fid: int,
    meta: VideoMeta,
    step: int = 3,
    n_frames: int = 5,
) -> List[int]:
    """Sample n_frames backward from the anchor at intervals of step frames and return frame IDs in chronological order."""
    n = max(1, int(n_frames))
    st = max(1, int(step))
    raw = [int(anchor_fid) - i * st for i in range(n)]
    clamped: List[int] = []
    for f in raw:
        f = max(0, min(meta.total_frames - 1, f))
        clamped.append(f)
    return sorted(clamped)


def draw_bbox_center_trail_with_getter(
    frame_bgr: np.ndarray,
    anchor_fid: int,
    meta: VideoMeta,
    get_bbox_xyxy: Callable[[int], Optional[Sequence[float]]],
    step: int = 3,
    n_trail_frames: int = 5,
    color_bgr: Tuple[int, int, int] = (0, 0, 255),
    line_thickness: int = 2,
    circle_radius: int = 4,
) -> np.ndarray:
    """Draw a polyline through box centers returned by the frame lookup, skipping frames without a box."""
    out = frame_bgr.copy()
    fids = trail_frame_ids_backward_from_anchor(
        anchor_fid, meta, step=step, n_frames=n_trail_frames
    )
    pts: List[Tuple[int, int]] = []
    for fid in fids:
        bbox = get_bbox_xyxy(int(fid))
        if bbox is None:
            continue
        cx, cy = bbox_center_xyxy(bbox)
        pts.append((int(round(cx)), int(round(cy))))

    if len(pts) >= 2:
        arr = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(
            out,
            [arr],
            isClosed=False,
            color=color_bgr,
            thickness=line_thickness,
            lineType=cv2.LINE_AA,
        )
    for (px, py) in pts:
        cv2.circle(out, (px, py), circle_radius, color_bgr, -1, lineType=cv2.LINE_AA)
    return out


def draw_bbox_center_trail_on_frame(
    frame_bgr: np.ndarray,
    sample: Dict[str, Any],
    anchor_fid: int,
    meta: VideoMeta,
    step: int = 3,
    n_trail_frames: int = 5,
    color_bgr: Tuple[int, int, int] = (0, 0, 255),
    line_thickness: int = 2,
    circle_radius: int = 4,
) -> np.ndarray:
    """Overlay the recent trajectory of the subject’s box center on the input frame.

    Sample anchor_fid, anchor_fid - step, and so on for n_trail_frames. Join
    valid centers in chronological order, skipping missing boxes. The default
    line color is red in BGR order.
    """
    def _get(fid: int) -> Optional[List[float]]:
        return get_subject_bbox(sample, fid, meta)

    return draw_bbox_center_trail_with_getter(
        frame_bgr,
        anchor_fid,
        meta,
        _get,
        step=step,
        n_trail_frames=n_trail_frames,
        color_bgr=color_bgr,
        line_thickness=line_thickness,
        circle_radius=circle_radius,
    )


def apply_sam2_visuals_for_video_score_frame(
    frame_bgr: np.ndarray,
    anchor_fid: int,
    meta: VideoMeta,
    evidence_dimension: str,
    sam2_bbox_row: Optional[Sequence[Any]],
) -> Tuple[np.ndarray, bool]:
    """Draw the subject ellipse for the video judge and add a trail for temporal continuity.

    Use the indexed SAM2 or supervised-union boxes. Skip the ellipse if the
    current box is missing and connect only frames with boxes for the trail.
    """
    img = frame_bgr.copy()
    h, w = img.shape[:2]

    if not sam2_bbox_row or not isinstance(sam2_bbox_row, (list, tuple)):
        return img, False

    def get_xyxy(fid: int) -> Optional[List[float]]:
        return sam2_bbox_xyxy_at_fid(sam2_bbox_row, fid, w, h)

    if evidence_dimension == "temporal_continuity":
        img = draw_bbox_center_trail_with_getter(
            img,
            anchor_fid,
            meta,
            get_xyxy,
            step=3,
            n_trail_frames=5,
            color_bgr=(0, 0, 255),
            line_thickness=2,
            circle_radius=4,
        )

    cur = get_xyxy(int(anchor_fid))
    if cur is not None:
        ep = bbox_to_ellipse_params_from_bbox(cur, w, h)
        if ep is not None:
            draw_ellipse_on_frame(img, ep, color=(0, 0, 255), thickness=2)

    return img, cur is not None


def build_annotated_images(
    sample: Dict[str, Any],
    video_path: str,
    region: Interval,
    k: int,
    meta: VideoMeta,
    frame_cache: Optional[Any] = None,
    sam2_bbox_row: Optional[Sequence[Any]] = None,
) -> Tuple[List[Image.Image], List[Dict[str, Any]]]:
    times = sample_times(region, k=k, video_duration=meta.duration)
    images: List[Image.Image] = []
    infos: List[Dict[str, Any]] = []
    for t in times:
        fid_req = time_to_fid(t, meta)
        frame, fid = read_frame(video_path, fid_req, frame_cache=frame_cache)
        h, w = frame.shape[:2]
        bbox = resolve_evidence_subject_bbox(
            sample, fid, meta, sam2_bbox_row, frame_w=w, frame_h=h
        )
        pil = annotate_frame(frame, timestamp=t, region=region, bbox=bbox, mark_star=True)
        images.append(pil)
        infos.append({"time": t, "fid": fid, "has_subject_bbox": bbox is not None})
    return images, infos
