"""Parse model outputs and scores, look up subject boxes, and save annotated judge frames."""
from __future__ import annotations

import ast
import json
import math
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image

from overlays import get_bbox_at

from .intervals import Evidence, Interval


def extract_json_obj(text: str) -> Optional[Any]:
    """Robustly extract the first JSON object/list from model output."""
    if not text:
        return None

    fence = re.search(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.S | re.I)
    if fence:
        candidate = fence.group(1).strip()
        for parser in (json.loads, ast.literal_eval):
            try:
                return parser(candidate)
            except Exception:
                pass

    stripped = text.strip()
    for parser in (json.loads, ast.literal_eval):
        try:
            return parser(stripped)
        except Exception:
            pass

    starts = [(text.find("{"), "{"), (text.find("["), "[")]
    starts = [(idx, ch) for idx, ch in starts if idx >= 0]
    if not starts:
        return None
    start_idx, start_ch = min(starts, key=lambda x: x[0])
    end_ch = "}" if start_ch == "{" else "]"

    depth = 0
    in_str = False
    escape = False
    for i in range(start_idx, len(text)):
        c = text[i]
        if in_str:
            if escape:
                escape = False
            elif c == "\\":
                escape = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c == start_ch:
            depth += 1
        elif c == end_ch:
            depth -= 1
            if depth == 0:
                candidate = text[start_idx : i + 1]
                for parser in (json.loads, ast.literal_eval):
                    try:
                        return parser(candidate)
                    except Exception:
                        pass
                return None
    return None

def clamp01(x: Any, default: float = 0.0) -> float:
    try:
        y = float(x)
    except Exception:
        return default
    if math.isnan(y) or math.isinf(y):
        return default
    return max(0.0, min(1.0, y))


def parse_score_json(text: str) -> Dict[str, Any]:
    raw = text or ""
    # Strip common reasoning blocks before parsing the JSON answer.
    text = re.sub(
        r"<think>.*?</think>",
        "",
        raw,
        flags=re.DOTALL | re.IGNORECASE,
    )
    obj = extract_json_obj(text)
    if not isinstance(obj, dict):
        return {
            "confidence": 0.0,
            "reason": "Failed to parse model output.",
            "raw_output": raw,
        }
    conf = obj.get("confidence", obj.get("score", obj.get("confidence_score", 0.0)))
    obj["confidence"] = clamp01(conf, default=0.0)
    obj.setdefault("raw_output", raw)
    return obj


def lookup_sam2_bbox_row_for_sample(
    index: Dict[str, List[Any]], sample: Dict[str, Any]
) -> Optional[List[Any]]:
    if not index:
        return None
    for k in ("sample_id", "id", "video_id"):
        v = sample.get(k)
        if v is None:
            continue
        row = index.get(str(v))
        if row is not None:
            return row
    for k in ("video_name", "video", "vid"):
        v = sample.get(k)
        if v is None:
            continue
        stem = os.path.splitext(os.path.basename(str(v)))[0]
        row = index.get(stem) or index.get(str(v))
        if row is not None:
            return row
    return None


def sam2_bbox_xyxy_at_fid(
    row: Optional[Sequence[Any]], fid: int, frame_w: int, frame_h: int
) -> Optional[List[float]]:
    """Return the box for one frame, or None for a missing, invalid, or out-of-range box."""
    if row is None:
        return None
    b = get_bbox_at(list(row), int(fid))
    if b is None:
        return None
    if not isinstance(b, (list, tuple)) or len(b) < 4:
        return None
    try:
        x1, y1, x2, y2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    except (TypeError, ValueError):
        return None
    if x2 <= x1 or y2 <= y1:
        return None
    if max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1.5 + 1e-6:
        x1, y1 = x1 * frame_w, y1 * frame_h
        x2, y2 = x2 * frame_w, y2 * frame_h
    return [x1, y1, x2, y2]


def _sanitize_path_segment(name: str) -> str:
    """Remove path separators and other unsafe characters from a directory name."""
    s = str(name).strip()
    s = s.replace(os.sep, "_")
    if os.altsep:
        s = s.replace(os.altsep, "_")
    s = s.replace("\x00", "")
    s = s.strip(" .") or "unknown"
    return s[:160]


def save_video_judge_annotated_frame(
    pil: Image.Image,
    *,
    root_dir: str,
    sample_id: str,
    region_key: str,
    evidence: Evidence,
    region: Interval,
    fid: int,
    t_sec: float,
    slot_idx: int,
) -> Optional[str]:
    """
    save debug images for visualization
    """
    if not root_dir:
        return None
    seg_sample = _sanitize_path_segment(sample_id)
    seg_region = _sanitize_path_segment(region_key)
    seg_ev = _sanitize_path_segment(evidence.evidence_id)
    frame_dir = f"fid_{int(fid):06d}_slot_{int(slot_idx):02d}"
    out_dir = os.path.join(root_dir, seg_sample, seg_region, seg_ev, frame_dir)
    os.makedirs(out_dir, exist_ok=True)
    img_path = os.path.join(out_dir, "annotated.png")
    pil.save(img_path)
    meta = {
        "purpose": "video_score_judge_input",
        "sample_id": sample_id,
        "region_key": region_key,
        "region_interval_sec": [float(region.start), float(region.end)],
        "evidence_id": evidence.evidence_id,
        "evidence_side": evidence.side,
        "evidence_dimension": evidence.evidence_type,
        "fid": int(fid),
        "time_sec": float(t_sec),
        "verify_slot_index": int(slot_idx),
        "visual_fact": evidence.visual_fact,
        "reasoning": evidence.reasoning,
        "saved_image": "annotated.png",
    }
    meta_path = os.path.join(out_dir, "meta.json")
    with open(meta_path, "w", encoding="utf-8") as mf:
        json.dump(meta, mf, ensure_ascii=False, indent=2)
    return img_path
