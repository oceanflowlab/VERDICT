from typing import Sequence

def frame_boxes(predictions):
    """Unwrap single-box lists found in some spatial exports."""
    return {
        frame: value[0] if isinstance(value, list) and value and isinstance(value[0], list) else value
        for frame, value in predictions.items()
    }


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    x1, y1 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    x2, y2 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    bb = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    u = aa + bb - inter
    return inter / u if u > 0 else 0.0

def temporal_iou(a: Sequence[float], b: Sequence[float]) -> float:
    inter = max(0.0, min(float(a[1]), float(b[1])) - max(float(a[0]), float(b[0])))
    union = (float(a[1]) - float(a[0])) + (float(b[1]) - float(b[0])) - inter
    return inter / union if union > 0 else 0.0

def compute_viou(pred_sted, gt_sted, box_at, gt_at):
    ps, pe = pred_sted
    gs, ge = gt_sted
    max_start, min_end = max(gs, ps), min(ge, pe)
    min_start, max_end = min(gs, ps), max(ge, pe)
    union_n = max(max_end - min_start, 1)
    s = 0.0
    if min_end > max_start:
        for fid in range(max_start, min_end):
            pb, gb = box_at(fid), gt_at(fid)
            if pb is None or gb is None:
                continue
            s += box_iou(pb, gb)
    viou = s / union_n
    return {
        "tiou": temporal_iou([ps, pe], [gs, ge]),
        "viou": viou,
        "viou@0.3": 1.0 if viou > 0.3 else 0.0,
        "viou@0.5": 1.0 if viou > 0.5 else 0.0,
    }
