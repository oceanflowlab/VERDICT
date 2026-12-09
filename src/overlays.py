"""Bounding boxes and ellipse overlays used for visual evidence."""
import cv2


def get_bbox_at(bboxes, idx):
    if bboxes is None:
        return None
    if idx < 0 or idx >= len(bboxes):
        return None
    bbox = bboxes[idx]
    if bbox is None:
        return None
    if len(bbox) != 4:
        return None
    return bbox


def sanitize_bbox(bbox, frame_w, frame_h):
    """
    bbox format assumed as [x1, y1, x2, y2]
    Returns integer bbox clipped to image bounds, with x2 > x1 and y2 > y1.
    """
    if bbox is None:
        return None

    x1, y1, x2, y2 = (int(round(coord)) for coord in bbox)

    x1, y1 = max(0, min(x1, frame_w - 1)), max(0, min(y1, frame_h - 1))
    x2, y2 = max(1, min(x2, frame_w)), max(1, min(y2, frame_h))

    if x2 <= x1:
        x2 = min(frame_w, x1 + 1)
        x1 = max(0, x2 - 1)
    if y2 <= y1:
        y2 = min(frame_h, y1 + 1)
        y1 = max(0, y2 - 1)

    return [x1, y1, x2, y2]


def bbox_to_ellipse_params_from_bbox(bbox, frame_w, frame_h):
    bbox = sanitize_bbox(bbox, frame_w, frame_h)
    if bbox is None:
        return None
    x1, y1, x2, y2 = bbox
    cx, cy = int(round((x1 + x2) / 2.0)), int(round((y1 + y2) / 2.0))
    a, b = (max(1, int(round(size / 2.0))) for size in (x2 - x1, y2 - y1))
    return cx, cy, a, b


def draw_ellipse_on_frame(frame, ellipse_params, color, thickness=2):
    if ellipse_params is None:
        return frame
    cx, cy, a, b = ellipse_params
    cv2.ellipse(frame, (cx, cy), (a, b), 0, 0, 360, color, thickness)
    return frame
