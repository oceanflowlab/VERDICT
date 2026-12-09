"""Assemble a setting from independently stored upstream predictions."""
import json
from contextlib import ExitStack
from itertools import zip_longest

import numpy as np

from .annotations import Annotations


def setting_for(bundle, dataset, pair):
    guide = json.loads(bundle.read("config.json"))
    if guide["format"] != "method-predictions-v1":
        raise ValueError("Unsupported prediction bundle format")
    for setting in guide["settings"]:
        if (setting["dataset"], setting["pair"]) == (dataset, pair):
            return guide["datasets"][dataset], setting
    raise ValueError(f"Unknown setting {dataset}/{pair}")


def aligned_rows(bundle, dataset, methods):
    paths = [dataset["samples"], *(dataset["predictions"][m] for m in methods)]
    seen = set()
    with ExitStack() as stack:
        streams = [stack.enter_context(bundle.open(path)) for path in paths]
        for lines in zip_longest(*streams):
            if None in lines:
                raise ValueError("Incomplete method prediction roster")
            sample, *tracks = map(json.loads, lines)
            key = sample["annotation_id"]
            if key in seen or any(t["id"] != key for t in tracks):
                raise ValueError(f"Unaligned method predictions at {key}")
            seen.add(key)
            yield sample, dict(zip(methods, tracks))
    if len(seen) != dataset["count"]:
        raise ValueError("Wrong number of samples")


def proposal_row(meta, tracks, methods):
    spans = [tracks[m]["span"] for m in methods]
    if len(methods) == 3:
        spans = [tracks[m].get("three_input_span", span) for m, span in zip(methods, spans)]
    tube = "times" in tracks[methods[0]]
    row = dict(sample_id=meta["ptd_id" if tube else "sample_id"], video_path=meta["video_path"],
               candidate_labels=methods, candidates=spans)
    if tube:
        row.update(upstream_invalid=None in spans, fallback_span=next((s for s in spans if s is not None), [0., 0.]))
    else:
        row["baseline_frames"] = {m: tracks[m]["owner_frames"] for m in methods}
    return row


def prompt_boxes(meta, tracks, priority, rounding=None):
    if "times" in tracks[priority[0]]:
        dense = [None] * meta["ptd_prompt_frames"]
        grid = np.arange(len(dense)) / meta["ptd_fps"]
        for method in priority:
            track = tracks[method]
            if track["span"] is None or not track["times"]:
                continue
            start, end = track["span"]
            frames = np.flatnonzero((grid >= start) & (grid < end))
            coords = [np.interp(grid[frames], track["times"], col) for col in np.asarray(track["boxes"]).T]
            for frame, box in zip(frames, zip(*coords)):
                if dense[frame] is None:
                    dense[frame] = [round(float(x), 3) for x in box]
    else:
        dense = [None] * meta["prompt_frames"]
        for method in priority:
            track = tracks[method]
            boxes = track.get("prompt_boxes", track["boxes"])
            start = 0 if "prompt_boxes" in track else track["first_frame"]
            decimals = (rounding or {}).get(method)
            for frame, box in enumerate(boxes, start):
                if frame >= len(dense):
                    break
                if dense[frame] is None and box and box[2] > box[0] and box[3] > box[1]:
                    dense[frame] = box if decimals is None else [round(x, decimals) for x in box]
    return dense


def inference_inputs(bundle, options):
    dataset, setting = setting_for(bundle, options.dataset, options.pair)
    annotations = Annotations(options.annotations, options.dataset)
    samples, boxes = [], []
    methods = setting["methods"]
    priority = setting["prompt_priority"]
    for meta, tracks in aligned_rows(bundle, dataset, priority):
        row = proposal_row(meta, tracks, methods)
        row["query"] = annotations.query(meta)
        order = meta["ptd_order"] if "times" in tracks[methods[0]] else len(samples)
        samples.append((order, row))
        frames = prompt_boxes(meta, tracks, priority, setting.get("prompt_rounding"))
        boxes.append(dict(sample_id=row["sample_id"], predicted_subject_bbox=frames))
    allowlist = json.loads(bundle.read(setting["allowlist"])) if "allowlist" in setting else {}
    return [row for _, row in sorted(samples, key=lambda x: x[0])], boxes, allowlist
