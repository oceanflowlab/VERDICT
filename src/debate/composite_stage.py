"""Split the query into sub-events and segment both candidate spans."""
from __future__ import annotations

import argparse
import time
import traceback
from typing import Any, Dict, List, Optional, Tuple

from .clip_labeling import agent_labels
from .query_split import split_query_to_sub_events
from .segmentation import build_segmentation_prompt, parse_segmentation_output
from evidence.intervals import Interval
from evidence.video_media import (
    apply_sam2_visuals_for_video_score_frame,
    get_video_meta,
    read_frame,
    sample_times,
    time_to_fid,
    video_score_judge_frame_to_pil,
)


def _prepare_segmentation_request(
    video_path: str,
    agent_span: List[float],
    sub_events: List[str],
    args: argparse.Namespace,
    agent_name: str,
) -> Tuple[Dict[str, Any], str, List[Any]]:
    segment_start, segment_end = float(agent_span[0]), float(agent_span[1])
    if segment_end <= segment_start:
        return (
            {
                "agent": agent_name,
                "segment": agent_span,
                "status": "failed",
                "error": f"Invalid segment: [{segment_start}, {segment_end}]",
                "segmentation": [],
            },
            "",
            [],
        )

    meta = get_video_meta(video_path)
    interval = Interval(segment_start, segment_end)
    n_frames = int(getattr(args, "frames_per_segment", 16))
    times = sample_times(interval, k=n_frames, video_duration=meta.duration)
    images = []
    for t in times:
        fid_req = time_to_fid(t, meta)
        frame, fid = read_frame(video_path, fid_req)
        vis, _ = apply_sam2_visuals_for_video_score_frame(
            frame,
            anchor_fid=fid,
            meta=meta,
            evidence_dimension="action_observation",
            sam2_bbox_row=None,
        )
        images.append(video_score_judge_frame_to_pil(vis))

    prompt = build_segmentation_prompt(
        query="",
        sub_events=sub_events,
        segment_start=segment_start,
        segment_end=segment_end,
        n_frames=n_frames,
    )
    meta_out = {
        "agent": agent_name,
        "segment": [segment_start, segment_end],
        "n_frames": n_frames,
        "sub_events": sub_events,
    }
    return meta_out, prompt, images


def _run_segmentation_batch_n(
    client: Any,
    video_path: str,
    spans: List[Interval],
    sub_events: List[str],
    args: argparse.Namespace,
    agent_names: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Batch segmentation for N candidate spans."""
    from typing import Optional as Opt  # noqa: F401

    names = list(agent_names or [f"agent_{i}" for i in range(len(spans))])
    while len(names) < len(spans):
        names.append(f"agent_{len(names)}")

    preps: List[Dict[str, Any]] = []
    prompts: List[str] = []
    images_list: List[List[Any]] = []
    for sp, name in zip(spans, names):
        prep, prompt, images = _prepare_segmentation_request(
            video_path, sp.as_list(), sub_events, args, name
        )
        preps.append(prep)
        prompts.append(prompt)
        images_list.append(images)

    ok_idx = [i for i, p in enumerate(preps) if p.get("status") != "failed"]
    if not ok_idx:
        return preps

    max_tokens = int(getattr(args, "max_tokens_segmentation", 512))
    try:
        raws = client.batch_chat(
            [prompts[i] for i in ok_idx],
            images_list=[images_list[i] for i in ok_idx],
            max_tokens=max_tokens,
            temperature=0.0,
        )
        if not isinstance(raws, (list, tuple)):
            raws = [raws]
        out = list(preps)
        for j, i in enumerate(ok_idx):
            raw = raws[j] if j < len(raws) else ""
            out[i] = {
                **preps[i],
                "segmentation": parse_segmentation_output(raw),
                "raw_output": raw,
                "status": "success",
            }
        return out
    except Exception as e:
        err = {
            "status": "failed",
            "error": repr(e),
            "traceback": traceback.format_exc(),
            "segmentation": [],
        }
        return [
            {**preps[i], **err, "agent": names[i], "segment": spans[i].as_list()}
            for i in range(len(spans))
        ]


def run_composite_prep(
    client: Any,
    query: str,
    video_path: str,
    i1: Interval,
    i2: Interval,
    args: argparse.Namespace,
    extra_spans: Optional[List[Interval]] = None,
    candidate_labels: Optional[List[str]] = None,
) -> Dict[str, Any]:
    timing: Dict[str, float] = {}
    t0 = time.perf_counter()

    t_qs0 = time.perf_counter()
    split_info = split_query_to_sub_events(
        client, query, max_tokens=int(getattr(args, "max_tokens_query_split", 512))
    )
    timing["query_split"] = time.perf_counter() - t_qs0

    sub_events: List[str] = list(split_info["sub_events"])
    spans: List[Interval] = [i1, i2] + list(extra_spans or [])
    labels = agent_labels(candidate_labels, len(spans))

    agent_results: List[Dict[str, Any]] = []

    if split_info.get("skipped_composite"):
        agent_results = [
            {
                "agent": labels[i],
                "segment": spans[i].as_list(),
                "status": "skipped_single_event",
                "segmentation": [],
            }
            for i in range(len(spans))
        ]
        timing["segmentation_agent_b"] = 0.0
        timing["segmentation_agent_c"] = 0.0
    else:
        t_seg0 = time.perf_counter()
        agent_results = _run_segmentation_batch_n(
            client, video_path, spans, sub_events, args, labels
        )
        seg_dt = time.perf_counter() - t_seg0
        share = seg_dt / max(len(spans), 1)
        timing["segmentation_agent_b"] = share
        timing["segmentation_agent_c"] = share

    timing["composite_prep_total"] = time.perf_counter() - t0

    return {
        "query_split": split_info,
        "sub_events": sub_events,
        "agent_results": agent_results,
        "skipped_composite": bool(split_info.get("skipped_composite")),
        "timing_sec": timing,
        "n_candidates": len(spans),
    }
