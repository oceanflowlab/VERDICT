"""Prepare the sample, label disputed two-second clips, run the debate, and merge the intervals."""
from __future__ import annotations

import argparse
import time
import traceback
from dataclasses import asdict
from typing import Any, Dict, List, Optional

from evidence.intervals import (
    Interval,
    compute_tiou_eval_fields,
    consensus_of_spans,
    decompose_disputed_regions_n,
    extract_candidate_spans,
    extract_query_and_video,
    split_disputed_regions_into_clips,
)

from .span_selection import refined_merge_pick4, select_prediction
from .side_scores import perspective_count
from evidence.video_media import get_video_meta

from .result_fields import build_result_fields
from .clip_labeling import build_clip_debate_metadata
from .composite_stage import run_composite_prep
from .debate_stage import (
    make_auto_include_region_log,
    process_debate_clips,
)
from .short_clip_coalesce import coalesce_short_disputed_clips

def _format_module_timing(timing: Dict[str, float]) -> str:
    order = (
        "setup",
        "composite_prep",
        "query_split",
        "segmentation_agent_b",
        "segmentation_agent_c",
        "disputed_decompose_and_label",
        "debate_all_clips",
        "reconstruct",
        "total",
    )
    parts: List[str] = []
    for key in order:
        if key in timing:
            parts.append(f"{key}={timing[key]:.2f}s")
    for key, val in timing.items():
        if key not in order:
            parts.append(f"{key}={val:.2f}s")
    return " ".join(parts)


def process_sample(
    client: Any,
    sample: Dict[str, Any],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    sid = str(sample.get("sample_id") or sample.get("id") or sample.get("video_id") or "?")
    timing: Dict[str, float] = {}
    started = time.perf_counter()

    setup_start = time.perf_counter()
    original_query, video_path = extract_query_and_video(sample)
    upstream_spans = extract_candidate_spans(sample, min_n=2)
    meta = get_video_meta(video_path)
    full = Interval(0.0, meta.duration)
    spans = [sp.clamp_to(full) for sp in upstream_spans]
    i1, i2 = spans[0], spans[1]
    extra_spans = spans[2:]
    candidate_labels = sample.get("candidate_labels")
    if isinstance(candidate_labels, list):
        candidate_labels = [str(x) for x in candidate_labels]
    else:
        candidate_labels = None
    consensus = consensus_of_spans(spans, min_len=float(args.min_region_len))
    timing["setup"] = time.perf_counter() - setup_start

    prep_start = time.perf_counter()
    prep = run_composite_prep(
        client,
        original_query,
        video_path,
        i1,
        i2,
        args,
        extra_spans=extra_spans or None,
        candidate_labels=candidate_labels,
    )
    timing["composite_prep"] = time.perf_counter() - prep_start
    prep_timing = prep.get("timing_sec") or {}
    if isinstance(prep_timing, dict):
        for k, v in prep_timing.items():
            if k != "composite_prep_total":
                timing[k] = float(v)

    sub_events: List[str] = list(prep["sub_events"])
    agent_results = prep["agent_results"]

    seg_lists = [ar.get("segmentation", []) if isinstance(ar, dict) else [] for ar in agent_results]
    seg_b = seg_lists[0] if seg_lists else []
    seg_c = seg_lists[1] if len(seg_lists) > 1 else []
    extra_segs = seg_lists[2:] if len(seg_lists) > 2 else []

    clip_start = time.perf_counter()
    disputed_raw = decompose_disputed_regions_n(spans, min_region_len=args.min_region_len)
    disputed_clips_atomic = split_disputed_regions_into_clips(
        disputed_raw,
        clip_len=args.dispute_clip_len,
        min_region_len=args.min_region_len,
    )
    short_max_len = float(getattr(args, "short_clip_max_len", 0.2))
    use_coalesce = bool(getattr(args, "short_clip_coalesce", True))
    coalesce_plan = None
    if use_coalesce and disputed_clips_atomic:
        coalesce_plan = coalesce_short_disputed_clips(
            disputed_clips_atomic,
            short_max_len=short_max_len,
        )
        debate_clips = coalesce_plan.debate_clips
        auto_include_clips = coalesce_plan.auto_include_clips
    else:
        debate_clips = list(disputed_clips_atomic)
        auto_include_clips = []
    clip_metas_debate = build_clip_debate_metadata(
        debate_clips,
        i1,
        i2,
        seg_b,
        seg_c,
        sub_events,
        original_query,
        candidate_labels=candidate_labels,
        extra_spans=extra_spans or None,
        extra_segmentations=extra_segs or None,
    )
    clip_metas_auto = build_clip_debate_metadata(
        auto_include_clips,
        i1,
        i2,
        seg_b,
        seg_c,
        sub_events,
        original_query,
        candidate_labels=candidate_labels,
        extra_spans=extra_spans or None,
        extra_segmentations=extra_segs or None,
    )
    timing["disputed_decompose_and_label"] = time.perf_counter() - clip_start

    region_logs: List[Dict[str, Any]] = []
    decisions: Dict[str, Dict[str, Any]] = {}
    clip_debate_times: List[float] = []

    debate_start = time.perf_counter()
    for cm in clip_metas_auto:
        log = make_auto_include_region_log(
            cm.clip,
            cm,
            consensus,
            policy="isolated_short_auto_include",
            count=perspective_count(args),
        )
        region_logs.append(log)
        decisions[log["region_key"]] = log
        print(
            f"[timing][clip] sample_id={sid} region={cm.region_key} "
            f"auto_include (short isolated) wall=0.00s",
            flush=True,
        )

    use_sample_batch = bool(getattr(args, "batch_clips_in_sample", True))

    if use_sample_batch and len(clip_metas_debate) > 1:
        groups = [clip_metas_debate]
    else:
        groups = [[cm] for cm in clip_metas_debate]
    for group in groups:
        group_start = time.perf_counter()
        try:
            logs = process_debate_clips(client, sample, video_path, meta, original_query, group, consensus, args)
        except Exception as error:
            trace = traceback.format_exc()
            logs = [
                {
                    "region": cm.clip.as_list(),
                    "region_key": cm.region_key,
                    "clip_labeling": cm.to_dict(),
                    "error": repr(error),
                    "traceback": trace,
                    "include_region": False,
                    "affirmative_score": 0.0,
                    "negative_score": 0.0,
                    "winner": "error_exclude",
                }
                for cm in group
            ]
        amortized = (time.perf_counter() - group_start) / len(group)
        batch_label = " batch=sample_level" if len(group) > 1 else ""
        for log in logs:
            elapsed = log.setdefault("clip_wall_sec", amortized)
            clip_debate_times.append(elapsed)
            region_logs.append(log)
            decisions[log["region_key"]] = log
            print(
                f"[timing][clip] sample_id={sid} region={log['region_key']} "
                f"wall={elapsed:.2f}s{batch_label} ablation=full",
                flush=True,
            )
    timing["debate_all_clips"] = time.perf_counter() - debate_start
    if clip_debate_times:
        timing["debate_clip_mean"] = sum(clip_debate_times) / len(clip_debate_times)
        timing["debate_clip_max"] = max(clip_debate_times)

    merge_strategy = args.final_merge_strategy
    if merge_strategy != "f2_union_g2_pick4":
        raise ValueError(f"Unsupported merge strategy: {merge_strategy}")
    merge_start = time.perf_counter()
    if len(spans) == 3:
        final_interval, _, reconstruction_mode = select_prediction(
            [s.as_list() for s in upstream_spans], decisions, args.min_region_len
        )
        merge_strategy = reconstruction_mode
        included_components = [final_interval]
    elif disputed_clips_atomic:
        final_interval, reconstruction_mode = refined_merge_pick4(
            i1, i2, decisions, args.min_region_len, extra_spans=extra_spans or None
        )
        included_components = [final_interval]
    else:
        final_interval = Interval(
            sum(s.start for s in spans) / len(spans),
            sum(s.end for s in spans) / len(spans),
        )
        included_components = [final_interval]
        reconstruction_mode = f"no_dispute_average_{len(spans)}_spans"
    timing["reconstruct"] = time.perf_counter() - merge_start
    timing["total"] = time.perf_counter() - started

    result = dict(sample)
    result.update(
        {
            "pipeline_mode": "full_debate_pipeline",
            "original_query": original_query,
            "composite_prep": prep,
            "sub_events": sub_events,
            "n_candidates": len(spans),
            "candidate_spans": [s.as_list() for s in spans],
            "candidate_span_1": i1.as_list(),
            "candidate_span_2": i2.as_list(),
            "candidate_span_3": extra_spans[0].as_list() if extra_spans else None,
            "consensus_span": consensus.as_list() if consensus else None,
            "disputed_regions_raw": [r.as_list() for r in disputed_raw],
            "disputed_clips_atomic": [r.as_list() for r in disputed_clips_atomic],
            "disputed_clips": [r.as_list() for r in debate_clips + auto_include_clips],
            "short_clip_coalesce": {
                "enabled": use_coalesce,
                "short_clip_max_len": short_max_len,
                "n_atomic_clips": len(disputed_clips_atomic),
                "n_debate_clips": len(debate_clips),
                "n_auto_include_clips": len(auto_include_clips),
                "n_merges": coalesce_plan.n_merges if coalesce_plan else 0,
                "debate_clips": [r.as_list() for r in debate_clips],
                "auto_include_clips": [r.as_list() for r in auto_include_clips],
            },
            "clip_debate_metadata": [m.to_dict() for m in clip_metas_debate + clip_metas_auto],
            "final_pred_start": final_interval.start,
            "final_pred_end": final_interval.end,
            "final_pred_span": final_interval.as_list(),
            "included_components_before_single_span_fallback": [x.as_list() for x in included_components],
            "reconstruction_mode": reconstruction_mode,
            "final_merge_strategy": merge_strategy,
            "dispute_region_logs": region_logs,
            "video_meta": asdict(meta),
            "elapsed_seconds": timing["total"],
            "module_timing_sec": timing,
        }
    )
    eval_fields = compute_tiou_eval_fields(sample, final_interval, i1, i2)
    if extra_spans:
        try:
            from evidence.intervals import temporal_iou_interval, interval_from_gt_fields
            gt = interval_from_gt_fields(sample)
            if gt is not None:
                eval_fields["tiou_span_3_vs_gt"] = temporal_iou_interval(extra_spans[0], gt)
        except Exception:
            eval_fields["tiou_span_3_vs_gt"] = None
    result.update(eval_fields)
    result.update(
        build_result_fields(
            consensus=consensus,
            disputed_raw=disputed_raw,
            region_logs=region_logs,
            final_interval=final_interval,
            reconstruction_mode=reconstruction_mode,
            timing=timing,
        )
    )
    print(
        f"[full_debate] sample_id={sid} ablation=full "
        f"n_clips_atomic={len(disputed_clips_atomic)} "
        f"n_debate={len(debate_clips)} n_auto_include={len(auto_include_clips)} "
        f"final={final_interval.as_list()}",
        flush=True,
    )
    print(f"[timing][sample] {sid} {_format_module_timing(timing)}", flush=True)
    return result
