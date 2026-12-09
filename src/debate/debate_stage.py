"""Debate a clip using single-action evidence for dimensions 1–3 and temporal continuity for dimension 4."""
from __future__ import annotations

import argparse
import os
import shutil
import time
import traceback
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from evidence.intervals import Evidence, EvidenceScore, Interval, region_key
from evidence.score_io import (
    lookup_sam2_bbox_row_for_sample,
    parse_score_json,
    save_video_judge_annotated_frame,
)
from evidence.parsing import parse_evidence_output, parse_single_temporal_evidence
from evidence.prompts import (
    build_evidence_prompt,
    build_text_score_prompt,
    build_video_score_prompt,
)
from evidence.frame_cache import build_debate_clip_frame_cache
from evidence.video_media import (
    VideoMeta,
    apply_sam2_visuals_for_video_score_frame,
    build_annotated_images,
    read_frame,
    sample_times,
    time_to_fid,
    video_score_judge_frame_to_pil,
)

from evidence.consensus import extend_toward_consensus
from evidence.temporal_prompts import (
    build_temporal_evidence_prompt,
    build_temporal_text_score_prompt,
    build_temporal_video_score_prompt,
)
from evidence.judge_video import (
    BuiltJudgeVideo,
    build_evidence_generation_images,
    build_judge_video_mp4,
)

from .clip_labeling import ClipDebateMeta
from .side_scores import perspective_count, update_side_scores

_DIMS_1_3 = frozenset(
    {
        "participant_presence",
        "interaction_or_spatial_relation",
        "action_observation",
    }
)
_INTERACTION_DIM = "interaction_or_spatial_relation"
_INTERACTION_IDS = frozenset({"A2", "N2"})


def _is_interaction_evidence(ev: Evidence) -> bool:
    eid = str(ev.evidence_id or "").strip().upper()
    dim = str(ev.evidence_type or "").strip()
    return dim == _INTERACTION_DIM or eid in _INTERACTION_IDS


def _filter_dims_1_3(evidence: List[Evidence]) -> List[Evidence]:
    out: List[Evidence] = []
    for ev in evidence:
        dim = (ev.evidence_type or "").strip()
        if dim in _DIMS_1_3:
            out.append(ev)
        elif dim == "temporal_continuity":
            continue
        else:
            # Keep the first three items in order when the parser leaves the dimension unspecified.
            if len(out) < 3:
                out.append(ev)
    return out[:3]


def _filter_dims_1_3_for_scoring(
    evidence: List[Evidence],
    args: argparse.Namespace,
) -> List[Evidence]:
    kept = _filter_dims_1_3(evidence)
    if not getattr(args, "skip_a2n2", True):
        return kept
    return [ev for ev in kept if not _is_interaction_evidence(ev)]


def _error_evidence_score(ev: Evidence, err: Exception) -> EvidenceScore:
    return EvidenceScore(
        side=ev.side,
        evidence_id=ev.evidence_id,
        time_span=ev.time_span.as_list(),
        evidence_type=ev.evidence_type,
        visual_fact=ev.visual_fact,
        reasoning=ev.reasoning,
        video_score=0.0,
        text_score=0.0,
        score=0.0,
        video_judgments=[{"error": repr(err), "traceback": traceback.format_exc()}],
        text_judgment={"error": "not evaluated"},
    )


@dataclass
class _EvidenceScoreTask:
    debate_query: str
    clip: Interval
    evidence: Evidence
    frame_cache: Optional[Any]
    video_judge_keep: Optional[Dict[str, str]]


def _score_evidence_batch(
    client: Any,
    video_path: str,
    meta: VideoMeta,
    tasks: List[_EvidenceScoreTask],
    args: argparse.Namespace,
    sam2_row: Optional[List[Any]],
) -> List[EvidenceScore]:
    """Batch all video-frame judgments across clips and evidence items, then batch their text judgments."""
    if not tasks:
        return []

    verify_k = int(args.verify_frames_per_evidence)
    max_tokens = int(args.max_tokens_score)

    video_prompts: List[str] = []
    video_images: List[List[Image.Image]] = []
    frame_groups: List[List[Dict[str, Any]]] = []

    for task in tasks:
        ev = task.evidence
        clip = task.clip
        times = sample_times(ev.time_span, k=verify_k, video_duration=meta.duration)
        frame_infos: List[Dict[str, Any]] = []
        for slot_idx, t in enumerate(times):
            fid_req = time_to_fid(t, meta)
            frame, fid = read_frame(video_path, fid_req, frame_cache=task.frame_cache)
            vis, has_sam2_anchor = apply_sam2_visuals_for_video_score_frame(
                frame,
                anchor_fid=fid,
                meta=meta,
                evidence_dimension=ev.evidence_type,
                sam2_bbox_row=sam2_row,
            )
            pil = video_score_judge_frame_to_pil(vis)
            saved_path: Optional[str] = None
            vjk = task.video_judge_keep
            if vjk and vjk.get("root"):
                try:
                    saved_path = save_video_judge_annotated_frame(
                        pil,
                        root_dir=vjk["root"],
                        sample_id=vjk["sample_id"],
                        region_key=vjk["region_key"],
                        evidence=ev,
                        region=clip,
                        fid=fid,
                        t_sec=float(t),
                        slot_idx=slot_idx,
                    )
                except Exception as _e_save:
                    print(f"[keep_temp_video_judge] save failed: {_e_save!r}", flush=True)
            video_prompts.append(
                build_video_score_prompt(
                    query=task.debate_query,
                    side=ev.side,
                    evidence=ev,
                )
            )
            video_images.append([pil])
            finfo: Dict[str, Any] = {
                "time": t,
                "fid": fid,
                "verify_slot_index": slot_idx,
                "has_subject_bbox": has_sam2_anchor,
                "has_sam2_predicted_bbox": has_sam2_anchor,
            }
            if saved_path:
                finfo["saved_video_judge_image"] = saved_path
            frame_infos.append(finfo)
        frame_groups.append(frame_infos)

    text_prompts = [
        build_text_score_prompt(task.debate_query, task.evidence.side, task.evidence)
        for task in tasks
    ]

    try:
        raw_video_outputs = client.batch_chat(
            video_prompts,
            images_list=video_images,
            max_tokens=max_tokens,
            temperature=0.0,
        )
        raw_text_outputs = client.batch_chat(
            text_prompts,
            images_list=[None] * len(text_prompts),
            max_tokens=max_tokens,
            temperature=0.0,
        )
    except Exception as e:
        return [_error_evidence_score(task.evidence, e) for task in tasks]

    scores: List[EvidenceScore] = []
    video_offset = 0
    for task_idx, task in enumerate(tasks):
        ev = task.evidence
        try:
            n_frames = len(frame_groups[task_idx])
            video_slice = raw_video_outputs[video_offset : video_offset + n_frames]
            video_offset += n_frames

            video_judgments: List[Dict[str, Any]] = []
            video_scores: List[float] = []
            for info, raw in zip(frame_groups[task_idx], video_slice):
                parsed = parse_score_json(raw)
                parsed.update(info)
                video_judgments.append(parsed)
                video_scores.append(float(parsed["confidence"]))
            video_score = float(np.mean(video_scores)) if video_scores else 0.0

            text_judgment = parse_score_json(raw_text_outputs[task_idx])
            text_score = float(text_judgment["confidence"])
            scores.append(
                EvidenceScore(
                    side=ev.side,
                    evidence_id=ev.evidence_id,
                    time_span=ev.time_span.as_list(),
                    evidence_type=ev.evidence_type,
                    visual_fact=ev.visual_fact,
                    reasoning=ev.reasoning,
                    video_score=video_score,
                    text_score=text_score,
                    score=video_score * text_score,
                    video_judgments=video_judgments,
                    text_judgment=text_judgment,
                )
            )
        except Exception as e:
            scores.append(_error_evidence_score(ev, e))
    return scores


def _temporal_score(
    ev: Evidence, built: BuiltJudgeVideo, raw_video: str,
    raw_text: str, keep_dir: Optional[str], sid: str, region_key_str: str,
) -> EvidenceScore:
    if keep_dir:
        side_path = os.path.join(
            keep_dir,
            sid,
            region_key_str,
            f"{ev.side}_{ev.evidence_id}_judge.mp4",
        )
        if os.path.abspath(side_path) != os.path.abspath(built.path):
            os.makedirs(os.path.dirname(side_path), exist_ok=True)
            shutil.copy2(built.path, side_path)

    video_judgment = parse_score_json(raw_video)
    video_judgment["judge_video_path"] = built.path
    video_judgment["judge_window_sec"] = built.window.as_list()
    video_judgment["n_frames"] = built.n_frames
    video_score = float(video_judgment["confidence"])

    text_judgment = parse_score_json(raw_text)
    text_score = float(text_judgment["confidence"])
    return EvidenceScore(
        side=ev.side,
        evidence_id=ev.evidence_id,
        time_span=ev.time_span.as_list(),
        evidence_type=ev.evidence_type,
        visual_fact=ev.visual_fact,
        reasoning=ev.reasoning,
        video_score=video_score,
        text_score=text_score,
        score=video_score * text_score,
        video_judgments=[video_judgment],
        text_judgment=text_judgment,
    )


@dataclass
class _ClipDebateWork:
    clip_meta: ClipDebateMeta
    frame_cache: Any
    region_images: List[Any]
    region_frame_infos: List[Any]
    debate_query: str
    video_judge_keep: Optional[Dict[str, str]]
    raw_aff: str = ""
    raw_neg: str = ""
    aff_evidence: List[Evidence] = field(default_factory=list)
    neg_evidence: List[Evidence] = field(default_factory=list)
    evidence_scores: List[EvidenceScore] = field(default_factory=list)
    ev_frame_infos: List[Any] = field(default_factory=list)
    ev_window: Optional[Interval] = None
    shared_judge_video: Optional[BuiltJudgeVideo] = None
    tc_log_partial: Dict[str, Any] = field(default_factory=dict)


def _score_temporal_batch(
    client: Any,
    tasks: List[Tuple[_ClipDebateWork, Evidence, BuiltJudgeVideo]],
    query: str,
    consensus: Optional[Interval],
    args: argparse.Namespace,
    keep_dir: Optional[str],
    sid: str,
    single_clip: bool,
) -> None:
    if not tasks:
        return
    video_prompts, paths, text_prompts = [], [], []
    for work, ev, video in tasks:
        clip = work.clip_meta.clip
        video_prompts.append(build_temporal_video_score_prompt(query, ev.side, clip, consensus, video.window, ev))
        paths.append(video.path)
        text_prompts.append(build_temporal_text_score_prompt(query, ev.side, clip, consensus, ev))

    try:
        video_outputs = client.batch_chat_video(
            video_prompts, paths, max_tokens=args.max_tokens_score,
            video_fps=float(getattr(args, "judge_video_llm_fps", 2.0)),
        )
        text_outputs = client.batch_chat(
            text_prompts, images_list=[None] * len(tasks), max_tokens=args.max_tokens_score,
        )
    except Exception as error:
        # Single-clip judge failures are recorded per evidence item; joint failures propagate to the sample.
        if not single_clip:
            raise
        for work, ev, _ in tasks:
            work.evidence_scores.append(_error_evidence_score(ev, error))
        return

    for i, (work, ev, video) in enumerate(tasks):
        try:
            score = _temporal_score(
                ev, video, video_outputs[i], text_outputs[i], keep_dir, sid, work.clip_meta.region_key,
            )
        except Exception as error:
            score = _error_evidence_score(ev, error)
        work.evidence_scores.append(score)


def _prepare_clip_debate_work(
    sample: Dict[str, Any],
    video_path: str,
    meta: VideoMeta,
    clip_meta: ClipDebateMeta,
    consensus: Optional[Interval],
    args: argparse.Namespace,
    sam2_row: Optional[List[Any]] = None,
) -> _ClipDebateWork:
    clip = clip_meta.clip
    rk = clip_meta.region_key
    video_judge_keep: Optional[Dict[str, str]] = None
    if getattr(args, "keep_temp_video_judge", False):
        root = getattr(args, "keep_temp_video_judge_dir", "") or ""
        if root:
            sid = str(sample.get("sample_id") or sample.get("id") or "unknown")
            video_judge_keep = {"root": root, "sample_id": sid, "region_key": rk}

    frame_cache = build_debate_clip_frame_cache(video_path, meta, clip, consensus, args)
    region_images, region_frame_infos = build_annotated_images(
        sample=sample,
        video_path=video_path,
        region=clip,
        k=args.gen_frames_per_region,
        meta=meta,
        frame_cache=frame_cache,
        sam2_bbox_row=sam2_row,
    )
    return _ClipDebateWork(
        clip_meta=clip_meta,
        frame_cache=frame_cache,
        region_images=region_images,
        region_frame_infos=region_frame_infos,
        debate_query=clip_meta.debate_query,
        video_judge_keep=video_judge_keep,
    )


def _region_log_from_work(
    work: _ClipDebateWork,
    original_query: str,
    consensus: Optional[Interval],
    meta: VideoMeta,
    args: argparse.Namespace,
    timing: Dict[str, float],
) -> Dict[str, Any]:
    clip = work.clip_meta.clip
    judge_window = extend_toward_consensus(
        clip,
        consensus,
        extend_sec=float(getattr(args, "judge_extend_sec", 2.0)),
        video_duration=meta.duration,
    )
    return update_side_scores({
        "region": clip.as_list(),
        "region_key": work.clip_meta.region_key,
        "pipeline_mode": "full_debate_pipeline",
        "clip_labeling": work.clip_meta.to_dict(),
        "original_query": original_query,
        "debate_query_dims_1_3": work.debate_query,
        "consensus_span": consensus.as_list() if consensus else None,
        "topic": (
            "Merged debate: dims 1-3 on sub-event query; dim4 temporal_continuity on original query."
        ),
        "region_frame_infos": work.region_frame_infos,
        "raw_affirmative_output_dims_1_3": work.raw_aff,
        "raw_negative_output_dims_1_3": work.raw_neg,
        "parsed_affirmative_evidence_dims_1_3": [asdict(x) for x in work.aff_evidence],
        "parsed_negative_evidence_dims_1_3": [asdict(x) for x in work.neg_evidence],
        "dim4_temporal_continuity": work.tc_log_partial,
        "judge_video_window": judge_window.as_list(),
        "evidence_scores": [asdict(x) for x in work.evidence_scores],
        "timing_sec": dict(timing),
    }, perspective_count(args))


def process_debate_clips(
    client: Any,
    sample: Dict[str, Any],
    video_path: str,
    meta: VideoMeta,
    original_query: str,
    clip_metas: List[ClipDebateMeta],
    consensus: Optional[Interval],
    args: argparse.Namespace,
) -> List[Dict[str, Any]]:
    """Prepare clips individually on the CPU and batch clips from the same sample on the GPU."""
    if not clip_metas:
        return []
    single_clip = len(clip_metas) == 1
    sam2_idx: Dict[str, List[Any]] = getattr(args, "sam2_bbox_by_sid", None) or {}
    sam2_row = lookup_sam2_bbox_row_for_sample(sam2_idx, sample)
    keep_dir = getattr(args, "keep_judge_videos_dir", None) if getattr(args, "keep_judge_videos", False) else None

    t0 = time.perf_counter()
    works = [
        _prepare_clip_debate_work(
            sample, video_path, meta, cm, consensus, args, sam2_row=sam2_row
        )
        for cm in clip_metas
    ]
    t_prep = time.perf_counter()

    ev_prompts: List[str] = []
    ev_images: List[List[Any]] = []
    for w in works:
        clip = w.clip_meta.clip
        ev_prompts.extend(
            [
                build_evidence_prompt("affirmative", w.debate_query, clip),
                build_evidence_prompt("negative", w.debate_query, clip),
            ]
        )
        ev_images.extend([w.region_images, w.region_images])
    ev_raws = client.batch_chat(
        ev_prompts,
        images_list=ev_images,
        max_tokens=args.max_tokens_evidence,
        temperature=0.0,
    )
    t_ev = time.perf_counter()

    score_tasks: List[_EvidenceScoreTask] = []
    score_owner: List[int] = []
    for wi, w in enumerate(works):
        clip = w.clip_meta.clip
        w.raw_aff, w.raw_neg = ev_raws if single_clip else (ev_raws[2 * wi], ev_raws[2 * wi + 1])
        w.aff_evidence = _filter_dims_1_3_for_scoring(
            parse_evidence_output(w.raw_aff, "affirmative", clip), args
        )
        w.neg_evidence = _filter_dims_1_3_for_scoring(
            parse_evidence_output(w.raw_neg, "negative", clip), args
        )
        for ev in w.aff_evidence + w.neg_evidence:
            score_tasks.append(
                _EvidenceScoreTask(w.debate_query, clip, ev, w.frame_cache, w.video_judge_keep)
            )
            score_owner.append(wi)

    flat_scores = _score_evidence_batch(
        client, video_path, meta, score_tasks, args, sam2_row
    )
    for wi, sc in zip(score_owner, flat_scores):
        works[wi].evidence_scores.append(sc)
    t_sc = time.perf_counter()

    if getattr(args, "skip_dim4_tc", False):
        for w in works:
            w.tc_log_partial = {"skipped": True, "reason": "skip_dim4_tc"}
        tc_span = 0.0
    else:
        tc_prompts: List[str] = []
        tc_images: List[List[Any]] = []
        for w in works:
            clip = w.clip_meta.clip
            ev_images, ev_frame_infos, ev_window = build_evidence_generation_images(
                sample,
                video_path,
                meta,
                clip,
                consensus,
                n_clip_frames=int(getattr(args, "gen_frames_in_clip", 6)),
                n_consensus_frames=int(getattr(args, "gen_frames_in_consensus", 4)),
                consensus_context_sec=float(getattr(args, "evidence_consensus_context_sec", 2.0)),
                consensus_context_fps=float(getattr(args, "evidence_consensus_context_fps", 2.0)),
                frame_cache=w.frame_cache,
                sam2_bbox_row=sam2_row,
            )
            w.ev_frame_infos = ev_frame_infos
            w.ev_window = ev_window
            tc_prompts.extend(
                [
                    build_temporal_evidence_prompt(
                        "affirmative", original_query, clip, consensus, ev_window
                    ),
                    build_temporal_evidence_prompt(
                        "negative", original_query, clip, consensus, ev_window
                    ),
                ]
            )
            tc_images.extend([ev_images, ev_images])

        tc_raws = client.batch_chat_images(
            tc_prompts, tc_images, max_tokens=args.max_tokens_evidence
        )
        t_tc_ev = time.perf_counter()

        tasks: List[Tuple[_ClipDebateWork, Evidence, BuiltJudgeVideo]] = []
        sid = str(sample.get("sample_id") or sample.get("id") or "unknown")
        try:
            for wi, w in enumerate(works):
                clip = w.clip_meta.clip
                rk = w.clip_meta.region_key
                raw_aff_tc, raw_neg_tc = tc_raws if single_clip else (tc_raws[2 * wi], tc_raws[2 * wi + 1])

                judge_window = extend_toward_consensus(
                    clip,
                    consensus,
                    extend_sec=float(getattr(args, "judge_extend_sec", 2.0)),
                    video_duration=meta.duration,
                )
                shared_mp4_path: Optional[str] = None
                if keep_dir:
                    shared_mp4_path = os.path.join(keep_dir, sid, rk, "shared_judge.mp4")

                shared_judge_video = build_judge_video_mp4(
                    video_path,
                    meta,
                    judge_window,
                    clip,
                    consensus,
                    sam2_row,
                    output_path=shared_mp4_path,
                    export_fps=float(getattr(args, "judge_video_export_fps", 0.0)) or None,
                    frame_cache=w.frame_cache,
                )
                w.shared_judge_video = shared_judge_video

                for side, raw_tc in (("affirmative", raw_aff_tc), ("negative", raw_neg_tc)):
                    ev = parse_single_temporal_evidence(raw_tc, side, clip)
                    if ev is None:
                        continue
                    tasks.append((w, ev, shared_judge_video))

                w.tc_log_partial = {
                    "raw_affirmative_tc": raw_aff_tc,
                    "raw_negative_tc": raw_neg_tc,
                    "evidence_frame_infos_tc": w.ev_frame_infos,
                    "evidence_image_window": w.ev_window.as_list() if w.ev_window else None,
                    "shared_judge_mp4": shared_judge_video.path,
                    "frame_cache_n_fids": len(w.frame_cache),
                }

            _score_temporal_batch(client, tasks, original_query, consensus, args, keep_dir, sid, single_clip)
        finally:
            for w in works:
                if (
                    w.shared_judge_video is not None
                    and w.shared_judge_video.is_temporary
                    and os.path.isfile(w.shared_judge_video.path)
                ):
                    try:
                        os.remove(w.shared_judge_video.path)
                    except OSError:
                        pass
        t_tc = time.perf_counter()
        tc_span = t_tc - t_tc_ev

    end = time.perf_counter()
    n = len(works)
    amort = (end - t0) / n
    timing = {}
    if not single_clip:
        timing["cpu_prep"] = (t_prep - t0) / n
    timing.update(
        dims_1_3_images_and_evidence_llm=(t_ev - (t0 if single_clip else t_prep)) / n,
        dims_1_3_scoring=(t_sc - t_ev) / n,
        dim4_tc=(end - t_sc) if single_clip else tc_span / n,
        total=amort,
    )
    logs = []
    for w in works:
        log = _region_log_from_work(w, original_query, consensus, meta, args, timing)
        if not single_clip:
            log.update(clip_wall_sec=amort, debate_batch_mode="sample_level")
        logs.append(log)
    return logs


def make_auto_include_region_log(
    clip: Interval,
    clip_meta: ClipDebateMeta,
    consensus: Optional[Interval],
    *,
    count: int,
    policy: str = "isolated_short_auto_include",
) -> Dict[str, Any]:
    """Include an isolated short disputed clip without sending it to the judge."""
    rk = region_key(clip)
    return {
        "region": clip.as_list(),
        "region_key": rk,
        "pipeline_mode": "full_debate_pipeline",
        "clip_labeling": clip_meta.to_dict(),
        "consensus_span": consensus.as_list() if consensus else None,
        "include_region": True,
        "winner": "affirmative_include",
        "affirmative_score": 1.0 / count,
        "negative_score": 0.0,
        "short_clip_policy": policy,
        "debate_skipped": True,
        "topic": "Short isolated disputed clip: auto include without evidence-Judge.",
        "timing_sec": {"total": 0.0},
        "clip_wall_sec": 0.0,
    }
