"""Replay archived decisions and evaluate them on the original frame grids."""
import gzip
import json
import math
from collections import defaultdict
from zipfile import ZipFile

import numpy as np

from frame_metrics import compute_viou
from annotations import Annotations
from run import had_native_length_error
from debate.side_scores import update_side_scores
from debate.span_selection import select_prediction

METRICS = ("tiou", "viou", "viou@0.3", "viou@0.5")
COUNTS = {"hc-v1": 1160, "hc-v2": 2000, "vid-decl": 4610, "vid": 5693}


def records(paths):
    seen = {}
    for path in paths:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf8") as stream:
            for line in stream:
                row = json.loads(line)
                sid = row["sample_id"]
                if sid in seen:
                    raise ValueError("Duplicate sample: " + sid)
                seen[sid] = row
    return seen

def score(predictions, references, dataset, expected):
    if len(references) != expected or predictions.keys() != references.keys() or not expected:
        raise ValueError("Predictions and frame references must match the full expected roster")
    totals = dict.fromkeys(("tiou","viou","viou@0.3","viou@0.5"), 0.)
    errors = 0
    scored_with_length_error = 0
    for sid, ref in references.items():
        row = predictions[sid]
        if row.get("native_length_error"):
            if "18000" not in row["native_length_error"]:
                raise ValueError("Unexpected error in " + sid)
            errors += 1
            continue
        if had_native_length_error(row):
            scored_with_length_error += 1
        seconds = row["prediction_seconds"]
        if dataset == "hc-v1":
            scale, offset = ref["seconds_to_frame"]
            if not (math.isfinite(scale) and scale > 0 and math.isfinite(offset)):
                raise ValueError("Invalid upstream frame coordinates: " + sid)
            span = [math.floor(x * scale + offset + 1e-8) for x in seconds]
            box_at = lambda frame: ref["ta_boxes"].get(str(frame))
        else:
            fps = ref["fps"]
            if fps <= 0 or not math.isfinite(fps):
                raise ValueError("Invalid video FPS: " + sid)
            if dataset == "hc":
                span = [max(0,min(ref["total_frames"], math.floor(x*fps+1e-8))) for x in seconds]
            else:
                span = [round(x*fps) for x in seconds]
                span[1] = max(span[1],span[0]+1)
            def box_at(frame):
                owners = [m for m,(start,end) in ref["candidate_frames"].items() if start <= frame < end]
                method = owners[0] if len(owners)==1 else ref["fallback"]
                return ref["method_boxes"][method].get(str(frame))
        values = compute_viou(span,ref["gt_frames"],box_at,lambda frame:ref["gt_boxes"].get(str(frame)))
        for k in totals:
            totals[k] += values[k]
    return {
        "n": expected,
        "native_length_errors": errors,
        "scored_samples_with_native_length_error": scored_with_length_error,
        "samples_with_native_length_error": errors + scored_with_length_error,
        "percent": {k: 100*v/expected for k,v in totals.items()},
    }


def replay_three_input(row):
    if row.get("native_length_error"):
        return {key: row[key] for key in ("sample_id", "native_length_error")}
    result = row["result"]
    if len(result["candidates"]) != 3:
        raise ValueError("The HC-STVG v1 three-input replay requires three proposals")
    decisions = {}
    for region in result["dispute_region_logs"]:
        key = region["region_key"]
        if key in decisions:
            raise ValueError("Duplicate disputed clip: " + key)
        if not (region.get("debate_skipped") or region.get("error") or "evidence_scores" in region):
            raise ValueError("Missing perspective scores: " + key)
        decisions[key] = update_side_scores(dict(region), 3)
    span, base, mode = select_prediction(result["candidates"], decisions)
    return dict(sample_id=row["sample_id"], prediction_seconds=span.as_list(),
                paper_f_pick_prediction=base.as_list(), mode=mode,
                had_native_length_error=had_native_length_error(row))


def rows(bundle, member):
    with bundle.open(member) as compressed, gzip.open(compressed, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def prediction(row):
    if row.get("native_length_error"):
        return None
    if "fallback" in row:
        return row["fallback"]
    clips = {}
    for clip in row["clips"]:
        key = clip["region_key"]
        if key in clips:
            raise ValueError(f"Duplicate clip in {row['sample_id']}")
        if clip["scores"]:
            # Match the original floating-point addition order at exact decision ties.
            totals = {"affirmative": 0.0, "negative": 0.0}
            for side, _, _, value in clip["scores"]:
                totals[side] += value
            yes, no = totals["affirmative"], totals["negative"]
            if (yes, no) != (clip["affirmative_score"], clip["negative_score"]):
                raise ValueError(f"Evidence score mismatch for {row['sample_id']} / {key}")
            clip = dict(clip, affirmative_score=yes, negative_score=no, include_region=yes > no)
        clips[key] = clip
    return select_prediction(row["candidates"], clips)[0].as_list()


def frame_span(span, row, ds, ref):
    if span is None:
        return [0, 0]
    if "tubes" in ref:
        return [max(0, min(ref["limit"], math.floor(t * ref["fps"] * ref["scale"] + 1e-8))) for t in span]
    if ds == "hc-v2":
        meta = row["video_meta"]
        return [max(0, min(meta["total_frames"], math.floor(t * meta["fps"] + 1e-8))) for t in span]
    if ds == "hc-v1":
        gs, ge = row["baseline_frames"]["gt_sted"]
        start, end = row["gt_seconds"]
        a, b = [round(gs + (t - start) / (end - start) * (ge - gs)) for t in span]
    else:
        a, b = [round(t * row["video_meta"]["fps"]) for t in span]
    return [a, max(a + 1, b)]


def measure(span, ref, boxes):
    gs, ge = ref["gt"]
    def at(track, frame):
        return track[frame - gs]
    values = compute_viou(span, (gs, ge), lambda t: at(boxes, t), lambda t: at(ref["gt_boxes"], t))
    return np.array([values[k] for k in METRICS])


def sample_scores(ds, row, ref, fallback, selected):
    span = frame_span(selected, row, ds, ref)
    gs, ge = ref["gt"]
    frames = range(gs, ge + 1)
    if "tubes" in ref:
        tracks = {}
        owners = {}
        if [m.lower() for m in row["candidate_labels"]] != ["ptd", "devil"]:
            raise ValueError(f"Unexpected tube order for {row['sample_id']}")
        for method, proposal in zip(("PTD", "DeViL"), row["candidates"]):
            tube = ref["tubes"][method]
            owners[method] = frame_span(proposal, row, ds, ref)
            x = np.asarray(tube["xs_seconds"]) * (ref["fps"] * ref["scale"])
            y = np.asarray(tube["boxes_xyxy"])
            tracks[method] = np.stack([np.interp(frames, x, col) for col in y.T], axis=1).tolist() if len(x) else [None] * len(frames)
        aggregate = [next((tracks[m][j] for m in ("PTD", "DeViL")
                           if owners[m][0] <= t < owners[m][1] and tracks[m][j] is not None), None)
                     for j, t in enumerate(frames)]
        base = {m: measure(owners[m], ref, track) for m, track in tracks.items()}
    else:
        tracks = ref["tracks"]
        owners = {m: list(map(round, row["baseline_frames"][m])) for m in row["candidate_labels"]}
        def owner(t):
            covering = [m for m, (a, b) in owners.items() if a <= t < b]
            return covering[0] if len(covering) == 1 else fallback
        aggregate = [tracks[owner(t)]["boxes"][j] for j, t in enumerate(frames)]
        base = {m: measure(tracks[m]["span"], ref, tracks[m]["boxes"]) for m in owners}
    return {**base, "VERDICT": measure(span, ref, aggregate)}


def evaluate_methods(bundle, setting, fresh, annotations):
    from src.method_inputs import aligned_rows, proposal_row, setting_for

    ds, pair = setting.split("/")
    dataset, config = setting_for(bundle, ds, pair)
    methods = config["methods"]
    benchmark = Annotations(annotations, ds)
    totals = defaultdict(lambda: np.zeros(4))
    seen = set()
    errors = scored_errors = 0
    for meta, tracks in aligned_rows(bundle, dataset, methods):
        row = proposal_row(meta, tracks, methods)
        sid = row["sample_id"]
        if sid in seen or sid not in fresh:
            raise ValueError(f"Missing prediction or duplicate sample {sid}")
        seen.add(sid)
        result = fresh[sid]
        tube = "times" in tracks[methods[0]]
        ref = dict(annotation_id=meta["annotation_id"], sample_id=sid,
                   annotation_digest=meta["ptd_annotation_digest" if tube else "annotation_digest"])
        if tube:
            ref.update(fps=meta["ptd_fps"], limit=meta["frame_limit"], scale=meta["evaluation_scale"],
                       tubes={m: dict(xs_seconds=tracks[key]["times"], boxes_xyxy=tracks[key]["boxes"])
                              for m, key in zip(("PTD", "DeViL"), methods)})
        ref["gt"], ref["gt_boxes"], seconds = benchmark.ground_truth(ref)
        gs, ge = ref["gt"]
        if not tube:
            ref["tracks"] = {}
            for m, track in tracks.items():
                start = track["first_frame"]
                boxes = track["boxes"]
                cropped = [boxes[t-start] if 0 <= t-start < len(boxes) else None for t in range(gs, ge+1)]
                ref["tracks"][m] = dict(span=track["score_frames"], boxes=cropped)
            if ds == "hc-v1":
                row["baseline_frames"]["gt_sted"] = ref["gt"]
                row["gt_seconds"] = seconds
            else:
                row["video_meta"] = meta
        if result.get("native_length_error"):
            if "18000" not in str(result["native_length_error"]):
                raise ValueError(f"Unexpected inference error for {sid}")
            errors += 1
            selected = None
        else:
            scored_errors += int(bool(had_native_length_error(result)))
            selected = result["prediction_seconds"]
        if len(methods) == 3:
            if selected is not None:
                scale, offset = meta["seconds_to_frame"]
                span = [math.floor(x * scale + offset + 1e-8) for x in selected]
                totals["VERDICT"] += measure(span, ref, ref["tracks"]["TA-STVG"]["boxes"])
            else:
                totals["VERDICT"] += np.zeros(4)
        else:
            for m, values in sample_scores(ds, row, ref, config["overlap_source"], selected).items():
                totals[m] += values
    if seen != fresh.keys() or len(seen) != COUNTS[ds]:
        raise ValueError("Prediction shards must match the complete reference roster")
    values = {m: (100 * v / len(seen)).tolist() for m, v in totals.items()}
    report = dict(n=len(seen), metrics=list(METRICS), percent=values, native_length_errors=errors,
                  scored_samples_with_native_length_error=scored_errors)
    baselines = [v for m, v in values.items() if m != "VERDICT"]
    if baselines:
        report["gains_pp"] = (np.array(values["VERDICT"]) - np.max(baselines, axis=0))[:2].tolist()
    return report


def evaluate(bundle_path, setting=None, fresh=None, annotations=None, inter=False):
    with ZipFile(bundle_path) as bundle:
        guide = json.loads(bundle.read("table.json"))
        results = {}
        loaded_dataset = None
        if inter or (setting and setting.startswith("vid/")):
            if "inter" not in guide:
                raise ValueError("This input archive lacks the VidSTG interrogative replay. Download the updated verdict-inputs.zip.")
            table = guide["inter"]
            required = {"vid/CG_TA", "vid/TA_STCAT", "vid/CG_STCAT"}
            archived = {e["dataset"] + "/" + e["pair"] for e in table["settings"]}
            if not (required <= archived <= required | {"vid/PTD_DeViL"}):
                raise ValueError("Invalid VidSTG interrogative table")
        else:
            table = guide
        entries = table["settings"]
        keys = [e["dataset"] + "/" + e["pair"] for e in entries]
        if len(set(keys)) != len(keys) or set(keys) != set(table["paper"]["verdict"]):
            raise ValueError("Bundle and paper settings disagree")
        if setting and setting not in keys:
            raise ValueError("Unknown setting: " + setting)
        for entry in entries:
            ds, pair = entry["dataset"], entry["pair"]
            if setting and ds + "/" + pair != setting:
                continue
            if guide.get("external_annotations") and ds != loaded_dataset:
                benchmark = Annotations(annotations, ds)
                loaded_dataset = ds
            records = {}
            for row in rows(bundle, entry["records"]):
                sid = row["sample_id"]
                if sid in records:
                    raise ValueError(f"Duplicate sample {sid}")
                records[sid] = row
            n = len(records)
            if n != COUNTS[ds]:
                raise ValueError(f"Wrong roster for {ds}: {n}")
            if fresh is not None and fresh.keys() != records.keys():
                raise ValueError("Prediction shards must match the complete reference roster")
            totals = defaultdict(lambda: np.zeros(4))
            for ref in rows(bundle, entry["reference"]):
                row = records.pop(ref["sample_id"])
                if guide.get("external_annotations"):
                    ref["gt"], ref["gt_boxes"], seconds = benchmark.ground_truth(ref)
                    if ds == "hc-v1" and "tubes" not in ref:
                        row["baseline_frames"]["gt_sted"] = ref["gt"]
                        row["gt_seconds"] = seconds
                if fresh is None:
                    selected = prediction(row)
                    if selected != row["archived_span"]:
                        raise ValueError(f"Replay differs from archived selection: {row['sample_id']}")
                else:
                    new = fresh[row["sample_id"]]
                    selected = None if new.get("native_length_error") else new["prediction_seconds"]
                for m, values in sample_scores(ds, row, ref, entry["fallback"], selected).items():
                    totals[m] += values
            if records:
                raise ValueError(f"Missing frame references for {ds}/{pair}")
            values = {m: (100 * v / n).tolist() for m, v in totals.items()}
            baselines = [v for m, v in values.items() if m != "VERDICT"]
            gains = np.asarray(values["VERDICT"]) - np.max(baselines, axis=0)
            results[f"{ds}/{pair}"] = {"n": n, "percent": values, "gains_pp": gains[:2].tolist()}
            print(ds, pair, n, *(f"{v:.2f}" for v in values["VERDICT"]), flush=True)
        return results, table["paper"]


def compare(results, paper):
    observed = {"verdict": {}, "gains_pp": {}, "upstream": {}}
    for setting, result in results.items():
        dataset = setting.split("/")[0]
        observed["verdict"][setting] = result["percent"]["VERDICT"]
        observed["gains_pp"][setting] = result["gains_pp"]
        for method, values in result["percent"].items():
            if method == "VERDICT":
                continue
            previous = observed["upstream"].setdefault(dataset + "/" + method, values)
            if not np.allclose(previous, values, atol=1e-10, rtol=0):
                raise ValueError(f"Inconsistent upstream scores for {dataset}/{method}")
    comparison = {}
    for group, settings in observed.items():
        differences = []
        total = 0
        for key, values in settings.items():
            expected = paper[group][key]
            for metric, actual, target in zip(paper["metrics"], values, expected):
                total += 1
                if f"{actual:.2f}" != f"{target:.2f}":
                    differences.append(dict(setting=key, metric=metric, paper=target, computed=actual))
        comparison[group] = dict(matched=total-len(differences), total=total, differences=differences)
        print(f"{group}: {total-len(differences)}/{total} match the printed table")
        for diff in differences:
            print(" ", diff["setting"], diff["metric"], f"{diff['computed']:.2f}", "(paper", str(diff["paper"]) + ")")
    return comparison


def three_input(bundle_path, annotations=None):
    with ZipFile(bundle_path) as bundle:
        external = json.loads(bundle.read("table.json")).get("external_annotations")
        benchmark = Annotations(annotations, "hc-v1") if external else None
        predictions = {}
        references = {}
        for key, target in (("evidence", predictions), ("references", references)):
            for row in rows(bundle, f"three/{key}.jsonl.gz"):
                sid = row["sample_id"]
                if sid in target:
                    raise ValueError(f"Duplicate three-input sample {sid}")
                if key == "references" and benchmark:
                    span, boxes, _ = benchmark.ground_truth(row)
                    row["gt_frames"] = span
                    row["gt_boxes"] = {str(span[0] + i): b for i, b in enumerate(boxes)}
                target[sid] = replay_three_input(row) if key == "evidence" else row
        return score(predictions, references, "hc-v1", 1160)
