"""Run a frozen STVG debate profile on one explicitly assigned Linux GPU."""
import argparse
import copy
import gzip
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
DEFAULT_INPUTS = ROOT / "data" / "verdict-method-inputs.zip"
NATIVE_LENGTH_MESSAGE = "longer than the maximum model length of 18000"

def bundle_dataset(dataset):
    # Published input and replay archives use "vid" for the interrogative split.
    return "vid" if dataset == "vid-inter" else dataset

def had_native_length_error(row):
    if row.get("native_length_error"):
        return True
    if "had_native_length_error" in row:
        return row["had_native_length_error"]

    # Older base and A2 rows retain caught exceptions in stage and judge logs.
    def logged_error(value):
        if isinstance(value, dict):
            error = value.get("error")
            if isinstance(error, str) and NATIVE_LENGTH_MESSAGE in error:
                return True
            return any(logged_error(child) for child in value.values() if isinstance(child, (dict, list)))
        if isinstance(value, list):
            return any(logged_error(child) for child in value if isinstance(child, (dict, list)))
        return False

    result = row.get("result") or {}
    return logged_error(result.get("composite_prep")) or logged_error(result.get("dispute_region_logs"))

def read_json(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf8") as stream:
        return json.load(stream)

def load_inputs(options):
    if options.inputs.is_file():
        with ZipFile(options.inputs) as bundle:
            if "config.json" in bundle.namelist():
                from src.method_inputs import inference_inputs
                samples, boxes, options.frame_allowlist = inference_inputs(bundle, options)
            else:
                guide = json.loads(bundle.read("table.json"))
                setting = next((s for s in guide["inference"] if
                                (s["dataset"], s["pair"]) == (options.dataset, options.pair)), None)
                if setting is None:
                    raise ValueError("Select a published dataset and --pair from the README")
                def read_member(key):
                    with bundle.open(setting[key]) as packed, gzip.open(packed, "rt", encoding="utf8") as stream:
                        return json.load(stream)
                samples = read_member("samples")
                if any("query_digest" in row for row in samples):
                    from src.annotations import Annotations
                    annotations = Annotations(options.annotations, options.dataset)
                    for row in samples:
                        row["query"] = annotations.query(row)
                boxes = read_member("boxes")
                options.frame_allowlist = read_member("allowlist") if "allowlist" in setting else {}
    else:
        if options.pair:
            raise ValueError("--pair requires the main-table input ZIP")
        if options.dataset == "hc" and not (options.inputs / "metadata.json.gz").is_file():
            raise FileNotFoundError(options.inputs / "metadata.json.gz")
        samples = read_json(options.inputs / "samples.json.gz")
        boxes = read_json(options.inputs / "prompt_boxes.json.gz")
        options.frame_allowlist = read_json(options.inputs / "frame_allowlist.json.gz")
    ids = [row["sample_id"] for row in samples]
    expected = {"hc": 2000, "vid": 5693, "hc-v1": 1160, "hc-v2": 2000, "vid-decl": 4610}[options.dataset]
    if len(ids) != expected or len(set(ids)) != expected:
        raise ValueError("Invalid sample roster")
    indexed = {}
    for row in boxes:
        frames = row["predicted_subject_bbox"]
        for key in ("sample_id", "video_id", "id"):
            if row.get(key) is not None:
                indexed[str(row[key])] = frames
        if row.get("video_name"):
            indexed.setdefault(Path(row["video_name"]).stem, frames)
    if set(ids) - set(indexed):
        raise ValueError("Missing spatial predictions")
    for row in samples:
        rel = Path(row["video_path"])
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError("Unsafe media path")
        if options.videos:
            video = options.videos / rel
            if not video.is_file():
                raise FileNotFoundError(video)
            row["video_path"] = str(video.resolve())
    if options.dataset in ("hc", "hc-v2"):
        samples.sort(key=lambda row: hashlib.sha256(row["sample_id"].encode("utf-8")).digest())
    return samples, indexed

def configure_storage(parent):
    parent = parent.resolve(strict=True)
    mount = subprocess.check_output(["findmnt", "-n", "-o", "TARGET", "-T", str(parent)], text=True).strip()
    if mount in ("", "/", "/home", "/tmp", "/var/tmp") or any(parent.is_relative_to(Path(s)) for s in ("/home","/tmp","/var/tmp")):
        raise ValueError("Supply a writable dedicated data mount as --work")
    if os.statvfs(parent).f_bavail * os.statvfs(parent).f_frsize < 2.5 * 2**30:
        raise ValueError("Insufficient free data space")
    run = Path(tempfile.mkdtemp(prefix="debate-", dir=parent))
    for name in ("TMPDIR TMP TEMP XDG_CACHE_HOME HF_HOME HF_HUB_CACHE HF_DATASETS_CACHE TRANSFORMERS_CACHE TORCH_HOME TRITON_CACHE_DIR TORCHINDUCTOR_CACHE_DIR CUDA_CACHE_PATH VLLM_CACHE_ROOT FLASHINFER_WORKSPACE_BASE NUMBA_CACHE_DIR VLLM_CONFIG_ROOT XDG_CONFIG_HOME TORCH_EXTENSIONS_DIR VLLM_RPC_BASE_PATH MPLCONFIGDIR").split():
        folder = run / ("tmp" if name in ("TMPDIR","TMP","TEMP") else name.lower())
        folder.mkdir(exist_ok=True)
        os.environ[name] = str(folder)
    os.environ["DEBATE_TMPDIR"] = os.environ["TMPDIR"]
    os.environ["DEBATE_RECEIPT_DIR"] = str(run / "receipts")
    tempfile.tempdir = os.environ["TMPDIR"]
    return run

def _is_interaction_score(score):
    return (str(score.get("evidence_id", "")).strip().upper() in {"A2", "N2"}
            or score.get("evidence_type") == "interaction_or_spatial_relation")


def _apply_interaction_scores(original, delta, count=4):
    from debate.side_scores import update_side_scores
    out = copy.deepcopy(original)
    remaining = set(delta)
    for log in out["dispute_region_logs"]:
        key = log["region_key"]
        if key in delta:
            remaining.remove(key)
            added = delta[key]
            if log.get("debate_skipped") or any(_is_interaction_score(x) for x in log.get("evidence_scores", [])):
                raise ValueError(f"Unexpected baseline interaction scores for {key}")
            if not all(_is_interaction_score(x) for x in added):
                raise ValueError(f"Unexpected non-interaction scores for {key}")
            log.setdefault("evidence_scores", []).extend(copy.deepcopy(added))
        update_side_scores(log, count)
    if remaining:
        raise ValueError(f"Unmatched A2/N2 regions: {remaining}")
    return out


def rescore_interaction(baseline, client, sid, args):
    """Add Interaction scores to a saved sample using the standard evidence judges."""
    from dataclasses import asdict
    from debate.debate_stage import _EvidenceScoreTask, _is_interaction_evidence, _score_evidence_batch
    from evidence.frame_cache import ClipFrameCache
    from evidence.intervals import Interval
    from evidence.parsing import parse_evidence_output
    from evidence.video_media import get_video_meta, sample_times, time_to_fid
    from evidence.score_io import lookup_sam2_bbox_row_for_sample

    assert baseline["sample_id"] == sid
    if "exception" in baseline:
        message = baseline["exception"]
        assert "ValueError" in message and "18000" in message
        raise ValueError("preserved baseline native18000: " + message)

    original = baseline["result"]
    video = original["video_path"]
    assert Path(video).is_file(), video
    meta = get_video_meta(video)
    bbox = lookup_sam2_bbox_row_for_sample(args.sam2_bbox_by_sid, original)
    tasks = []
    groups = {}
    for log in original.get("dispute_region_logs", []):
        if log.get("debate_skipped"):
            continue
        assert not any(_is_interaction_score(score) for score in log.get("evidence_scores", []))
        region = log.get("region")
        if not isinstance(region, (list, tuple)) or len(region) != 2:
            continue
        try:
            clip = Interval(float(region[0]), float(region[1]))
        except (TypeError, ValueError):
            continue
        items = []
        for side in ("affirmative", "negative"):
            raw = str(log.get(f"raw_{side}_output_dims_1_3") or "")
            if not raw.strip():
                continue
            try:
                parsed = parse_evidence_output(raw, side, clip)
            except Exception:
                continue
            items.extend(item for item in parsed if _is_interaction_evidence(item))
        if not items:
            continue
        key = log["region_key"]
        assert key not in groups
        times = sample_times(clip, k=int(args.verify_frames_per_evidence), video_duration=meta.duration)
        cache = ClipFrameCache.build(video, meta, [time_to_fid(t, meta) for t in times])
        query = str(log.get("debate_query_dims_1_3") or log.get("original_query") or original.get("query") or "")
        begin = len(tasks)
        tasks.extend(_EvidenceScoreTask(query, clip, item, cache, None) for item in items)
        groups[key] = slice(begin, len(tasks))

    scores = _score_evidence_batch(client, video, meta, tasks, args, bbox)
    assert len(scores) == len(tasks)
    values = [asdict(score) for score in scores]
    for score in values:
        errors = [str(j["error"]) for j in score.get("video_judgments", []) if "error" in j]
        if score.get("text_judgment", {}).get("error"):
            errors.append(str(score["text_judgment"]["error"]))
        if errors:
            message = ";".join(errors)
            if "ValueError" in message and "18000" in message:
                raise ValueError(message)
            raise RuntimeError("A2/N2 score failed: " + message)

    delta = {key: values[indices] for key, indices in groups.items()}
    out = _apply_interaction_scores(original, delta, 3 + int(not args.skip_dim4_tc))
    out["_a2n2_delta"] = delta
    out["_a2n2_added_count"] = len(values)
    out["_a2n2_baseline_prediction"] = baseline["paper_f_pick_prediction"]
    return out


def infer(opts, samples, boxes):
    run = configure_storage(opts.work)
    print("Output directory", run, flush=True)
    config = read_json(ROOT / "config.json")
    profile = config["backend"]
    backend = ROOT / "backends"
    sys.path[:0] = [str(backend), str(ROOT / "src")]
    os.environ.update(profile["environment"], CUDA_VISIBLE_DEVICES=opts.gpu, CUDA_DEVICE_ORDER="PCI_BUS_ID",
                      VLLM_ENABLE_V1_MULTIPROCESSING="0", PYTHONDONTWRITEBYTECODE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_OFFLINE="1",
                      MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2")
    # The other thread counts were set above. NumExpr may inherit a malformed value.
    if "NUMEXPR_NUM_THREADS" in os.environ:
        try:
            valid = int(os.environ["NUMEXPR_NUM_THREADS"]) > 0
        except ValueError:
            valid = False
        if not valid:
            os.environ["NUMEXPR_NUM_THREADS"] = "1"
    import runpy
    # vLLM inspects models in a fresh interpreter. Install the same hooks there.
    prior_path = os.environ.get("PYTHONPATH")
    os.environ["PYTHONPATH"] = str(backend) + (os.pathsep + prior_path if prior_path else "")
    runpy.run_path(str(backend / "sitecustomize.py"))
    import numpy as np
    import torch
    import execution_policy as policy
    policy.configure_before_engine(torch, profile)
    from debate import pipeline
    from debate.vllm_wrapper import ChunkedVLLMClient
    from evidence import vllm_client as runtime
    from debate.span_selection import select_prediction
    from visual_inputs import install_direct_pil, install_video_cache
    from frame_reader import install as install_reader
    allowed = opts.frame_allowlist
    install_reader({str((opts.videos / k).resolve()): v for k,v in allowed.items()})
    install_video_cache(profile["vision_process_source_sha256"], validate_each_key_once=False)
    install_direct_pil(runtime, profile["vllm_client_source_sha256"])
    args = argparse.Namespace(**config["debate"], skip_a2n2=opts.interaction == "off")
    vars(args).update(model_path=str(opts.model.resolve(strict=True)), max_model_len=18000, tensor_parallel_size=1,
                      gpu_memory_utilization=0.95, llm_batch_size=32, seed=42, enforce_eager=False,
                      max_images_per_prompt=16, vllm_generate_timeout_sec=600, sam2_bbox_by_sid=boxes)
    original = runtime.LLM
    created = False
    def construct(*a, **kwargs):
        nonlocal created
        if created:
            raise RuntimeError("Unexpected engine reinitialization")
        created = True
        kwargs.update(copy.deepcopy(profile["kwargs"]), model=args.model_path)
        return original(*a, **kwargs)
    runtime.LLM = construct
    def seed():
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
    seed()
    client = ChunkedVLLMClient(args)
    class EngineFailure(BaseException):
        """Propagate an engine failure through per-region error handlers."""
    generate = client._llm_generate
    length_error_seen = False
    def checked_generate(*args, **kwargs):
        nonlocal length_error_seen
        try:
            return generate(*args, **kwargs)
        except ValueError as exc:
            if NATIVE_LENGTH_MESSAGE in str(exc):
                length_error_seen = True
                raise
            raise EngineFailure(str(exc)) from exc
        except Exception as exc:
            raise EngineFailure(str(exc)) from exc
    client._llm_generate = checked_generate
    seed()
    engine = client.llm.llm_engine.engine_core.engine_core
    policy.verify_and_patch_engine(torch, engine, profile)
    baseline = {}
    if opts.action == "a2":
        by_id = {row["sample_id"]: row for row in samples}
        for path in opts.baseline:
            with path.open(encoding="utf8") as stream:
                for line in stream:
                    row = json.loads(line)
                    sid = row["sample_id"]
                    if sid in baseline or sid not in by_id:
                        raise ValueError("Invalid or duplicate baseline ID: " + sid)
                    if row.get("interaction_scoring") == "on":
                        raise ValueError(f"{sid}: baseline already used Interaction scoring")
                    if "result" in row:
                        result = row["result"]
                        if result["candidates"] != by_id[sid]["candidates"]:
                            raise ValueError("Baseline candidates do not match " + sid)
                        result["video_path"] = by_id[sid]["video_path"]
                    baseline[sid] = row
        if set(baseline) != set(by_id):
            raise ValueError("Baseline must cover the full dataset")
    def process(row):
        if row.get("upstream_invalid"):
            return None
        client.llm.reset_prefix_cache()
        with tempfile.TemporaryDirectory(dir=run / "tmp") as folder:
            os.environ["DEBATE_TMPDIR"] = tempfile.tempdir = folder
            try:
                if opts.action == "a2":
                    base = baseline[row["sample_id"]]
                    if "native_length_error" in base:
                        raise ValueError(base["native_length_error"])
                    return rescore_interaction(base, client, row["sample_id"], copy.copy(args))
                return pipeline.process_sample(client, copy.deepcopy(row), copy.copy(args))
            finally:
                os.environ["DEBATE_TMPDIR"] = tempfile.tempdir = str(run / "tmp")
    for row in samples[:4]:
        process(row)
    client.llm.llm_engine.reset_encoder_cache()
    client.llm.reset_mm_cache()
    client.llm.reset_prefix_cache()
    with (run / "predictions.jsonl").open("x", encoding="utf8") as output:
        for row in samples[opts.shard::opts.shards]:
            sid = row["sample_id"]
            length_error_seen = opts.action == "a2" and had_native_length_error(baseline[sid])
            space = os.statvfs(run)
            if space.f_bavail * space.f_frsize < 2 * 2**30:
                raise RuntimeError("Data volume below 2 GiB")
            try:
                result = process(row)
                if result is None:
                    record = dict(sample_id=sid, prediction_seconds=row["fallback_span"],
                                  mode="prespecified_upstream_fallback", had_native_length_error=length_error_seen,
                                  interaction_scoring=opts.interaction)
                    output.write(json.dumps(record) + "\n")
                    output.flush()
                    continue
                decisions = {log["region_key"]: log for log in result["dispute_region_logs"]}
                span, base, mode = select_prediction(result["candidates"], decisions)
                base_prediction = base.as_list()
                prediction = span.as_list()
                record = dict(sample_id=sid,prediction_seconds=prediction,mode=mode,result=result,
                              paper_f_pick_prediction=base_prediction)
            except ValueError as exc:
                if "18000" not in str(exc) or "longer than" not in str(exc):
                    raise
                record = dict(sample_id=sid,prediction_seconds=None,native_length_error=str(exc))
            record["had_native_length_error"] = length_error_seen or bool(record.get("native_length_error"))
            record["interaction_scoring"] = opts.interaction
            output.write(json.dumps(record,ensure_ascii=False) + "\n")
            output.flush()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["check","infer","a2"])
    parser.add_argument("--dataset",choices=["hc-v1","hc-v2","vid-decl","vid-inter","hc","vid"],required=True)
    parser.add_argument("--pair", help="Upstream combination in the main-table input ZIP")
    parser.add_argument("--interaction", choices=["auto", "on", "off"], default="auto",
                        help="Score A2/N2 during inference (auto: on for VidSTG, off for HC-STVG)")
    parser.add_argument("--inputs", type=Path, default=DEFAULT_INPUTS, help="Input archive or extracted inputs directory")
    parser.add_argument("--annotations", type=Path, help="Local annotation directory for original benchmark queries")
    parser.add_argument("--videos",type=Path)
    parser.add_argument("--model",type=Path)
    parser.add_argument("--work",type=Path)
    parser.add_argument("--gpu",help="one explicitly assigned GPU index or UUID")
    parser.add_argument("--shards",type=int,default=1)
    parser.add_argument("--shard",type=int,default=0)
    parser.add_argument("--baseline",type=Path,nargs="+",help="Complete base prediction JSONL shards for a2")
    opts=parser.parse_args()
    display_dataset = opts.dataset
    opts.dataset = bundle_dataset(opts.dataset)
    if opts.action == "a2" and opts.interaction == "off":
        parser.error("a2 rescores Interaction and cannot be used with --interaction off")
    if opts.interaction == "auto":
        opts.interaction = (
            "on" if opts.dataset in ("vid", "vid-decl") or opts.action == "a2" else "off"
        )
    if not 0 <= opts.shard < opts.shards:
        parser.error("invalid shard index")
    if opts.action == "a2" and not opts.baseline:
        parser.error("a2 requires --baseline")
    if opts.action != "check" and (
        not all((opts.model, opts.work, opts.videos, opts.gpu)) or "," in opts.gpu
    ):
        parser.error("infer requires --model, --work, --videos, and one --gpu")
    samples, boxes = load_inputs(opts)
    print(
        f"{display_dataset}: {len(samples)} unique samples with spatial inputs verified; "
        f"Interaction (A2/N2) scoring: {opts.interaction}",
        flush=True,
    )
    if opts.action != "check":
        infer(opts, samples, boxes)


if __name__ == "__main__":
    main()
