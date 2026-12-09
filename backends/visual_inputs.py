"""Preprocess local video requests and pass eligible RGB images directly to vLLM."""

import collections
import hashlib
import inspect
import json
import threading
import time
from pathlib import Path


def install_video_cache(
    expected_source_sha256, max_bytes=512 * 1024**2, validate_each_key_once=True
):
    import torch, qwen_vl_utils
    from qwen_vl_utils import vision_process as vp

    assert hashlib.sha256(Path(vp.__file__).read_bytes()).hexdigest() == expected_source_sha256
    original = vp.process_vision_info
    signature = inspect.signature(original)
    cache = collections.OrderedDict()
    disabled = set()
    lock = threading.RLock()
    stats = dict(
        calls=0,
        hits=0,
        misses=0,
        validation_calls=0,
        validation_failures=0,
        fallbacks=0,
        evictions=0,
        bytes=0,
        hash_seconds=0.0,
        clone_seconds=0.0,
        original_seconds=0.0,
        model_calls=0,
        only_CPU_visual_inputs_cached=True,
        per_key_fresh_revalidation_enabled=validate_each_key_once,
        clone_equivalence_checks=0,
    )

    def clone(value):
        if isinstance(value, torch.Tensor):
            assert (
                value.device.type == "cpu"
                and value.layout == torch.strided
                and value.storage_offset() == 0
            )
            out = value.clone(memory_format=torch.preserve_format)
            assert (
                out.shape == value.shape
                and out.stride() == value.stride()
                and out.dtype == value.dtype
            )
            return out
        if type(value) in (tuple, list):
            return type(value)(clone(v) for v in value)
        if type(value) is dict:
            return {k: clone(v) for k, v in value.items()}
        assert value is None or type(value) in (str, int, float, bool), type(value)
        return value

    def equal(a, b):
        if type(a) is not type(b):
            return False
        if isinstance(a, torch.Tensor):
            return (
                a.device.type == b.device.type == "cpu"
                and a.dtype == b.dtype
                and a.shape == b.shape
                and a.stride() == b.stride()
                and a.storage_offset() == b.storage_offset()
                and torch.equal(a, b)
            )
        if type(a) in (tuple, list):
            return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
        if type(a) is dict:
            return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
        return a == b

    def size(v):
        if isinstance(v, torch.Tensor):
            return v.numel() * v.element_size()
        if type(v) in (tuple, list):
            return sum(size(x) for x in v)
        if type(v) is dict:
            return sum(size(x) for x in v.values())
        return 0

    def uncached(args, kwargs):
        t = time.perf_counter()
        try:
            return original(*args, **kwargs)
        finally:
            stats["original_seconds"] += time.perf_counter() - t

    def wrapped(*args, **kwargs):
        with lock:
            stats["calls"] += 1
            try:
                bound = signature.bind(*args, **kwargs)
                bound.apply_defaults()
                params = dict(bound.arguments)
                infos = vp.extract_vision_info(params.pop("conversations"))
                if (
                    len(infos) != 1
                    or infos[0].get("type") != "video"
                    or not isinstance(infos[0].get("video"), str)
                ):
                    raise ValueError("Conservative video-only scope")
                info = dict(infos[0])
                path = Path(info.pop("video"))
                if not path.is_file():
                    raise ValueError("Local files only")
                t = time.perf_counter()
                before = path.stat()
                h = hashlib.sha256()
                with path.open("rb") as f:
                    for chunk in iter(lambda: f.read(1024**2), b""):
                        h.update(chunk)
                after = path.stat()
                stats["hash_seconds"] += time.perf_counter() - t
                assert (before.st_ino, before.st_size, before.st_mtime_ns) == (
                    after.st_ino,
                    after.st_size,
                    after.st_mtime_ns,
                )
                key = json.dumps(
                    [h.hexdigest(), info, params], sort_keys=True, separators=(",", ":")
                )
            except (Exception, AssertionError):
                stats["fallbacks"] += 1
                return uncached(args, kwargs)
            if key in disabled:
                stats["fallbacks"] += 1
                return uncached(args, kwargs)
            if key not in cache:
                stats["misses"] += 1
                out = uncached(args, kwargs)
                try:
                    stored = clone(out)
                    n = size(stored)
                except (Exception, AssertionError):
                    disabled.add(key)
                    stats["fallbacks"] += 1
                    return out
                if n > max_bytes:
                    stats["fallbacks"] += 1
                    return out
                while cache and stats["bytes"] + n > max_bytes:
                    _, old = cache.popitem(last=False)
                    stats["bytes"] -= old["bytes"]
                    stats["evictions"] += 1
                if not validate_each_key_once:
                    assert equal(stored, out), (
                        "CPU insertion clone differs from its fresh reference"
                    )
                    stats["clone_equivalence_checks"] += 1
                cache[key] = dict(value=stored, bytes=n, validated=not validate_each_key_once)
                stats["bytes"] += n
                return out
            entry = cache[key]
            cache.move_to_end(key)
            if not entry["validated"]:
                stats["validation_calls"] += 1
                out = uncached(args, kwargs)
                if not equal(entry["value"], out):
                    stats["validation_failures"] += 1
                    stats["bytes"] -= entry["bytes"]
                    del cache[key]
                    disabled.add(key)
                    return out
                entry["validated"] = True
                return out
            t = time.perf_counter()
            out = clone(entry["value"])
            stats["clone_seconds"] += time.perf_counter() - t
            stats["hits"] += 1
            return out

    qwen_vl_utils.process_vision_info = wrapped
    vp.process_vision_info = wrapped
    return dict(stats=stats, original=original, wrapped=wrapped, equal=equal)


def install_direct_pil(runtime_module, expected_source_sha256):
    from PIL import Image

    assert (
        hashlib.sha256(Path(runtime_module.__file__).read_bytes()).hexdigest()
        == expected_source_sha256
    )
    cls = runtime_module.VLLMClient
    original = cls.batch_chat
    stats = dict(
        batch_calls=0,
        direct_batches=0,
        direct_images=0,
        fallback_batches=0,
        request_build_seconds=0.0,
        model_calls_reused=0,
        NN_responses_cached=False,
        plain_RGB_empty_metadata_only=True,
    )

    def batch_chat(self, prompts, images_list=None, max_tokens=512, temperature=None):
        stats["batch_calls"] += 1
        if images_list is None:
            images_list = [None for _ in prompts]
        assert len(prompts) == len(images_list)
        eligible = type(prompts) in (list, tuple) and type(images_list) in (list, tuple)
        if eligible:
            for images in images_list:
                if images is None:
                    continue
                if type(images) not in (list, tuple) or any(
                    not isinstance(x, Image.Image) or x.mode != "RGB" or bool(x.info)
                    for x in images
                ):
                    eligible = False
                    break
        if not eligible:
            stats["fallback_batches"] += 1
            return original(
                self,
                prompts,
                images_list=images_list,
                max_tokens=max_tokens,
                temperature=temperature,
            )
        sampling = runtime_module.SamplingParams(
            temperature=self.temperature if temperature is None else temperature,
            top_p=self.top_p,
            max_tokens=max_tokens,
        )
        begin = time.perf_counter()
        requests = []
        count = 0
        for prompt, images in zip(prompts, images_list):
            if images:
                requests.append(self._build_vllm_image_request(images, prompt))
                count += len(images)
            else:
                requests.append(self._build_vllm_text_request(prompt))
        stats["request_build_seconds"] += time.perf_counter() - begin
        stats["direct_batches"] += 1
        stats["direct_images"] += count
        outputs = self._llm_generate(requests, sampling)
        return [out.outputs[0].text if out.outputs else "" for out in outputs]

    cls.batch_chat = batch_chat
    return dict(stats=stats, original=original, wrapped=batch_chat)
