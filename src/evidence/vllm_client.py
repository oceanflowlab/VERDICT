"""Batch inference with vLLM and Qwen3-VL."""
from __future__ import annotations

import argparse
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from typing import Any, Dict, List, Optional, Sequence

from transformers import AutoProcessor
from PIL import Image

from . import get_debate_tmpdir

try:
    from vllm import LLM, SamplingParams
except Exception as e:  # pragma: no cover
    LLM = None
    SamplingParams = None
    _VLLM_IMPORT_ERROR = e
else:
    _VLLM_IMPORT_ERROR = None


def _generate_timeout_sec(args: Optional[argparse.Namespace] = None) -> float:
    """Per-call timeout for llm.generate; prevents silent hangs after mm-cache bugs."""
    if args is not None:
        v = getattr(args, "vllm_generate_timeout_sec", None)
        if v is not None:
            try:
                return max(30.0, float(v))
            except (TypeError, ValueError):
                pass
    env = os.environ.get("VLLM_GENERATE_TIMEOUT_SEC", "").strip()
    if env:
        try:
            return max(30.0, float(env))
        except ValueError:
            pass
    return 600.0


class VLLMClient:
    def __init__(self, args: argparse.Namespace):
        if LLM is None or SamplingParams is None:
            raise RuntimeError(f"Failed to import vLLM: {_VLLM_IMPORT_ERROR}")

        self.args = args
        self.processor = AutoProcessor.from_pretrained(args.model_path, local_files_only=True)
        self.llm = self._create_llm(args)

        self.temperature = 0.0
        self.top_p = 1.0

    def _create_llm(self, args: argparse.Namespace):
        # Disable the vLLM 0.19 multimodal cache by default: a missing cache key can stall generation.
        mm_cache_gb = getattr(args, "mm_processor_cache_gb", None)
        if mm_cache_gb is None:
            env = os.environ.get("VLLM_MM_PROCESSOR_CACHE_GB", "").strip()
            mm_cache_gb = float(env) if env else 0.0
        else:
            mm_cache_gb = float(mm_cache_gb)

        kwargs = dict(
            model=args.model_path,
            trust_remote_code=True,
            tensor_parallel_size=args.tensor_parallel_size,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_model_len=args.max_model_len,
            enforce_eager=bool(getattr(args, "enforce_eager", False)),
        )

        try:
            llm = LLM(
                **kwargs,
                limit_mm_per_prompt={"image": args.max_images_per_prompt},
                mm_processor_cache_gb=mm_cache_gb,
            )
            print(
                f"[vllm] mm_processor_cache_gb={mm_cache_gb} "
                f"generate_timeout_sec={_generate_timeout_sec(args)}",
                flush=True,
            )
            return llm
        except TypeError:
            try:
                return LLM(
                    **kwargs,
                    limit_mm_per_prompt={"image": args.max_images_per_prompt},
                )
            except TypeError:
                try:
                    return LLM(**kwargs)
                except TypeError:
                    # Older versions lack enforce_eager.
                    kw = {k: v for k, v in kwargs.items() if k != "enforce_eager"}
                    return LLM(**kw)

    def shutdown_engine(self) -> None:
        """Release vLLM / CUDA memory so a fresh engine can be created."""
        try:
            llm = getattr(self, "llm", None)
            if llm is not None:
                for fn_name in ("shutdown", "close"):
                    fn = getattr(llm, fn_name, None)
                    if callable(fn):
                        try:
                            fn()
                        except Exception:
                            pass
                try:
                    del llm
                except Exception:
                    pass
        finally:
            self.llm = None
        try:
            import gc

            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except Exception:
            pass

    def reinit_engine(self, args: Optional[argparse.Namespace] = None) -> None:
        """Tear down the current engine and recreate it (for EngineDead / CUDA OOM recovery)."""
        if args is not None:
            self.args = args
        self.shutdown_engine()
        self.llm = self._create_llm(self.args)

    def _llm_generate(self, request_batch: List[Any], sampling_params: Any) -> Any:
        """llm.generate with hard timeout so mm-cache / ZMQ hangs become retriable."""
        if self.llm is None:
            raise RuntimeError("EngineDead: vLLM engine is None")
        timeout = _generate_timeout_sec(self.args)

        def _call():
            return self.llm.generate(
                request_batch, sampling_params=sampling_params, use_tqdm=False
            )

        # A timeout lets the caller recover if the engine stalls.
        with ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(_call)
            try:
                return fut.result(timeout=timeout)
            except FuturesTimeout as e:
                raise RuntimeError(
                    f"EngineDead: vLLM generate timeout after {timeout:.0f}s "
                    f"(n_req={len(request_batch)}; likely mm-cache/ZMQ hang)"
                ) from e

    def _build_vllm_image_request(self, images: Sequence[str | Image.Image], prompt_text: str) -> Dict[str, Any]:
        return self._build_media_request([{"type": "image", "image": image} for image in images], prompt_text)

    def _build_vllm_video_request(self, video_path: str, prompt_text: str, *, video_fps: float = 2.0) -> Dict[str, Any]:
        return self._build_media_request([{"type": "video", "video": video_path, "fps": float(video_fps)}], prompt_text)

    def _build_media_request(self, content: List[Dict[str, Any]], prompt_text: str) -> Dict[str, Any]:
        from qwen_vl_utils import process_vision_info

        content.append({"type": "text", "text": prompt_text})
        messages = [{"role": "user", "content": content}]

        prompt = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        image_patch_size = getattr(self.processor.image_processor, "patch_size", None)
        options = {"image_patch_size": image_patch_size} if image_patch_size is not None else {}
        image_inputs, video_inputs, video_kwargs = process_vision_info(
            messages, **options, return_video_kwargs=True, return_video_metadata=True,
        )

        mm_data: Dict[str, Any] = {}
        if image_inputs is not None:
            mm_data["image"] = image_inputs
        if video_inputs is not None:
            mm_data["video"] = video_inputs

        req: Dict[str, Any] = {"prompt": prompt, "multi_modal_data": mm_data}
        if video_kwargs is not None:
            req["mm_processor_kwargs"] = video_kwargs
        return req

    def _build_vllm_text_request(self, prompt_text: str) -> Dict[str, Any]:
        """Apply the chat template to text-only requests so Qwen3-VL does not return an empty response to a bare prompt."""
        messages = [{"role": "user", "content": [{"type": "text", "text": prompt_text}]}]
        prompt = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        return {"prompt": prompt}

    def batch_chat(
        self,
        prompts: Sequence[str],
        images_list: Optional[Sequence[Optional[List[Image.Image]]]] = None,
        max_tokens: int = 512,
        temperature: Optional[float] = None,
    ) -> List[str]:
        if images_list is None:
            images_list = [None for _ in prompts]
        assert len(prompts) == len(images_list)

        sampling_params = SamplingParams(
            temperature=self.temperature if temperature is None else temperature,
            top_p=self.top_p,
            max_tokens=max_tokens,
        )

        # With Qwen3-VL, vLLM chat can reject PIL input with 'Unknown part type: image'.
        # Pass images through the processor before calling generate().
        temp_files: List[str] = []
        try:
            request_batch: List[Any] = []
            for prompt, imgs in zip(prompts, images_list):
                if imgs:
                    paths: List[str] = []
                    scratch = get_debate_tmpdir()
                    for pil in imgs:
                        fd, path = tempfile.mkstemp(
                            suffix=".png", prefix="debate_img_", dir=scratch
                        )
                        os.close(fd)
                        pil.save(path)
                        temp_files.append(path)
                        paths.append(path)
                    request_batch.append(self._build_vllm_image_request(paths, prompt))
                else:
                    request_batch.append(self._build_vllm_text_request(prompt))

            outputs = self._llm_generate(request_batch, sampling_params)
            return [out.outputs[0].text if out.outputs else "" for out in outputs]
        finally:
            for p in temp_files:
                try:
                    os.remove(p)
                except OSError:
                    pass

    def batch_chat_video(
        self,
        prompts: Sequence[str],
        video_paths: Sequence[str],
        *,
        max_tokens: int = 256,
        video_fps: float = 2.0,
        temperature: Optional[float] = None,
    ) -> List[str]:
        assert len(prompts) == len(video_paths)
        if SamplingParams is None:
            raise RuntimeError("vLLM SamplingParams unavailable")

        sampling_params = SamplingParams(
            temperature=self.temperature if temperature is None else temperature,
            top_p=self.top_p,
            max_tokens=max_tokens,
        )
        request_batch = [
            self._build_vllm_video_request(vp, pt, video_fps=video_fps)
            for pt, vp in zip(prompts, video_paths)
        ]
        outputs = self._llm_generate(request_batch, sampling_params)
        return [out.outputs[0].text if out.outputs else "" for out in outputs]
