"""Chunk vLLM requests by llm_batch_size to limit GPU memory use."""
from __future__ import annotations

import argparse
from typing import List, Optional, Sequence

from PIL import Image
from evidence.vllm_client import VLLMClient


class ChunkedVLLMClient(VLLMClient):
    def __init__(self, args: argparse.Namespace):
        super().__init__(args)
        self.llm_batch_size = max(1, int(getattr(args, "llm_batch_size", 1)))

    def _in_batches(self, generate, prompts, media, **options):
        prompts, media = list(prompts), list(media)
        size = self.llm_batch_size
        if len(prompts) <= size:
            return generate(prompts, media, **options)
        outputs = []
        for start in range(0, len(prompts), size):
            end = start + size
            outputs.extend(generate(prompts[start:end], media[start:end], **options))
        return outputs

    def batch_chat(
        self,
        prompts: Sequence[str],
        images_list: Optional[Sequence[Optional[List[Image.Image]]]] = None,
        max_tokens: int = 512,
        temperature: Optional[float] = None,
    ) -> List[str]:
        images = images_list if images_list is not None else [None] * len(prompts)
        return self._in_batches(
            super().batch_chat, prompts, images, max_tokens=max_tokens, temperature=temperature,
        )

    batch_chat_images = batch_chat

    def batch_chat_video(
        self,
        prompts: Sequence[str],
        video_paths: Sequence[str],
        *,
        max_tokens: int = 256,
        video_fps: float = 2.0,
        temperature: Optional[float] = None,
    ) -> List[str]:
        return self._in_batches(
            super().batch_chat_video, prompts, video_paths,
            max_tokens=max_tokens, video_fps=video_fps, temperature=temperature,
        )
