"""Equivalent token-row copies for vLLM's broadcast-row embedding merge.

No model/config/input changes. Avoid the elementwise int64 prefix-sum workspace
of CUDA masked_scatter_ (8192 * 12288 * 8 == 768 MiB for Qwen3-VL DeepStack).
"""

import json, os, time, hashlib
from pathlib import Path


def install(module):
    import torch

    original = module._merge_multimodal_embeddings
    if getattr(original, "low_workspace_token_rows", False):
        return
    flatten = module._flatten_embeddings
    checked = set()
    receipt_dir = Path(os.environ["DEBATE_RECEIPT_DIR"])

    def merge(inputs_embeds, multimodal_embeddings, is_multimodal):
        if len(multimodal_embeddings) == 0:
            return inputs_embeds
        if (
            inputs_embeds.ndim != 2
            or is_multimodal.ndim != 1
            or len(is_multimodal) != len(inputs_embeds)
            or is_multimodal.dtype != torch.bool
        ):
            return original(inputs_embeds, multimodal_embeddings, is_multimodal)
        source = flatten(multimodal_embeddings).to(dtype=inputs_embeds.dtype)
        if source.ndim != 2 or source.shape[1] != inputs_embeds.shape[1]:
            return original(inputs_embeds, multimodal_embeddings, is_multimodal)
        indices = torch.nonzero(is_multimodal, as_tuple=True)[0]
        n = indices.numel()
        if len(source) < n:
            raise ValueError(
                f"Attempted to assign {len(source)} multimodal tokens to {n} placeholders"
            )
        # nonzero produces unique, ascending token indices. There is no reduction,
        # arithmetic, duplicate destination, resampling, or change of token order.
        key = (str(inputs_embeds.device), str(inputs_embeds.dtype), inputs_embeds.shape[1])
        reference_rows = None
        if inputs_embeds.is_cuda and key not in checked:
            # One CPU copy oracle on an existing initialization/inference invocation;
            # this is not another generate/model call and allocates no extra GPU tensor.
            reference_rows = inputs_embeds.detach().cpu()
            reference_rows.masked_scatter_(
                is_multimodal.detach().cpu().unsqueeze(-1), source.detach().cpu()
            )
        storage_ptr = inputs_embeds.data_ptr()
        inputs_embeds.index_copy_(0, indices, source[:n])
        assert inputs_embeds.data_ptr() == storage_ptr
        if reference_rows is not None:
            actual = inputs_embeds.detach().cpu()
            assert torch.equal(
                actual.contiguous().view(torch.uint8), reference_rows.contiguous().view(torch.uint8)
            ), "Embedding merge copy differs from original CPU oracle"
            receipt_dir.mkdir(exist_ok=True)
            proof = dict(
                at=time.time(),
                pid=os.getpid(),
                shape=list(inputs_embeds.shape),
                dtype=str(inputs_embeds.dtype),
                selected_rows=n,
                source_rows=len(source),
                bitwise_cpu_oracle_equal=True,
                original_input_storage_preserved=True,
                original_prefix_workspace_bytes=inputs_embeds.numel() * 8,
                row_index_bytes=indices.numel() * indices.element_size(),
                no_additional_model_call=True,
                implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            )
            receipt_path = receipt_dir / (
                str(os.getpid()) + "_" + str(inputs_embeds.shape[1]) + ".json"
            )
            pending_path = receipt_path.with_suffix(".pending")
            pending_path.write_text(json.dumps(proof, ensure_ascii=True))
            os.replace(pending_path, receipt_path)
            checked.add(key)
        return inputs_embeds

    merge.low_workspace_token_rows = True
    merge.original = original
    module._merge_multimodal_embeddings = merge
