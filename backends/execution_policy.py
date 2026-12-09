"""Configure the RTX 4090 backend and verify the initialized engine."""

import os

MODEL = "Qwen/Qwen3-VL-8B-Instruct"


def validate_profile(profile):
    kwargs = profile["kwargs"]
    compilation = kwargs["compilation_config"]
    allowed = {
        "model",
        "trust_remote_code",
        "tensor_parallel_size",
        "gpu_memory_utilization",
        "max_model_len",
        "enforce_eager",
        "limit_mm_per_prompt",
        "mm_processor_cache_gb",
        "dtype",
        "max_num_batched_tokens",
        "max_num_seqs",
        "kv_cache_memory_bytes",
        "cpu_offload_gb",
        "seed",
        "enable_chunked_prefill",
        "enable_prefix_caching",
        "compilation_config",
        "async_scheduling",
        "mm_encoder_attn_backend",
    }
    assert set(kwargs) <= allowed and kwargs["trust_remote_code"] is True
    assert kwargs["model"] == MODEL and kwargs["dtype"] == "bfloat16"
    assert kwargs["tensor_parallel_size"] == 1 and kwargs["max_model_len"] == 18000
    assert kwargs["max_num_seqs"] == 256 and kwargs["max_num_batched_tokens"] == 8192
    assert kwargs["enable_prefix_caching"] is False and kwargs["async_scheduling"] is False
    assert kwargs["enable_chunked_prefill"] is True and kwargs["enforce_eager"] is False
    assert kwargs["cpu_offload_gb"] == 0 and kwargs["gpu_memory_utilization"] == 0.95
    assert kwargs["limit_mm_per_prompt"] == {"image": 16}
    assert kwargs["mm_processor_cache_gb"] == 1 and kwargs["seed"] == 0
    assert profile["application_batch"] == 32 and profile["multiprocessing"] == "0"
    assert profile["reset_prefix_before_each_sample"] is True
    assert profile["CPU_video_cache_validate_each_key_once"] is False
    assert profile["direct_PIL_requests"] and not profile["combine_independent_score_batches"]
    assert not profile.get("CPU_image_resize_cache_v2", False)
    assert not profile.get("cpu_affinity")
    assert not profile.get("reset_encoder_and_mm_before_each_sample", False)
    assert not profile.get("empty_allocator_before_each_sample", False)
    assert profile["blas_backend"] == "cublaslt"
    assert profile["precision_reduction_mode"] == "unchanged"
    assert profile["environment"] == {
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "PYTORCH_ALLOC_CONF": "expandable_segments:True",
    }
    tokens, remainder = divmod(kwargs["kv_cache_memory_bytes"], 147456)
    assert not remainder and tokens == 19424
    threads = profile.get("runtime_CPU_threads", profile.get("cpu_threads", 2))
    assert threads == 2
    assert compilation["mode"] == 0 and compilation["cudagraph_mode"] == "FULL_DECODE_ONLY"
    assert set(compilation) == {"mode", "cudagraph_mode", "cudagraph_capture_sizes"}
    assert not compilation.get("compile_mm_encoder", False) and not compilation.get(
        "cudagraph_mm_encoder", False
    )
    assert kwargs["mm_encoder_attn_backend"] == "FLASHINFER"
    assert compilation["cudagraph_capture_sizes"] == [1, 2, 4, 8, 16, 32]
    assert profile["uniform_hardware_selection_policy_applies_to_every_sample"]
    assert profile["no_GT_SID_or_model_output_routing"]


def configure_before_engine(torch, profile):
    capability = torch.cuda.get_device_capability()
    name = torch.cuda.get_device_name()
    if capability != (8, 9) or name.removeprefix("NVIDIA ") != "GeForce RTX 4090":
        raise ValueError(
            f"This backend requires a GeForce RTX 4090 (SM89). Found {name} {capability}."
        )
    validate_profile(profile)
    os.environ.update(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
    torch.backends.cuda.preferred_blas_library(profile["blas_backend"])
    assert torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction is True
    assert torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction is True


def verify_and_patch_engine(torch, engine, profile):
    runner = engine.model_executor.driver_worker.worker.model_runner
    scheduler = engine.scheduler
    compilation = runner.compilation_config
    visual = runner.get_model().visual
    kwargs = profile["kwargs"]
    assert torch.get_num_threads() == 2
    assert str(runner.dtype) == "torch.bfloat16"
    assert scheduler.scheduler_config.max_num_seqs == kwargs["max_num_seqs"]
    assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
    assert int(getattr(compilation.mode, "value", compilation.mode)) == 0
    assert (
        list(compilation.cudagraph_capture_sizes)
        == kwargs["compilation_config"]["cudagraph_capture_sizes"]
    )
    assert runner.max_model_len == scheduler.max_model_len == kwargs["max_model_len"]
    assert str(visual.attn_backend).split(".")[-1] == kwargs["mm_encoder_attn_backend"]
    assert scheduler.kv_cache_config.num_blocks * scheduler.block_size == 19424
    assert runner.speculative_config is None
    assert not scheduler.scheduler_config.async_scheduling
    assert engine.model_executor.max_concurrent_batches == 1
    assert not runner.use_async_spec_decode
    assert os.environ.get("PYTORCH_ALLOC_CONF") == "expandable_segments:True"
    assert os.environ.get("PYTORCH_CUDA_ALLOC_CONF") is None
    assert torch.cuda.memory.get_allocator_backend() == "native"
    assert any(s.get("is_expandable", False) for s in torch.cuda.memory_snapshot())
    assert getattr(runner, "encoder_cudagraph_manager", None) is None, (
        "Encoder graph would bypass the projection patch"
    )

    from patch_projection import install

    install(torch, visual)
