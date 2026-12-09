"""Keep the FP32 projection and fuse bias addition with the BF16 cast."""

import hashlib, inspect, time
from pathlib import Path
import triton
import triton.language as tl

CONV_SHA = "d6264c05c69aeffb2451d39f5f1b09924dde1b006cf4674f0e7060e35c9ad971"
VISUAL_SHA = "78ef9783baa036b471fe3773d709ecfb631523e17c6013a5b31ba659df86438a"
CUSTOM_OP_SHA = "4b4ba01623005d6a93698eaec007a934dd512bf9ec7241090927de819621de2e"


@triton.jit
def _bias_and_bf16_store(GEMM, BIAS, OUT, SIZE, N: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < SIZE
    accumulator = tl.load(GEMM + offsets, mask=mask, other=0).to(tl.float32)
    bias = tl.load(BIAS + (offsets % N), mask=mask, other=0).to(tl.float32)
    # Match reference out.add_(bias.float()) then out.to(BF16), in that order.
    result = accumulator + bias
    tl.store(OUT + offsets, result.to(tl.bfloat16), mask=mask)


def _tensor_sha(torch, x):
    return hashlib.sha256(
        x.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes()
    ).hexdigest()


def _matrices(torch, proj, x):
    assert x.ndim == 5 and x.dtype == proj.weight.dtype == torch.bfloat16
    assert proj.enable_linear and tuple(proj.kernel_size) == tuple(proj.stride)
    assert tuple(x.shape[2:]) == tuple(proj.kernel_size)
    assert proj.groups == 1 and not any(proj.padding) and all(v == 1 for v in proj.dilation)
    assert x.shape[1] == proj.in_channels and tuple(proj.weight.shape) == (1152, 3, 2, 16, 16)
    assert (
        proj.bias is not None
        and proj.bias.dtype == torch.bfloat16
        and tuple(proj.bias.shape) == (1152,)
    )
    assert proj.bias.is_contiguous() and proj.bias.stride(0) == 1
    return x.reshape(x.shape[0], proj.input_size), proj.weight.view(
        proj.out_channels, proj.input_size
    ).t()


def project(torch, proj, x):
    operands, weight = _matrices(torch, proj, x)
    gemm = torch.ops.aten.mm.dtype(operands, weight, out_dtype=torch.float32)
    rows, n = gemm.shape
    assert gemm.dtype == torch.float32 and n == proj.out_channels
    assert gemm.is_contiguous() and gemm.stride() == (n, 1)
    out = torch.empty((rows, n), device=x.device, dtype=torch.bfloat16)
    size = rows * n
    _bias_and_bf16_store[(triton.cdiv(size, 1024),)](
        gemm, proj.bias, out, SIZE=size, N=n, BLOCK=1024
    )
    return out.view(rows, 1, 1, 1, n).permute(0, 4, 1, 2, 3)


def install(torch, visual):
    assert str(torch.__version__) == "2.10.0+cu129" and str(triton.__version__) == "3.6.0"
    assert type(visual).__name__ == "Qwen3_VisionTransformer"
    assert (
        hashlib.sha256(Path(inspect.getfile(type(visual))).read_bytes()).hexdigest() == VISUAL_SHA
    )
    proj = visual.patch_embed.proj
    assert (
        type(proj).__name__ == "Conv3dLayer"
        and hashlib.sha256(Path(inspect.getfile(type(proj))).read_bytes()).hexdigest() == CONV_SHA
    )
    base = next(c for c in type(proj).__mro__ if c.__name__ == "CustomOp")
    assert hashlib.sha256(Path(inspect.getfile(base)).read_bytes()).hexdigest() == CUSTOM_OP_SHA
    assert tuple(torch.cuda.get_device_capability(proj.weight.device)) == (8, 9)
    assert not hasattr(proj, "_fp32_epilogue_installed")
    original = proj._forward_method
    assert getattr(original, "__func__", None) in (
        type(proj).forward_cuda,
        type(proj).forward_native,
    )
    import projection_reference as reference_module

    assert (
        hashlib.sha256(Path(inspect.getfile(reference_module)).read_bytes()).hexdigest()
        == "0ecbdfe38d3238214092ce86c9b684b5dba94683d8d5506832c73ed87796aae0"
    )
    reference = reference_module.project_isolated_patch
    stats = dict(
        calls=0,
        patch_rows=0,
        NN_calls_added=0,
        weights_or_inputs_replaced=False,
        original_FP32_GEMM_preserved=True,
        full_FP32_temporary_still_present=True,
        first_natural_GPU_reference_equality=None,
    )

    def forward(x):
        before = (
            torch.mm,
            torch.matmul,
            torch.nn.functional.linear,
            str(torch.backends.cuda.preferred_blas_library()),
            str(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction),
        )
        first = stats["first_natural_GPU_reference_equality"] is None
        if first:
            assert not torch.cuda.is_current_stream_capturing()
            torch.cuda.synchronize(x.device)
            start = time.perf_counter()
        out = project(torch, proj, x)
        if first:
            control = reference(torch, proj, x)
            torch.cuda.synchronize(x.device)
            assert out.dtype == control.dtype == torch.bfloat16 and out.shape == control.shape
            assert bool(torch.isfinite(out).all().item()) and bool(
                torch.isfinite(control).all().item()
            )
            assert bool(torch.equal(out, control)), (
                "New epilogue failed exact same-input reference equality"
            )
            stats["first_natural_GPU_reference_equality"] = dict(
                complete=True,
                actual_GPU_executed=True,
                CUDA_capability=list(torch.cuda.get_device_capability(x.device)),
                input_shape=list(x.shape),
                input_SHA256=_tensor_sha(torch, x),
                weight_SHA256=_tensor_sha(torch, proj.weight),
                bias_SHA256=_tensor_sha(torch, proj.bias),
                candidate_output_SHA256=_tensor_sha(torch, out),
                reference_output_SHA256=_tensor_sha(torch, control),
                exact_equal_elements=out.numel(),
                extra_operator_evaluation_first_preflight_only=1,
                logical_NN_calls_added=0,
                cold_compile_and_all_probe_wait_included_seconds=time.perf_counter() - start,
                whole245_and_future_inputs_not_proven_equal=True,
            )
        assert before == (
            torch.mm,
            torch.matmul,
            torch.nn.functional.linear,
            str(torch.backends.cuda.preferred_blas_library()),
            str(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction),
        )
        stats["calls"] += 1
        stats["patch_rows"] += x.shape[0]
        return out

    proj._forward_method = forward
    proj._fp32_epilogue_installed = True
    return dict(
        original_forward_method=original,
        stats=stats,
        scope="only visual.patch_embed.proj",
        candidate_only=True,
        mathematical_change="Keep exact reference FP32 GEMM; combine FP32 bias addition and BF16 store",
        actual_GPU_equivalence_and_quality_and_efficiency_not_established=True,
    )
