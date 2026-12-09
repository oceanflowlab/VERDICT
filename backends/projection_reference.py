"""Independent FP32 projection used for the first 4090 output check."""


def project_isolated_patch(torch, proj, x):
    assert x.ndim == 5 and x.dtype == proj.weight.dtype == torch.bfloat16
    assert proj.enable_linear and tuple(proj.kernel_size) == tuple(proj.stride)
    assert tuple(x.shape[2:]) == tuple(proj.kernel_size)
    assert proj.groups == 1 and not any(proj.padding) and all(v == 1 for v in proj.dilation)
    batch, channels, *spatial = x.shape
    assert channels == proj.in_channels
    assert proj.input_size == channels * spatial[0] * spatial[1] * spatial[2]
    # Every patch row is retained. No per-request loop or split into serial rows.
    operands = x.reshape(batch, proj.input_size)
    weight = proj.weight.view(proj.out_channels, proj.input_size)
    out = torch.ops.aten.mm.dtype(operands, weight.t(), out_dtype=torch.float32)
    assert out.dtype == torch.float32 and tuple(out.shape) == (batch, proj.out_channels)
    if proj.bias is not None:
        out.add_(proj.bias.float())
    out = out.to(dtype=x.dtype)
    return out.view(batch, 1, 1, 1, proj.out_channels).permute(0, 4, 1, 2, 3)
