"""Triton kernels for the distilled decoder. Without Triton it runs on PyTorch's own layers."""

import functools

import torch
from torch import nn

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

if triton is not None:

    @triton.jit
    def _snake_kernel(x_ptr, alpha_ptr, out_ptr, length, channels, BLOCK: tl.constexpr):
        row = tl.program_id(1)
        t = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        live = t < length
        x = tl.load(x_ptr + row * length + t, mask=live, other=0.0).to(tl.float32)
        alpha = tl.load(alpha_ptr + row % channels).to(tl.float32)
        s = tl.sin(alpha * x)
        tl.store(out_ptr + row * length + t, (x + s * s / (alpha + 1e-9)).to(out_ptr.dtype.element_ty), mask=live)

    @triton.jit
    def _conv1d_kernel(
        x, weight, bias, y, IN, OUT, C, O, padding, dilation,
        K: tl.constexpr, T: tl.constexpr, CHANNELS: tl.constexpr, FILTERS: tl.constexpr,
    ):
        t = tl.program_id(0) * T + tl.arange(0, T)
        o = (tl.program_id(1) * FILTERS + tl.arange(0, FILTERS))[:, None]
        total = tl.load(bias + o, mask=o < O, other=0.0).to(tl.float32) + tl.zeros([FILTERS, T], tl.float32)
        for first in range(0, C, CHANNELS):
            c = first + tl.arange(0, CHANNELS)
            for k in tl.static_range(K):
                at = (t + k * dilation - padding)[None, :]
                samples = tl.load(x + c[:, None] * IN + at, mask=(at >= 0) & (at < IN) & (c[:, None] < C), other=0.0)
                weights = tl.load(weight + (o * C + c[None, :]) * K + k, mask=(o < O) & (c[None, :] < C), other=0.0)
                total += tl.dot(weights, samples, out_dtype=tl.float32)
        tl.store(y + o * OUT + t[None, :], total.to(y.dtype.element_ty), mask=(o < O) & (t[None, :] < OUT))


def snake(x, alpha):
    """``x + sin(alpha x)^2 / alpha`` for ``x`` (B, C, T): one float32 pass on the GPU."""
    if triton is None or not x.is_cuda or not x.is_contiguous():
        return x + (alpha + 1e-9).reciprocal() * torch.sin(alpha * x).square()
    batch, channels, length = x.shape
    out = torch.empty_like(x)
    block = 4096
    _snake_kernel[(triton.cdiv(length, block), batch * channels)](
        x, alpha, out, length, channels, BLOCK=block, num_warps=8
    )
    return out


def convolve(x, weight, bias, padding, dilation):
    filters, channels, k = weight.shape
    length = x.shape[-1]
    out = length + 2 * padding - dilation * (k - 1)
    y = x.new_empty(1, filters, out)
    bias = x.new_zeros(filters) if bias is None else bias
    size = {"K": k, "T": 64, "CHANNELS": 16, "FILTERS": 64}
    grid = (triton.cdiv(out, size["T"]), triton.cdiv(filters, size["FILTERS"]))
    _conv1d_kernel[grid](
        x.contiguous(), weight.contiguous(), bias, y, length, out, channels, filters, padding, dilation, **size, num_stages=1
    )
    return y


def conv1d(conv, x):
    return convolve(x, conv.weight, conv.bias, conv.padding[0], conv.dilation[0])


def conv_transpose1d(conv, x):
    """With a kernel of two strides, each stride of the output comes from two samples of the input: a
    filter for each of its places."""
    stride, padding = conv.stride[0], conv.padding[0]
    channels, filters, _ = conv.weight.shape
    weight = conv.weight.view(channels, filters, 2, stride).flip(2).permute(1, 3, 0, 2).flatten(0, 1)
    y = convolve(x, weight, conv.bias.repeat_interleave(stride), 1, 1)
    return y.view(filters, stride, -1).transpose(1, 2).reshape(1, filters, -1)[..., padding : -padding or None]


def speed_up(decoder):
    """Runs the convolutions of ``decoder`` through Triton. It must be on the GPU in bf16 and gets one signal at a time."""
    if triton is None:
        return decoder
    for conv in decoder.modules():
        if isinstance(conv, nn.Conv1d | nn.ConvTranspose1d):
            transposed = isinstance(conv, nn.ConvTranspose1d)
            if (conv.groups, conv.padding_mode) != (1, "zeros") or (
                (conv.kernel_size[0], conv.output_padding[0], conv.dilation[0]) != (2 * conv.stride[0], 0, 1)
                if transposed
                else conv.stride[0] != 1
            ):
                raise ValueError(f"no fast layer for {conv}")
            conv.forward = functools.partial(conv_transpose1d if transposed else conv1d, conv)
    return decoder
