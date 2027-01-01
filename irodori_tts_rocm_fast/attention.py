"""Attention and the gated MLP of the DiT, as Triton kernels.

The products are of the tensors' own half precision, the sums are in float32, which makes the
attention as exact as PyTorch's.
"""

import math

import torch
import triton
import triton.language as tl
from torch.nn import functional

# Rows a power of two apart compete for the same cache lines; so many unused elements after each avoid that.
GAP = 64


def gapped(rows, width, like):
    """An uninitialized matrix with a gap after each row."""
    return like.new_empty(rows, width + GAP)[:, :width]


@triton.jit
def attention_kernel(q, k, v, out, scale, ROWS, KEYS, DIM: tl.constexpr, BLOCK: tl.constexpr, STEP: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    head = tl.program_id(1)
    i = tl.arange(0, DIM)
    live = (row < ROWS)[:, None]
    queries = tl.load(q + (head * ROWS + row[:, None]) * DIM + i[None, :], mask=live, other=0.0)
    k += head * KEYS * DIM
    v += head * KEYS * DIM
    # The softmax over the keys so far: its largest score, by which all is scaled, its sum, and the values under it.
    top = tl.zeros([BLOCK], tl.float32) - 1e30
    total = tl.zeros([BLOCK], tl.float32)
    result = tl.zeros([BLOCK, DIM], tl.float32)
    for first in range(0, KEYS, STEP):
        key = first + tl.arange(0, STEP)
        there = key < KEYS
        keys = tl.load(k + key[None, :] * DIM + i[:, None], mask=there[None, :], other=0.0)
        scores = tl.dot(queries, keys, out_dtype=tl.float32) * scale
        scores = tl.where(there[None, :], scores, -1e30)
        best = tl.maximum(top, tl.max(scores, 1))
        share = tl.math.exp2(scores - best[:, None])
        keep = tl.math.exp2(top - best)
        total = total * keep + tl.sum(share, 1)
        values = tl.load(v + key[:, None] * DIM + i[None, :], mask=there[:, None], other=0.0)
        result = result * keep[:, None] + tl.dot(share.to(values.dtype), values, out_dtype=tl.float32)
        top = best
    tl.store(out + (head * ROWS + row[:, None]) * DIM + i[None, :], (result / total[:, None]).to(out.dtype.element_ty), mask=live)


def attend(q, k, v):
    """Every query over all keys, without a mask: half-precision tensors on the GPU, [batch, heads, rows, dim], dim a power of two."""
    q, k, v = (t.contiguous() for t in (q, k, v))
    batch, heads, rows, dim = q.shape
    keys = k.shape[2]
    if k.shape != v.shape or k.shape != (batch, heads, keys, dim):
        raise ValueError(f"cannot attend from {tuple(q.shape)} to {tuple(k.shape)} and {tuple(v.shape)}")
    out = torch.empty_like(q)
    # The kernel counts in powers of two, not of e.
    scale = dim**-0.5 / math.log(2)
    grid = (triton.cdiv(rows, 64), batch * heads)
    size = {"DIM": dim, "BLOCK": 64, "STEP": 32}
    attention_kernel[grid](q, k, v, out, scale, rows, keys, **size, num_warps=4, num_stages=1)
    return out


@triton.jit
def glu_kernel(x, y, WIDTH, STRIDE, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    i = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(x + row * WIDTH * 2 + i, mask=i < WIDTH, other=0.0).to(tl.float32)
    b = tl.load(x + (row * 2 + 1) * WIDTH + i, mask=i < WIDTH, other=0.0).to(tl.float32)
    tl.store(y + row * STRIDE + i, (a * tl.sigmoid(a) * b).to(y.dtype.element_ty), mask=i < WIDTH)


def swiglu(x, up, down):
    """down(silu(a(x)) * b(x)) without biases, for the rows of x; up is the weight of a, then that of b."""
    both = functional.linear(x, up)
    rows, width = len(x), len(up) // 2
    y = gapped(rows, width, x)
    glu_kernel[(rows, triton.cdiv(width, 1024))](both, y, width, y.stride(0), BLOCK=1024, num_warps=4)
    return functional.linear(y, down)
