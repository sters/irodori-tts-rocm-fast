"""Triton kernels for the pieces PyTorch runs as chains of small launches."""

import torch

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
    def _norm_kernel(x_ptr, w_ptr, shift_ptr, out_ptr, N, weight_rows, per, eps,
                     BLOCK: tl.constexpr, MODULATED: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        live = cols < N
        x = tl.load(x_ptr + row * N + cols, mask=live, other=0.0).to(tl.float32)
        y = x * tl.rsqrt(tl.sum(x * x, axis=0) / N + eps)
        if MODULATED:
            at = (row // per) * N + cols
            y = y * tl.load(w_ptr + at, mask=live).to(tl.float32) + tl.load(shift_ptr + at, mask=live).to(tl.float32)
        else:
            y = y * tl.load(w_ptr + (row % weight_rows) * N + cols, mask=live).to(tl.float32)
        tl.store(out_ptr + row * N + cols, y.to(out_ptr.dtype.element_ty), mask=live)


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


def use_triton_norms():
    """Irodori-TTS's RMSNorm and the normalization inside LowRankAdaLN as one Triton pass each.

    The arithmetic stays upstream's float32; AdaLN's ``1 + scale`` is still formed in the
    condition's own dtype before the kernel reads it. Inputs the kernel does not take (not
    contiguous, not on the GPU, another shape) go to the original code.
    """
    if triton is None:
        return
    import irodori_tts.layers as layers

    silu = torch.nn.functional.silu

    def launch(x, weight, shift, weight_rows, per, eps):
        n = x.shape[-1]
        out = torch.empty_like(x)
        block = triton.next_power_of_2(n)
        _norm_kernel[(x.numel() // n,)](
            x, weight, weight if shift is None else shift, out, n, weight_rows, per, eps,
            BLOCK=block, MODULATED=shift is not None, num_warps=4 if block <= 1024 else 8,
        )
        return out

    plain = layers.RMSNorm.forward

    def rms_norm(self, x):
        weight = self.weight
        if not (x.is_cuda and x.is_contiguous() and x.shape[-weight.dim():] == weight.shape):
            return plain(self, x)
        return launch(x, weight.contiguous(), None, weight.numel() // x.shape[-1], 1, self.eps)

    modulated = layers.LowRankAdaLN.forward

    def ada_norm(self, x, cond_embed):
        # One condition row per batch item ((B, 1, 3D)) or per position ((B, S, 3D)).
        if not (x.is_cuda and x.is_contiguous() and x.dim() == 3 and cond_embed.dim() == 3
                and cond_embed.shape[0] == x.shape[0] and cond_embed.shape[1] in (1, x.shape[1])
                and cond_embed.shape[2] == 3 * x.shape[2]):
            return modulated(self, x, cond_embed)
        shift, scale, gate = cond_embed.chunk(3, dim=-1)
        shift = self.shift_up(self.shift_down(silu(shift))) + shift
        scale = self.scale_up(self.scale_down(silu(scale))) + scale
        gate = self.gate_up(self.gate_down(silu(gate))) + gate
        per = x.shape[1] if cond_embed.shape[1] == 1 else 1
        return launch(x, (1.0 + scale).contiguous(), shift.contiguous(), 1, per, self.eps), torch.tanh(gate)

    layers.RMSNorm.forward = rms_norm
    layers.LowRankAdaLN.forward = ada_norm
