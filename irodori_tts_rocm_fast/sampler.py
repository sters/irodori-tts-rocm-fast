"""The DiT's velocity for one request of a PDD checkpoint, with its small operations fused."""

import irodori_tts.conditions
import torch
import triton
import triton.language as tl
from irodori_tts.model import TextToLatentRFDiT
from irodori_tts.packed_weights import join_projections

from .attention import attend, swiglu


@triton.jit
def norm_kernel(x, update, gate, scale, shift, y, eps, D, BLOCK: tl.constexpr, UPDATE: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    v = tl.load(x + row * D + i, mask=i < D, other=0.0).to(tl.float32)
    if UPDATE:
        v += tl.load(gate + i, mask=i < D, other=0.0).to(tl.float32) * tl.load(update + row * D + i, mask=i < D, other=0.0).to(tl.float32)
        v = v.to(x.dtype.element_ty)
        tl.store(x + row * D + i, v, mask=i < D)
        v = v.to(tl.float32)
    v *= 1 / tl.sqrt(tl.sum(v * v) / D + eps)
    v = v * tl.load(scale + i, mask=i < D, other=0.0) + tl.load(shift + i, mask=i < D, other=0.0)
    tl.store(y + row * D + i, v.to(y.dtype.element_ty), mask=i < D)


def modulated(x, scale, shift, eps, update=None, gate=None):
    """x, [1, rows, width], with every row normalized, scaled and shifted. An update is first added to x itself, times gate."""
    y = torch.empty_like(x)
    size = {"BLOCK": triton.next_power_of_2(x.shape[2]), "UPDATE": update is not None}
    norm_kernel[(x.shape[1],)](x, update, gate, scale, shift, y, eps, x.shape[2], **size, num_warps=8)
    return y


@triton.jit
def turn_head(source, weight, cos, sin, out, eps, turns, HALF: tl.constexpr):
    """One head of one row, normalized and rotated; the heads that carry no position only normalized."""
    i = tl.arange(0, HALF)
    a = tl.load(source + 2 * i).to(tl.float32)
    b = tl.load(source + 2 * i + 1).to(tl.float32)
    scale = 1 / tl.sqrt((tl.sum(a * a) + tl.sum(b * b)) / (HALF * 2) + eps)
    a *= scale * tl.load(weight + 2 * i).to(tl.float32)
    b *= scale * tl.load(weight + 2 * i + 1).to(tl.float32)
    c = tl.where(turns, tl.load(cos + i), 1.0)
    s = tl.where(turns, tl.load(sin + i), 0.0)
    tl.store(out + 2 * i, (a * c - b * s).to(out.dtype.element_ty))
    tl.store(out + 2 * i + 1, (a * s + b * c).to(out.dtype.element_ty))


@triton.jit
def rotary_kernel(x, weight, cos, sin, y, eps, HEADS, ROWS, HALF: tl.constexpr):
    row = tl.program_id(0)
    head = tl.program_id(1)
    at = head * HALF * 2
    out = y + (head * ROWS + row) * HALF * 2
    turn_head(x + row * HEADS * HALF * 2 + at, weight + at, cos + row * HALF, sin + row * HALF, out, eps, head < HEADS // 2, HALF)


def rotated(norm, x, turn, out, first=0):
    """x, [1, rows, heads * dim], normalized per head and rotated, into out, [1, heads, all rows, dim], from row first on."""
    _, heads, rows, dim = out.shape
    rotary_kernel[(x.shape[1], heads)](x, norm.weight, *turn, out[:, :, first:], norm.eps, heads, rows, HALF=dim // 2, num_warps=1)


@triton.jit
def split_kernel(x, q_weight, k_weight, cos, sin, q, k, v, eps, HEADS, ROWS, HALF: tl.constexpr):
    row = tl.program_id(0)
    head = tl.program_id(1)
    dim = HALF * 2
    width = HEADS * dim
    source = x + row * width * 4 + head * dim
    turns = head < HEADS // 2
    cos += row * HALF
    sin += row * HALF
    turn_head(source, q_weight + head * dim, cos, sin, q + (head * tl.num_programs(0) + row) * dim, eps, turns, HALF)
    at = (head * ROWS + row) * dim
    turn_head(source + width, k_weight + head * dim, cos, sin, k + at, eps, turns, HALF)
    i = tl.arange(0, HALF * 2)
    tl.store(v + at + i, tl.load(source + width * 2 + i))


@triton.jit
def gate_kernel(x, y, out, HEADS, ROWS, DIM: tl.constexpr):
    row = tl.program_id(0)
    head = tl.program_id(1)
    i = tl.arange(0, DIM)
    gate = tl.load(x + (row * 4 + 3) * HEADS * DIM + head * DIM + i).to(tl.float32)
    value = tl.load(y + (head * ROWS + row) * DIM + i).to(tl.float32)
    tl.store(out + (row * HEADS + head) * DIM + i, (value * tl.sigmoid(gate)).to(out.dtype.element_ty))


class Sampler:
    """The model's velocity for one request at the fixed times of a PDD schedule, as TextToLatentRFDiT.velocity has it.

    Upstream sends the GPU about a hundred small operations per block. For a sentence their launches take
    longer than the work, so they are fused here into ten, or done once for all steps.
    """

    @staticmethod
    def fits(model, latent_mask):
        """Whether it can stand in for the model's own velocity: one candidate, in bf16 on the GPU. Not with a
        LoRA, which wraps the model, nor in low-VRAM mode, where the weights move between requests."""
        return (
            latent_mask.shape[0] == 1
            and model.device.type == "cuda"
            and model.dtype == torch.bfloat16
            and isinstance(model, TextToLatentRFDiT)
            and not getattr(model, "rocm_fast_low_vram", False)
        )

    def __init__(self, model, conditions, latent_mask, schedule):
        self.model = model
        self.frames = latent_mask.shape[1]
        self.heads, self.dim = model.blocks[0].attention.heads, model.blocks[0].attention.head_dim
        # They depend on the schedule alone, which is the process's.
        if not hasattr(model, "_rocm_fast_modulations"):
            model._rocm_fast_modulations = [self.modulations(t) for t in schedule[:-1].tolist()]
            # The weights stay ordinary tensors, for a LoRA that is loaded later.
            with torch.inference_mode(False):
                model._rocm_fast_joined = join_projections(model.blocks)
        self.turn = self.angles(conditions.target_start[0] + torch.arange(self.frames, device=model.device))
        self.project(conditions)

    def modulations(self, t):
        model = self.model
        embedded = model._timestep_condition(torch.tensor([t], device=model.device, dtype=model.dtype), None, model.dtype)
        both = lambda block: (block.attention_adaln, block.mlp_adaln)
        made = [[adaln.modulation(embedded) for adaln in both(block)] for block in model.blocks]
        return [[(1 + scale.float(), shift.float(), gate.contiguous()) for shift, scale, gate in pair] for pair in made]

    def angles(self, positions):
        inverse = 10000.0 ** (-torch.arange(0, self.dim, 2, device=positions.device).float() / self.dim)
        angle = positions.float()[:, None] * inverse
        return angle.cos(), angle.sin()

    def project(self, conditions):
        """Room for each block's keys and values: the frames', then those of what the request is conditioned on."""
        names = [*irodori_tts.conditions.CONDITION_NAMES, "prefix"]
        masks = [getattr(conditions, f"{name}_mask")[0] for name in names]
        # One transfer for all of them.
        present = torch.cat(masks).cpu().split([len(mask) for mask in masks])
        states = []
        for name, mask in zip(names, present):
            if mask.any():
                positions = conditions.prefix_positions[0] if name == "prefix" else torch.zeros(len(mask), device=self.model.device)
                states.append((name if name != "prefix" else "latent", *(t[mask] for t in (getattr(conditions, name)[0], positions))))
        states = [(name, state[None], self.angles(positions)) for name, state, positions in states]
        rows = self.frames + sum(state.shape[1] for _, state, _ in states)
        self.cache = []
        for block in self.model.blocks:
            attention = block.attention
            keys = states[0][1].new_empty(1, self.heads, rows, self.dim)
            values = torch.empty_like(keys)
            at = self.frames
            for name, state, turn in states:
                rotated(attention.k_norm, getattr(attention, f"wk_{name}")(state), turn, keys, at)
                self.put(values, getattr(attention, f"wv_{name}")(state), at)
                at += state.shape[1]
            self.cache.append((keys, values))

    def put(self, values, x, first):
        values[0, :, first : first + x.shape[1]] = x[0].unflatten(-1, (self.heads, self.dim)).transpose(0, 1)

    def velocity(self, x, step):
        model, linear = self.model, torch.nn.functional.linear
        x = model.in_proj(x.to(model.dtype))
        update = gate = None
        for block, joined, (keys, values), (first, second) in zip(
            model.blocks, model._rocm_fast_joined, self.cache, model._rocm_fast_modulations[step]
        ):
            attention = block.attention
            scale, shift, next_gate = first
            h = linear(modulated(x, scale, shift, block.attention_adaln.eps, update, gate), joined[0])
            q = keys.new_empty(1, self.heads, self.frames, self.dim)
            norms = attention.q_norm.weight, attention.k_norm.weight
            size = self.heads, keys.shape[2]
            grid = (self.frames, self.heads)
            split_kernel[grid](h, *norms, *self.turn, q, keys, values, attention.q_norm.eps, *size, HALF=self.dim // 2, num_warps=1)
            y = attend(q, keys, values)
            update = torch.empty_like(x)
            gate_kernel[grid](h, y, update, self.heads, self.frames, DIM=self.dim, num_warps=1)
            update, gate = attention.wo(update), next_gate
            scale, shift, next_gate = second
            h = modulated(x, scale, shift, block.mlp_adaln.eps, update, gate)
            update, gate = swiglu(h[0], joined[1], block.mlp.w2.weight)[None], next_gate
        x = torch.addcmul(x, gate, update)
        # The output layer has a head for each step.
        out, width = model.out_proj, model.cfg.latent_dim
        head = slice(step * width, (step + 1) * width)
        return torch.nn.functional.linear(model.out_norm(x), out.weight[head], out.bias if out.bias is None else out.bias[head])
