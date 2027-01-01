"""Patches to Irodori-TTS's runtime. Each replaces a module global or a method once."""

import functools
import math

import torch


def use_pdd(steps, fused=False):
    """Lets the runtime load and sample dena-ai/Irodori-TTS-v5-Small-PDD-{steps}step.

    Their output layer has one velocity head per step and they use their own sampler, with the
    guidance distilled into the weights (so --num-steps and --cfg-* do nothing). Once applied the
    process loads PDD checkpoints of that step count only.

    ``fused``: a single candidate in bf16 is sampled with the kernels of sampler.py (needs triton).
    """
    import irodori_tts.checkpoint
    import irodori_tts.generation

    if fused:
        from .sampler import Sampler

    class PDDModel(irodori_tts.checkpoint.TextToLatentRFDiT):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            out = self.out_proj
            self.out_proj = torch.nn.Linear(out.in_features, steps * out.out_features)

    # The cosine time grid used in training, from noise (t=1) to audio (t=0).
    grid = torch.cos(torch.arange(129, dtype=torch.float64) * math.pi / 256)
    grid[0], grid[-1] = 1.0, 0.0
    schedule = grid.float()[:: 128 // steps]

    @torch.inference_mode()
    def sample_pdd(model, conditions, latent_mask, *, initial_noise, use_context_kv_cache=True, **_):
        x = initial_noise.float()
        if fused and Sampler.fits(model, latent_mask):
            sampler = Sampler(model, conditions, latent_mask, schedule)
            for i in range(steps):
                x = x + (schedule[i + 1] - schedule[i]).item() * sampler.velocity(x, i).float()
            return x.to(model.dtype)
        context = model.project_context(conditions) if use_context_kv_cache else None
        times = schedule.to(x.device)
        for i in range(steps):
            t = times[i].expand(x.shape[0]).to(model.dtype)
            out = model.velocity(x.to(model.dtype), t, conditions, latent_mask, context_kv=context)
            velocity = out.reshape(*x.shape[:2], steps, x.shape[2])[:, :, i].float()
            x = x + (times[i + 1] - times[i]) * velocity
        return x.to(model.dtype)

    # The runtime builds and samples the model through these module globals.
    irodori_tts.checkpoint.TextToLatentRFDiT = PDDModel
    irodori_tts.generation.sample_euler_rf_cfg = sample_pdd


def use_ck_attention():
    """The DiT's joint attention through comfy-kitchen's INT8 kernel.

    PyTorch has no fused kernel for a masked attention on Radeon gfx1151, so SDPA falls back to
    its math path, which is most of the sampling time.
    """
    import irodori_tts.model

    functional = torch.nn.functional

    # Importing it takes a while, and what sampler.py samples never needs it.
    @functools.cache
    def int8_attention():
        import comfy_kitchen

        if not comfy_kitchen.int8_attention_is_available():
            raise RuntimeError("comfy-kitchen's INT8 attention is not available on this GPU")
        return comfy_kitchen.int8_attention

    def attention(q, k, v, attn_mask=None, **kwargs):
        if kwargs:
            return functional.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, **kwargs)
        return int8_attention()(q, k, v, attn_mask=attn_mask)

    class Functional:
        scaled_dot_product_attention = staticmethod(attention)

        def __getattr__(self, name):
            return getattr(functional, name)

    # Only the DiT's joint attention calls SDPA through this module.
    irodori_tts.model.F = Functional()


def remember(cls, size=16):
    """Keeps a module's last outputs per input and hands back a copy for the same input.

    A request encodes its transcript, both captions and the reference voice once for the
    duration predictor and again for sampling, and captions rarely change between requests.
    The encoders are deterministic at inference, so a repeated input gives the very same tensor.
    """
    forward = cls.forward

    def key(value):
        if isinstance(value, torch.Tensor):
            data = value.detach().contiguous()
            return tuple(data.shape), str(data.dtype), data.view(torch.uint8).cpu().numpy().tobytes()
        return id(value)

    def cached(self, *args):
        if torch.is_grad_enabled():
            return forward(self, *args)
        memo = self.__dict__.setdefault("_rocm_fast_memo", {})
        k = tuple(key(a) for a in args)
        if k not in memo:
            if len(memo) >= size:
                memo.pop(next(iter(memo)))
            memo[k] = forward(self, *args)
        return memo[k].clone()

    cls.forward = cached
