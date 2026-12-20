"""Speed-ups for Aratako/Irodori-TTS on AMD Radeon GPUs (ROCm), applied as patches at runtime.

Call ``apply()`` before building an ``InferenceRuntime``, then ``use_decoder()`` on the runtime
for a distilled decoder. ``split_speech()`` cuts a long text into sentences to speak one by one.
"""

from .decoder import use_decoder
from .split import split_speech

__all__ = ["apply", "split_speech", "use_decoder"]

_applied = False


def apply(*, pdd_steps=None, ck_attention=True, triton=True):
    """Patches Irodori-TTS in this process. Call it once, before building a runtime.

    - Always: the tail-silence search scores every window at once instead of syncing the GPU
      per frame, and the text, caption and reference encoders reuse their output for an input
      they have seen (both give the same result as upstream).
    - ``pdd_steps``: load and sample dena-ai/Irodori-TTS-v5-Small-PDD-{2,4}step; the process
      then loads PDD checkpoints of that step count only.
    - ``ck_attention``: the DiT's attention through comfy-kitchen's INT8 kernel (needs
      comfy-kitchen).
    - ``triton``: RMSNorm and AdaLN's normalization as one Triton pass each (needs triton; the
      distilled decoder uses Triton whenever it is installed).
    """
    global _applied
    if _applied:
        raise RuntimeError("apply() has already patched this process")
    import irodori_tts.encoders
    import irodori_tts.inference_runtime

    from .kernels import use_triton_norms
    from .patches import find_flattening_point, remember, use_ck_attention, use_pdd

    irodori_tts.inference_runtime.find_flattening_point = find_flattening_point
    remember(irodori_tts.encoders.PretrainedConditionProjector)
    remember(irodori_tts.encoders.LatentEncoder)
    if pdd_steps:
        use_pdd(pdd_steps)
    if ck_attention:
        use_ck_attention()
    if triton:
        use_triton_norms()
    _applied = True
