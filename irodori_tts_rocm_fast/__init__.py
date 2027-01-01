"""Speed-ups for Aratako/Irodori-TTS on AMD Radeon GPUs (ROCm), applied as patches at runtime.

Call ``apply()`` before building an ``InferenceRuntime``, then ``use_decoder()`` on the runtime
for a distilled decoder. ``split_speech()`` cuts a long text into sentences to speak one by one.
``stay_awake()`` is for programs that stay loaded between requests.
"""

from .awake import stay_awake
from .split import split_speech

__all__ = ["apply", "split_speech", "stay_awake", "use_decoder"]

_applied = False


def use_decoder(runtime, directory, on_gpu=True):
    """Puts the codec's own decoder (``directory`` None) or a distilled one in place in ``runtime``.

    Each directory is loaded once per runtime.
    """
    # Not at the top: the command line has to set up its imports before torch is one of them.
    from . import decoder

    decoder.use_decoder(runtime, directory, on_gpu)


def apply(*, pdd_steps=None, ck_attention=True, triton=True, watermark=True):
    """Patches Irodori-TTS in this process. Call it once, before building a runtime.

    - Always: a runtime loads faster, from the files that are already downloaded, and the text,
      caption and reference encoders reuse their output for an input they have seen.
    - ``pdd_steps``: load and sample dena-ai/Irodori-TTS-v5-Small-PDD-{2,4}step; the process
      then loads PDD checkpoints of that step count only.
    - ``triton``: sample a PDD checkpoint with fused Triton kernels where they fit (needs triton;
      one candidate, bf16, no LoRA; the distilled decoder uses Triton whenever it is installed).
    - ``ck_attention``: the DiT's attention everywhere else through comfy-kitchen's INT8 kernel
      (needs comfy-kitchen).
    - ``watermark``: False leaves out the SilentCipher watermark and does not load its model.
    """
    global _applied
    if _applied:
        raise RuntimeError("apply() has already patched this process")
    from importlib.util import find_spec

    import irodori_tts.encoders

    from .loading import use_fast_loading
    from .patches import remember, use_ck_attention, use_pdd

    use_fast_loading(watermark)
    remember(irodori_tts.encoders.PretrainedConditionProjector)
    remember(irodori_tts.encoders.LatentEncoder)
    if pdd_steps:
        use_pdd(pdd_steps, fused=triton and find_spec("triton") is not None)
    if ck_attention:
        use_ck_attention()
    _applied = True
