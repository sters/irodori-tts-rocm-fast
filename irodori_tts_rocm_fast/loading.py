"""Loading a runtime without the work that nothing needs."""

import contextlib

from . import weights


@contextlib.contextmanager
def swapped(owner, name, value):
    usual = vars(owner)[name]
    setattr(owner, name, value)
    try:
        yield
    finally:
        setattr(owner, name, usual)


def offline_first(load):
    """``load()`` without asking the Hugging Face hub whether the files it has are the newest. If one is missing, it asks."""
    from huggingface_hub import constants

    try:
        with swapped(constants, "HF_HUB_OFFLINE", True):
            return load()
    except Exception:  # noqa: BLE001 - whatever a file that was never downloaded leads to
        return load()


def use_fast_loading(watermark=True):
    """Makes ``InferenceRuntime.from_key`` faster.

    The weights are read by several threads, straight to the device and precision they are for, and
    no module gets random weights first. Without ``watermark`` its model is not loaded, and audio is
    not marked.
    """
    import irodori_tts.checkpoint as checkpoint
    from irodori_tts.devices import RUNTIME_DTYPES, resolve_runtime_device
    from irodori_tts.inference_runtime import InferenceRuntime
    from irodori_tts.watermark import SilentCipherWatermarker
    from transformers.initialization import no_init_weights

    from_key = InferenceRuntime.from_key
    usual_state = checkpoint.load_safetensors_state
    load_watermark = SilentCipherWatermarker._load_backend

    def load(key):
        device = resolve_runtime_device(key.model_device)
        dtype = RUNTIME_DTYPES.get(key.model_precision)

        def state(path):
            header, _ = weights.header_of(path)
            quantized = checkpoint.parse_quantization_metadata(header.get("__metadata__", {})) is not None
            known = all(info["dtype"] in weights.DTYPES for name, info in header.items() if name != "__metadata__")
            if quantized or not known or dtype is None or key.low_vram or device.type != "cuda":
                return usual_state(path)
            return weights.load(path, device, dtype)

        # The watermark's loader takes a failure for a missing model, so it must not run offline.
        with (
            swapped(checkpoint, "load_safetensors_state", state),
            swapped(SilentCipherWatermarker, "_load_backend", staticmethod(lambda **_: None)),
            no_init_weights(),
        ):
            runtime = offline_first(lambda: from_key(key))
        runtime.model.rocm_fast_low_vram = key.low_vram
        if watermark:
            runtime.watermarker.model = load_watermark(device=str(runtime.codec_device), model_type="44.1k")
        return runtime

    InferenceRuntime.from_key = staticmethod(load)
