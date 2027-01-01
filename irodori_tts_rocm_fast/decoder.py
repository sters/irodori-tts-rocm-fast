"""dena-ai/Semantic-DACVAE-Japanese-32dim-Distilled-Decoder, in place of the codec's own decoder."""

import json
import os

import torch

from . import weights
from .kernels import snake, speed_up

# The distilled decoder, as its model card defines it. Its weights include the projection from
# the latent (the codec's quantizer.out_proj).
STRIDES = {48000: (12, 10, 8, 2), 24000: (12, 10, 4, 2)}


class Snake(torch.nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.alpha = torch.nn.Parameter(torch.ones(1, channels, 1))

    def forward(self, x):
        return snake(x, self.alpha)


class Residual(torch.nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        self.layers = torch.nn.Sequential(
            Snake(channels),
            torch.nn.Conv1d(channels, channels, 7, padding=3 * dilation, dilation=dilation),
            Snake(channels),
            torch.nn.Conv1d(channels, channels, 1),
        )

    def forward(self, x):
        return x + self.layers(x)


class DistilledDecoder(torch.nn.Module):
    def __init__(self, width, sample_rate):
        super().__init__()
        self.projection = torch.nn.Conv1d(32, 1024, 1)
        self.intro = torch.nn.Conv1d(1024, width, 7, padding=3)
        self.blocks = torch.nn.ModuleList()
        for i, stride in enumerate(STRIDES[sample_rate]):
            before, after = width // 2**i, width // 2 ** (i + 1)
            self.blocks.append(
                torch.nn.Sequential(
                    Snake(before),
                    torch.nn.ConvTranspose1d(before, after, 2 * stride, stride=stride, padding=stride // 2),
                    *(Residual(after, d) for d in (1, 3, 9)),
                )
            )
        last = width // 16
        self.post = torch.nn.Sequential(Snake(last), torch.nn.Conv1d(last, 1, 7, padding=3), torch.nn.Tanh())

    def forward(self, latent):
        x = self.intro(self.projection(latent))
        for block in self.blocks:
            x = block(x)
        return self.post(x)


class OnDevice(torch.nn.Module):
    """Runs a module on another device and dtype, and gives its output back where its input was.

    Convolutions that are left to PyTorch use its own kernels rather than MIOpen's: MIOpen searches
    again for every new length, which every request of a TTS has, and its first search in a process
    takes seconds.
    """

    def __init__(self, module, device, dtype):
        super().__init__()
        self.module, self.device, self.dtype = module.to(device, dtype), device, dtype

    def forward(self, x):
        with torch.backends.cudnn.flags(enabled=False):
            # One at a time, as speed_up() needs it.
            out = torch.cat([self.module(one) for one in x.to(self.device, self.dtype).split(1)])
        return out.to(x.device, x.dtype)


def load_decoder(directory, codec, device, on_gpu=True):
    """The decoder in ``directory`` (config.json and model.safetensors), for ``codec``.

    With ``on_gpu`` and a GPU ``device`` it runs there in bf16; otherwise where the codec runs.
    """
    with open(os.path.join(directory, "config.json"), encoding="utf-8") as f:
        config = json.load(f)
    if config.get("sample_rate") != codec.sample_rate:
        raise ValueError(f"{directory} outputs {config.get('sample_rate')} Hz; the runtime needs {codec.sample_rate} Hz")
    with torch.device("meta"):
        decoder = DistilledDecoder(**config)
    fast = on_gpu and device.type == "cuda"
    place = (device, torch.bfloat16) if fast else (codec.device, codec.dtype)
    decoder.load_state_dict(weights.load(os.path.join(directory, "model.safetensors"), *place), assign=True)
    decoder = decoder.eval().requires_grad_(False)
    return OnDevice(speed_up(decoder), *place) if fast else decoder


def use_decoder(runtime, directory, on_gpu=True):
    model = runtime.codec.model
    if not hasattr(runtime, "rocm_fast_decoders"):
        runtime.rocm_fast_decoders = {None: (model.quantizer.out_proj, model.decoder)}
    if directory not in runtime.rocm_fast_decoders:
        decoder = load_decoder(directory, runtime.codec, runtime.model_device, on_gpu)
        runtime.rocm_fast_decoders[directory] = (torch.nn.Identity(), decoder)
    model.quantizer.out_proj, model.decoder = runtime.rocm_fast_decoders[directory]
