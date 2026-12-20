"""Speaks examples/long.txt sentence by sentence with the patches applied, and times it.

    python examples/speak.py --checkpoint models/PDD-2step/model.safetensors \
        --decoder models/decoder/w384-48k [--ref-wav voice.wav] [--out out.wav]

Run it with Irodori-TTS's Python. The first run includes compiling the GPU kernels; the second
shows the speed after that, and how soon the first sentence is ready.
"""

import argparse
import time
from pathlib import Path

import numpy
import soundfile
import torch

import irodori_tts_rocm_fast
from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, SamplingRequest

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", required=True, help="model.safetensors of a PDD-2step checkpoint")
parser.add_argument("--decoder", required=True, help="the w384-48k folder of the distilled decoder")
parser.add_argument("--ref-wav", help="a voice to imitate; without one the voice is random but fixed by the seed")
parser.add_argument("--text", default=str(Path(__file__).with_name("long.txt")))
parser.add_argument("--out", default="out.wav")
args = parser.parse_args()

irodori_tts_rocm_fast.apply(pdd_steps=2)
runtime = InferenceRuntime.from_key(
    RuntimeKey(checkpoint=args.checkpoint, model_device="cuda", codec_device="cpu", model_precision="bf16")
)
irodori_tts_rocm_fast.use_decoder(runtime, args.decoder)
runtime.watermarker.model = None

pieces = irodori_tts_rocm_fast.split_speech(Path(args.text).read_text(encoding="utf-8").strip())
print(f"{len(pieces)} sentences")
for run in ("first run (compiles the GPU kernels)", "second run"):
    started = time.perf_counter()
    audio = []
    for i, piece in enumerate(pieces):
        result = runtime.synthesize(
            SamplingRequest(text=piece, ref_wav=args.ref_wav, seed=7, cfg_guidance_mode="alternating"), log_fn=None
        )
        audio.append(result.audio.float().cpu().reshape(-1).numpy())
        if i == 0:
            torch.cuda.synchronize()
            first = time.perf_counter() - started
    total = time.perf_counter() - started
    seconds = sum(len(a) for a in audio) / result.sample_rate
    print(f"{run}: {seconds:.1f} s of speech, first sentence after {first:.2f} s, all after {total:.2f} s")

soundfile.write(args.out, numpy.concatenate(audio), result.sample_rate, subtype="PCM_16")
print(f"wrote {args.out}")
