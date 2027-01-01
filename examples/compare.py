"""Times the same text with and without this package's patches, and writes both (Ogg Opus) for listening.

    python examples/compare.py --checkpoint models/PDD-2step/model.safetensors \
        --decoder models/decoder/w384-48k [--ref-wav voice.wav] [--text examples/long.txt]

Each side runs in its own process, since the patches change the process for good:

- upstream: Irodori-TTS as it is, except for loading the PDD checkpoint (upstream cannot): the
  codec's own decoder, PyTorch's attention, the whole text in one generation.
- patched: apply(), the distilled decoder on the GPU, the text spoken sentence by sentence.

Both use bf16, alternating guidance, the same seed and no watermark. Each side generates three
times; the first includes compiling GPU kernels, the table shows the faster of the other two.
Run it with Irodori-TTS's Python.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", required=True, help="model.safetensors of a PDD checkpoint")
parser.add_argument("--pdd-steps", type=int, default=2, choices=(2, 4))
parser.add_argument("--decoder", required=True, help="the w384-48k folder of the distilled decoder")
parser.add_argument("--ref-wav", help="a voice to imitate; without one the voice is random but fixed by the seed")
parser.add_argument("--text", default=str(Path(__file__).with_name("long.txt")))
parser.add_argument("--out-dir", default=".")
parser.add_argument("--side", choices=("upstream", "patched"), help=argparse.SUPPRESS)
args = parser.parse_args()


def run_side():
    import numpy
    import soundfile
    import torch
    from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, SamplingRequest

    import irodori_tts_rocm_fast
    from irodori_tts_rocm_fast.patches import use_pdd

    patched = args.side == "patched"
    if patched:
        irodori_tts_rocm_fast.apply(pdd_steps=args.pdd_steps, watermark=False)
    else:
        use_pdd(args.pdd_steps)
    started = time.perf_counter()
    runtime = InferenceRuntime.from_key(
        RuntimeKey(checkpoint=args.checkpoint, model_device="cuda", codec_device="cpu", model_precision="bf16")
    )
    if patched:
        irodori_tts_rocm_fast.use_decoder(runtime, args.decoder)
    runtime.watermarker.model = None
    load = time.perf_counter() - started

    text = Path(args.text).read_text(encoding="utf-8").strip()
    pieces = irodori_tts_rocm_fast.split_speech(text) if patched else [text]
    runs = []
    for _ in range(3):
        started = time.perf_counter()
        first = None
        audio = []
        for piece in pieces:
            result = runtime.synthesize(
                SamplingRequest(text=piece, ref_wav=args.ref_wav, seed=7, cfg_guidance_mode="alternating"), log_fn=None
            )
            audio.append(result.audio.float().cpu().reshape(-1).numpy())
            if first is None:
                torch.cuda.synchronize()
                first = time.perf_counter() - started
        runs.append({"first": first, "total": time.perf_counter() - started})
    joined = numpy.concatenate(audio)
    out = Path(args.out_dir) / f"{args.side}.ogg"
    soundfile.write(out, joined, result.sample_rate, format="OGG", subtype="OPUS", compression_level=0.9)
    print(json.dumps({
        "load": load, "runs": runs, "pieces": len(pieces), "seconds": len(joined) / result.sample_rate, "out": str(out),
    }))


if args.side:
    run_side()
    sys.exit()

results = {}
for side in ("upstream", "patched"):
    print(f"running {side} ...", flush=True)
    child = subprocess.run(
        [sys.executable, __file__, *sys.argv[1:], "--side", side],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    lines = [line for line in child.stdout.splitlines() if line.startswith("{")]
    if child.returncode != 0 or not lines:
        sys.exit(f"{side} failed:\n{child.stderr[-3000:]}")
    results[side] = json.loads(lines[-1])

print()
print("| | upstream | patched |")
print("| --- | --- | --- |")
rows = [
    ("model load", lambda r: f"{r['load']:.1f} s"),
    ("first run (compiles kernels)", lambda r: f"{r['runs'][0]['total']:.2f} s"),
    ("first sentence ready", lambda r: f"{min(x['first'] for x in r['runs'][1:]):.2f} s"),
    ("whole text ready", lambda r: f"{min(x['total'] for x in r['runs'][1:]):.2f} s"),
    ("generations", lambda r: str(r["pieces"])),
    ("length of the audio", lambda r: f"{r['seconds']:.1f} s"),
]
for name, cell in rows:
    print(f"| {name} | {cell(results['upstream'])} | {cell(results['patched'])} |")
print()
for side, r in results.items():
    print(f"{side}: {r['out']}")
