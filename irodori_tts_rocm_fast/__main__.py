"""infer.py with the patches of this package.

    python -m irodori_tts_rocm_fast [options below] [infer.py's arguments]

The output file's extension picks the format: .wav (16-bit PCM), .ogg (Opus) or .mp3.
"""

import argparse
import random
import sys
import time
from pathlib import Path


def write_audio(path, audio, sample_rate):
    import soundfile

    if path.endswith(".ogg"):
        soundfile.write(path, audio, sample_rate, format="OGG", subtype="OPUS", compression_level=0.9)
    elif path.endswith(".mp3"):
        soundfile.write(path, audio, sample_rate, format="MP3", compression_level=0.9)
    else:
        soundfile.write(path, audio, sample_rate, subtype="PCM_16")


def main(argv=None):
    ours = argparse.ArgumentParser(prog="python -m irodori_tts_rocm_fast", add_help=False)
    ours.add_argument("--pdd-steps", type=int, choices=(2, 4), help="the checkpoint is a PDD-{2,4}step one")
    ours.add_argument("--codec-decoder", metavar="DIR", help="a w384-48k / w768-48k folder of the distilled decoder")
    ours.add_argument("--cpu-decoder", action="store_true", help="run the distilled decoder where the codec runs")
    ours.add_argument("--no-ck-attention", action="store_true", help="keep PyTorch's attention")
    ours.add_argument("--no-triton", action="store_true", help="sample without the fused Triton kernels")
    ours.add_argument("--no-import-cache", action="store_true", help="import the usual way, and write nothing to the venv")
    ours.add_argument("--no-watermark", action="store_true", help="skip the SilentCipher watermark")
    ours.add_argument("--no-split", action="store_true", help="speak the whole text in one generation")
    ours.add_argument("--repeat", type=int, default=1, help="generate N times, to see the speed with the model loaded")
    opts, rest = ours.parse_known_args(argv)

    from . import apply, fast_imports, split_speech, use_decoder

    if not opts.no_import_cache:
        fast_imports.install()
    with fast_imports.without_gc():
        import irodori_tts

        # infer.py is at the top of the Irodori-TTS checkout, next to the package.
        sys.path.insert(0, str(Path(irodori_tts.__file__).resolve().parents[1]))
        import infer
        import numpy
        from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, SamplingRequest

    if "-h" in rest or "--help" in rest:
        ours.print_help()
        print()
        infer.build_parser().print_help()
        return
    apply(pdd_steps=opts.pdd_steps, ck_attention=not opts.no_ck_attention, triton=not opts.no_triton, watermark=not opts.no_watermark)
    args = infer.build_parser().parse_args(rest)
    if args.speaker_kv_scale is None:
        args.speaker_kv_min_t = None
    key = RuntimeKey(**{**infer._fields_from_args(RuntimeKey, args), "checkpoint": infer._resolve_checkpoint_path(args)})
    runtime = InferenceRuntime.from_key(key)
    if opts.codec_decoder:
        use_decoder(runtime, opts.codec_decoder, on_gpu=not opts.cpu_decoder)

    # A fixed length is for the whole text, so it is not split.
    whole = opts.no_split or args.seconds is not None
    pieces = [args.text] if whole else (split_speech(args.text) or [args.text])
    if len(pieces) > 1 and args.seed is None:
        # Every piece needs the same seed, or a voice from captions alone changes between them.
        args.seed = random.randrange(2**31)
    for run in range(opts.repeat):
        started = time.perf_counter()
        first = None
        audio = []
        for piece in pieces:
            args.text = piece
            result = runtime.synthesize(SamplingRequest(**infer._fields_from_args(SamplingRequest, args)), log_fn=None)
            audio.append(result.audio.detach().float().cpu().reshape(-1).numpy())
            first = first if first is not None else time.perf_counter() - started
        total = time.perf_counter() - started
        joined = numpy.concatenate(audio)
        write_audio(str(args.output_wav), joined, result.sample_rate)
        print(
            f"run {run + 1}: {len(pieces)} piece(s), {len(joined) / result.sample_rate:.1f} s of audio, "
            f"first piece in {first:.2f} s, all in {total:.2f} s -> {args.output_wav}"
        )
    if not opts.no_import_cache:
        fast_imports.save()


if __name__ == "__main__":
    main()
