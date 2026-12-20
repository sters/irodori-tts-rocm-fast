# 動作確認

[README](../README.md) の「入れ方」を済ませてから、Irodori-TTS の venv の Python で動かします。モデルは `models\` に取得してある前提です。

出力の例は、Radeon 8060S で参照音声なし（声はシードで決まる）で動かしたものです。`--ref-wav voice.wav` を足すと、その声をまねます。

## パッチの有り無しを比べる

同じ文章を、Irodori-TTS のまま（PDD モデルを読む差し替えだけ）と、このパッケージを当てた状態で、別々のプロセスで3回ずつ生成します。時間を表にして、聴き比べ用の音声を `upstream.ogg` と `patched.ogg` に書き出します。

```powershell
<Irodori-TTS>\.venv\Scripts\python.exe examples\compare.py --checkpoint models\PDD-2step\model.safetensors --decoder models\decoder\w384-48k --out-dir .
```

```
| | upstream | patched |
| --- | --- | --- |
| model load | 15.0 s | 13.5 s |
| first run (compiles kernels) | 14.86 s | 2.87 s |
| first sentence ready | 11.98 s | 0.14 s |
| whole text ready | 11.98 s | 1.27 s |
| generations | 1 | 10 |
| length of the audio | 60.0 s | 61.1 s |
```

このときの音声が [samples](samples/) にあります。

## スクリプトで確かめる

`long.txt`（約350文字）を文ごとに分けて2回読み上げ、時間を表示します。1回目は GPU カーネルのコンパイルを含みます。

```powershell
<Irodori-TTS>\.venv\Scripts\python.exe examples\speak.py --checkpoint models\PDD-2step\model.safetensors --decoder models\decoder\w384-48k --out out.wav
```

```
10 sentences
first run (compiles the GPU kernels): 61.1 s of speech, first sentence after 1.70 s, all after 2.89 s
second run: 61.1 s of speech, first sentence after 0.13 s, all after 1.29 s
wrote out.wav
```

## コマンドで確かめる

`--repeat` を付けると、同じ文章を続けて生成して時間を表示します。

```powershell
<Irodori-TTS>\.venv\Scripts\python.exe -m irodori_tts_rocm_fast --pdd-steps 2 --codec-decoder models\decoder\w384-48k --no-watermark --repeat 3 `
  --checkpoint models\PDD-2step\model.safetensors --model-precision bf16 --cfg-guidance-mode alternating `
  --text (Get-Content examples\long.txt -Raw -Encoding utf8) --seed 7 --output-wav out.ogg
```

```
run 1: 10 piece(s), 61.1 s of audio, first piece in 1.50 s, all in 2.65 s -> out.ogg
run 2: 10 piece(s), 61.1 s of audio, first piece in 0.12 s, all in 1.28 s -> out.ogg
run 3: 10 piece(s), 61.1 s of audio, first piece in 0.12 s, all in 1.22 s -> out.ogg
```

`--no-split` を付けると、文章を1回で生成します。この文章は60秒を超えるので、60秒に詰め込まれます。
