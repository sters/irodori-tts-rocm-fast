# irodori-tts-rocm-fast

[Aratako/Irodori-TTS](https://github.com/Aratako/Irodori-TTS) を AMD Radeon（ROCm）で速く動かすためのパッチ集です。Irodori-TTS 本体には手を入れず、実行時にモジュールの関数やクラスを差し替えます。

非公式のパッケージです。このパッケージを当てた状態での不具合や質問は、本家ではなくこのリポジトリへお願いします。

## 速さ

約350文字の文章（[examples/long.txt](examples/long.txt)）を、PDD 2step のモデルで読み上げた時間です（参照音声なし、[examples/compare.py](examples/compare.py) で計測）。モデルの読み込みと最初の1回（GPU カーネルのコンパイル）を除いています。

| | Irodori-TTS のまま | このパッケージ |
| --- | --- | --- |
| 最初の文の音声ができるまで | 11.98 秒 | 0.14 秒 |
| 全体ができるまで | 11.98 秒 | 1.27 秒 |
| 生成した音声の長さ | 60.0 秒 | 61.1 秒 |

「Irodori-TTS のまま」は、PDD モデルを読む差し替え（本家では読めないため）だけを当て、codec 本来のデコーダで文章を1回で生成したものです。この文章は60秒に収まらず詰め込まれます（後述）。両方とも bf16、`--cfg-guidance-mode alternating`、同じシード、電子透かしなしです。

聴き比べ用の音声を置いています。

- [examples/samples/upstream.ogg](examples/samples/upstream.ogg)：Irodori-TTS のまま
- [examples/samples/patched.ogg](examples/samples/patched.ogg)：このパッケージ

確かめた環境は次のとおりです。ほかの GPU や NVIDIA の環境では試していません。

- Windows 11、AMD Ryzen AI Max+ 395（Radeon 8060S、gfx1151）
- Python 3.12、torch 2.12.0+rocm7.14.0、triton-windows 3.9.0.post30、comfy-kitchen 0.2.42
- Irodori-TTS 883a3ae

## 差し替える内容

| 差し替え | 効果（実測） |
| --- | --- |
| PDD 蒸留モデル（[dena-ai/Irodori-TTS-v5-Small-PDD-2step](https://huggingface.co/dena-ai/Irodori-TTS-v5-Small-PDD-2step) / 4step）を読めるようにする | 40 ステップが 2 ステップになる。本家のランタイムはこのモデルを読めない |
| 軽量デコーダ（[dena-ai/Semantic-DACVAE-Japanese-32dim-Distilled-Decoder](https://huggingface.co/dena-ai/Semantic-DACVAE-Japanese-32dim-Distilled-Decoder)）を使う | 約40秒の音声のデコードが 8.0 秒から 1.4 秒（CPU、w384） |
| 軽量デコーダを GPU の bf16 で、MIOpen を使わずに動かす | MIOpen は音声の長さが変わるたびに計算方法を探し直す。PyTorch 自身の畳み込みなら、初めての長さでも 0.1〜0.25 秒 |
| DiT のアテンションを comfy-kitchen の INT8 カーネルにする | この GPU では PyTorch にマスク付きアテンションの速いカーネルがない。40 ステップのサンプリングが 8.5 秒から 3.1 秒（bf16、約38秒の音声） |
| デコーダの Snake 活性化を Triton のカーネル1つにする | 60秒の音声のデコードが 251 ms から 165 ms |
| RMSNorm と AdaLN の正規化を Triton のカーネル1つにする | サンプリングが 117 ms から 110 ms |
| 末尾の無音を探す処理を、全位置まとめて判定する | 1フレームごとの GPU との同期（60秒の音声で約1,500回、約100 ms）がなくなる。結果は同じ |
| 本文、キャプション、参照音声のエンコード結果を使い回す | 1回の生成で同じ入力を2回ずつエンコードしていた。出力は同じ |
| 文章を文ごとに分けて生成し、つなぐ | 長い文章が60秒に詰め込まれない。最初の文を早く返せる |

## 入れ方

Irodori-TTS の venv に、ROCm 版の torch 2.12 と triton-windows、comfy-kitchen を入れます。Windows の Radeon 8060S の場合は次のとおりです（`amd-torch-device-*` は GPU に合わせる）。

```powershell
cd <Irodori-TTS のチェックアウト>
uv pip install --python .venv\Scripts\python.exe --index https://repo.amd.com/rocm/whl-multi-arch/ --default-index https://pypi.org/simple --index-strategy unsafe-best-match "torch==2.12.0+rocm7.14.0" "torchaudio==2.11.0+rocm7.14.0" "amd-torch-device-gfx1151==2.12.0+rocm7.14.0" "amd-torch-device-gfx11==2.12.0+rocm7.14.0" "triton-windows==3.9.0.post30"
uv pip install --python .venv\Scripts\python.exe --no-deps "comfy-kitchen==0.2.42"
uv pip install --python .venv\Scripts\python.exe --no-deps -e <このリポジトリ>
```

Irodori-TTS の `pyproject.toml` は torch 2.10 を要求しますが、2.12 で動くことを確かめています。以後 `uv run` や `uv sync` を使うと torch が入れ替わるので、`.venv\Scripts\python.exe` を直接使います。

モデルはこのリポジトリに含めていません。Hugging Face から取得します。

```powershell
hf download dena-ai/Irodori-TTS-v5-Small-PDD-2step --local-dir models\PDD-2step
hf download dena-ai/Semantic-DACVAE-Japanese-32dim-Distilled-Decoder --include "w384-48k/*" --local-dir models\decoder
```

## 使い方

`infer.py` と同じ引数に、このパッケージのオプションを足して使います。出力ファイルの拡張子で形式が決まります（`.wav`、`.ogg`（Opus）、`.mp3`）。

```powershell
.venv\Scripts\python.exe -m irodori_tts_rocm_fast --pdd-steps 2 --codec-decoder models\decoder\w384-48k --no-watermark `
  --checkpoint models\PDD-2step\model.safetensors --model-precision bf16 --cfg-guidance-mode alternating `
  --text "今日はいい天気ですね。散歩に行きましょう。" --output-wav out.ogg
```

| オプション | 意味 |
| --- | --- |
| `--pdd-steps 2` / `4` | PDD のモデルを読む。指定したプロセスでは、そのステップ数の PDD モデルしか読めない |
| `--codec-decoder DIR` | 軽量デコーダのフォルダ（`w384-48k` など） |
| `--cpu-decoder` | 軽量デコーダを GPU ではなく codec と同じデバイスで動かす |
| `--no-ck-attention` | comfy-kitchen を使わない |
| `--no-triton` | RMSNorm と AdaLN を PyTorch のまま計算する |
| `--no-watermark` | SilentCipher の電子透かしを入れない。音声が Irodori-TTS の出力だと後から確かめる手段がなくなる |
| `--no-split` | 文章を分けずに1回で生成する |
| `--repeat N` | N 回生成して時間を表示する。2回目以降が、モデル読み込み後の速さ |

自分のコードから使うときは、ランタイムを作る前に `apply()` を呼びます。

```python
import irodori_tts_rocm_fast
from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, SamplingRequest

irodori_tts_rocm_fast.apply(pdd_steps=2)
runtime = InferenceRuntime.from_key(RuntimeKey(checkpoint="models/PDD-2step/model.safetensors", model_device="cuda", model_precision="bf16"))
irodori_tts_rocm_fast.use_decoder(runtime, "models/decoder/w384-48k")
for piece in irodori_tts_rocm_fast.split_speech("今日はいい天気ですね。散歩に行きましょう。"):
    result = runtime.synthesize(SamplingRequest(text=piece, seed=7), log_fn=None)
```

動作確認用のスクリプトは [examples](examples/) にあります。

## 長い文章を文ごとに生成する理由

Irodori-TTS が1回で生成できる音声は、学習に使ったクリップの長さの60秒までです。長さの予測も60秒の手前で頭打ちになり、それより長い文章は60秒に詰め込まれて、ところどころ聞き取れなくなります。前半と後半に分けて生成すると71秒になる文章を1回で生成したところ、60秒に収まり、一部が崩れました。[examples/samples/upstream.ogg](examples/samples/upstream.ogg) も、文ごとに生成すると61秒になる文章を60秒で読んでいます。

そこで `split_speech()` は、文章を `。！？!?` の後（`「行こう！」と言った` のように「と」「っ」が続くところを除く）と改行で分けます。全部の文で同じシードを使うので、声はそろいます。分けた文には、そこで効いている話し方タグ（`[calm narrative tone]` など）を付け直します。文をまたぐ `<soft>` などの範囲タグは、分けた位置で閉じて、次の文で開き直します。

前の文の音声を Continuation として渡してつなぐ方法も試しました。生成した音声を次の入力にするうちに劣化が積み重なり、50秒あたりから声がこもっていきました（4 kHz より上の成分が半分以下）。そのため文ごとに独立して生成しています。

## ライセンス

MIT。Irodori-TTS（MIT）と、各モデルのライセンスはそれぞれのリポジトリに従います。
