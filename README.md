# koe-asr

Apple Silicon Mac で、録音や動画から日本語の文字起こしと字幕を作成します。ブラウザで時刻をクリックすると、その箇所を聞きながら本文や話者名を直せます。

Local speech recognition for Apple Silicon. Use the browser studio, the C++17 CLI or the opt-in OpenAI-compatible transcription endpoint. Inference runs on your Mac using Metal and Core ML.

**モデルの利用条件**　Cohere Transcribe 2.0 は [Apache 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)、話者分離用の NVIDIA Sortformer は [NVIDIA Open Model License](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2.1) に従います。利用や再配布の前に、使用するモデルの条件を確認してください。[帰属表示](THIRD_PARTY_NOTICES.md)

## Quickstart

Apple Silicon 搭載の Mac、Xcode Command Line Tools、Git、CMake 3.21 以上、Python 3.9 以上、libevent を使います。クローンする場合は、シェル変数 `REPOSITORY_URL` にリポジトリの URL を設定してください。

```bash
git clone "$REPOSITORY_URL" koe-asr
cd koe-asr
brew install cmake libevent
./scripts/setup.sh --download-models --diarize
./koe-asr doctor
./koe-asr serve --open
```

初回は表示された利用条件を確認し、同意する場合は `yes` を入力します。自動化する場合は、同意したうえで `--accept-license` を追加できます。話者分離を使わない場合は `--diarize` を省きます。モデルをすでにお持ちの場合は `./scripts/setup.sh --no-models` でビルドし、次のファイルを `models/` に置きます。取得先と SHA-256 は [sources.json](sources.json) に固定しています。

| モデル | ファイル | 用途 |
| --- | --- | --- |
| Cohere Transcribe 2.0 | `cohere-transcribe-2.0-Q8_0.gguf` | 文字起こし |
| Sortformer v2.1 | `diar_streaming_sortformer_4spk-v2.1-F16.gguf` | 最大4人の話者分離 |

## Studio

Finder で `Koe ASR.command` を開くと、[ブラウザの作業画面](http://127.0.0.1:8732/) が立ち上がります。ファイルをドロップするか、マイクで録音します。言語、話者分離、フィラー除去、時刻表示を選んで「文字起こしを開始」を押します。

結果の本文は直接編集できます。話者名の変更は全行に反映されます。誤判定した行では話者を選び直せます。コピーと TXT・JSON・SRT・VTT の保存に対応しています。設定で履歴保存を有効にすると、ファイル名と結果をブラウザに最大20件保存します。音声は再読み込み後に再生できません。任意のサンプルを `web/example.wav` に置くと試聴ボタンが表示されます。

## CLI

```bash
./koe-asr transcribe "$HOME/Desktop/Voice Memo.m4a" --language ja --format txt
./koe-asr transcribe a.wav b.mp3 --format json --timestamps --style clean
./koe-asr transcribe meeting.m4a --diarize --format json > meeting.json
./koe-asr transcribe interview.mp4 --format srt > interview.srt
./koe-asr transcribe lecture.flac --format vtt > lecture.vtt
./koe-asr transcribe test.wav --backend cpu --threads 4 --warmup
./koe-asr serve --host 127.0.0.1 --port 8732 --open
```

言語は `ja` または `auto`、スタイルは `verbatim` または `clean`、バックエンドは `metal` または `cpu` です。スレッド数は 1〜10 です。`--model` と `--diarize-model` で GGUF を指定できます。JSON は入力ごとに1行で、時刻はミリ秒です。話者別の区間は `speaker_turns` に入ります。字幕は1ファイルずつ出力します。

16 kHz モノラル PCM16 WAV は直接読み込みます。それ以外は macOS の afconvert で一時 WAV に変換します。ボイスメモの M4A、MP3、AAC、AIFF、CAF、FLAC、音声付き MP4 など、Core Audio が読める形式に対応します。音声は1件につき最長2時間です。

## Supported Macs

macOS の Apple Silicon 向けです。実測機は M4・16 GB です。ほかの構成は搭載メモリに基づく推奨設定です。

| チップ | メモリ | 話者分離時の動作 |
| --- | --- | --- |
| M1–M5 | 8〜12 GB | モデルを順番にロード。短い音声から試してください |
| M1–M5 | 16〜20 GB | 文字起こしモデルを解放し、話者分離後に再ロード |
| M1–M5 | 24〜48 GB | 文字起こしモデルを保持して話者分離 |
| M1–M5 | 64 GB 以上 | 同上。複数ファイルでもセッションを再利用 |

既定のスレッド数は高性能コア数と4の小さい方です。メモリの負荷が高い場合やスワップ使用量の増分が物理メモリの 1/64 を超えた場合は推論を中断します。

### Apple M4 · 16 GB · Q8_0

M4 Mac mini（16 GB、4スレッド）の開発時の測定値です。長尺試験には反復音声を使いました。初回の Core ML コンパイル、音声変換、ブラウザへの転送は含みません。

| 処理 | 基準値 | 最適化後 |
| --- | ---: | ---: |
| 60分の文字起こし、単語時刻あり | 117.30秒 | 21.71秒（実時間の165.82倍） |
| 40分の話者分離 | 20.94秒 | 10.84秒 |
| 40分の話者分離と文字起こし、単語時刻あり | 約98.2秒 | 約25.6秒 |

1時間の試験でピークメモリは 1.29 GB、スワップ増分は 0 MiB でした。日本語 FLEURS の100発話で正規化文字誤り率は 2.297% でした。出典は開発時の BENCHMARK.md「通常版 Q8_0 の実測」と STATUS.md の E022 集計です。

## OpenAI-compatible API

`--api` または `KOE_ENABLE_API=1` で有効にします。次の例では、サーバーとクライアントの両方で同じ `KOE_API_KEY` を設定します。キーを省略すると認証は無効です。

```bash
./koe-asr serve --api
```

別のターミナルから実行します。

```bash
curl -fsS http://127.0.0.1:8732/v1/models -H "Authorization: Bearer $KOE_API_KEY"
curl -fsS http://127.0.0.1:8732/v1/audio/transcriptions \
  -H "Authorization: Bearer $KOE_API_KEY" \
  -F file=@memo.m4a -F model=cohere-transcribe-2.0 -F language=ja -F response_format=json
```

`response_format` は `json`、`text`、`srt`、`vtt`、`verbose_json` から選べます。`whisper-1` も同じモデルの別名として受け付けます。`GET /ping` で起動、`GET /health` でチップ、メモリ、モデルの配置を確認できます。サーバーはリクエストを順に処理します。Host は起動時のホスト名とポートに合わせてください。API キーの対象は `/v1/` 以下です。ブラウザ画面は同一オリジンを要求するため、個人利用ではループバックで起動してください。

## Build and test

```bash
./scripts/setup.sh --no-models
ctest --test-dir build --output-on-failure
python3 -m unittest discover -s tests -v
```

セットアップは固定コミットの transcribe.cpp とサブモジュールを取得し、`patches/transcribe.patch` と `patches/ane/` を適用します。Release ビルドでは Metal と Core ML を使用します。テストは合成した無音データを使い、モデルの取得は不要です。

## License

アプリ本体は [MIT](LICENSE) です。上流コードとモデルの条件は [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) を参照してください。
