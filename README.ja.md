# RustRVC Client

[English](README.md) | 日本語

RustRVC Client は **RVC v2** の声のモデルを Python なしで動かす、Windows 用のリアルタイムのボイスチェンジャーです。Rust で書かれており、ONNX のモデルを ONNX Runtime（CUDA）で動かします。音声の入出力は WASAPI です。画面（`rustrvc`）とコマンドラインのツール（`rustrvc-cli`）があります。

このリポジトリにはソースコードが入っています。Windows 用の実行ファイルは [Releases](../../releases) に付けています（[Release から入れる](#release-から入れる)）。DLL・基本モデル・声のモデルはリポジトリにも Release にも入っていません。自分のモデルを変換する Python のスクリプトは `tools/` にあります（[モデルの変換](#モデルの変換)）。

## 特徴

- 短いブロック（既定 20ms。20・40・60・100ms から選べる）ごとのストリーミング変換。つなぎ目は SOLA とクロスフェード。
- すべてのモデルの形を固定し、ONNX Runtime の CUDA の実行プロバイダーで **CUDA Graph** を有効にして動かし、呼び出しごとの負担を減らしています。
- HuBERT と RMVPE を並列に実行（RMVPE は専用のスレッド）。特徴量の検索（index）は GPU で、各ブロックの新しいフレームだけを探します。
- fp16 のモデル（`*.fp16.onnx`）にも対応（無ければ fp32）。
- 処理が間に合わないときのブロック長の自動調整。
- WASAPI の共有モード。デバイスが対応していれば低遅延のモード（IAudioClient3）を使います。リサンプラーは自前。入力と出力のデバイスの時計のずれを補正します。
- ノイズゲート、出力の音量を入力に合わせる機能（RMS mix）、入力の倍率、ピークの抑制。
- 入力の AI ノイズ抑制（crate `nnnoiseless` による RNNoise）と入力の自動音量（どちらも任意）。
- ノイズゲートが閉じている間は推論を止めます（GPU を空けるため）。
- 変換中の声の切り替え、声ごとの設定、声ごとの表示名と画像（任意）。
- モニターの出力（変換後の声を別のデバイスで聞く）と素通し。

実際の遅延と処理時間は、GPU・ドライバー・オーディオデバイス・設定によって変わります。

## 動作環境

- Windows 10 / 11（64 bit）。音声の処理に WASAPI を使うので、ほかの OS には対応していません。
- NVIDIA の GPU と、CUDA 13 に対応するドライバー。
- **ONNX Runtime GPU 1.32**（DLL。同梱していません）。
- **CUDA 13** の実行用のライブラリと **cuDNN 9**（同梱していません）。
- ソースからビルドする場合：**edition 2024** に対応する Rust のツールチェーン（Rust 1.85 以降）。
- [docs/MODEL_FORMAT.ja.md](docs/MODEL_FORMAT.ja.md) の形式のモデル（同梱していません）。
- 変換した声をほかのアプリに渡すには、ふつうは仮想オーディオケーブルが要ります。

画面の文字と CLI の出力は日本語です。Windows ではシステムの日本語のフォント（游ゴシックかメイリオ）があれば使います。

## Release から入れる

各 Release には zip `RustRVC_Client-<版>-windows-x64.zip` が付いています。中身は `rustrvc.exe`・`rustrvc-cli.exe`・README・`LICENSE`・`THIRD_PARTY_NOTICES.md`・`THIRD_PARTY_LICENSES.txt`（実行ファイルに組み込まれる Rust の crate のライセンスの全文）です。実行ファイルは Release に書いたコミットから GitHub Actions でビルドしています。

1. zip をフォルダに展開します。
2. [ビルド](#ビルド) に書いたとおり、ONNX Runtime GPU 1.32・CUDA 13・cuDNN 9 を入れます（`onnxruntime.dll` とその CUDA の実行プロバイダーの DLL を `rustrvc.exe` の隣に置くか、`ORT_DYLIB_PATH` を設定します）。
3. モデルを `rustrvc.exe` の隣の `models/` に置きます（[モデル](#モデル)）。
4. `rustrvc.exe`（画面）か `rustrvc-cli.exe`（CLI）を起動します。

## ビルド

```
cargo build --release
```

`target/release/rustrvc.exe`（画面）と `target/release/rustrvc-cli.exe`（CLI）ができます。

crate `ort` は `load-dynamic` の feature でビルドします。ONNX Runtime は **ビルドのときにはリンクせず**、実行のときに読み込みます。DLL は次の順に探します。

1. 環境変数 `ORT_DYLIB_PATH`（`onnxruntime.dll` の絶対パス）
2. 実行ファイルの隣の `onnxruntime.dll`

ONNX Runtime GPU 1.32 を使ってください。そのパッケージの CUDA の実行プロバイダーの DLL を `onnxruntime.dll` の隣に置き、CUDA 13 と cuDNN 9 の DLL を Windows が見つけられるようにします（`PATH` に入れるなど）。CUDA の実行プロバイダーを使えないときは、変換の開始がエラーになります（知らせずに CPU に切り替えることはしません）。

必要な DLL と入手先は次のとおりです。この CUDA 13 の組み合わせで動くことを確かめています。

- ONNX Runtime GPU 1.32：PyPI の `onnxruntime-gpu` 1.32.0（CUDA 13 用のビルド）の wheel を展開し、`onnxruntime/capi/` にある `onnxruntime.dll`・`onnxruntime_providers_cuda.dll`・`onnxruntime_providers_shared.dll` を使います。
- CUDA 13：`cudart64_13.dll`・`cublas64_13.dll`・`cublasLt64_13.dll`・`cufft64_12.dll`（NVIDIA の CUDA Toolkit 13 などに入っています）。
- cuDNN 9（CUDA 13 用）：`cudnn*64_9.dll` のすべて。

単体テスト：`cargo test --release`。

## モデル

**モデルは同梱していません。** ~~自分が権利を持つ、または使用を許された声のモデルを用意し~~RVCクライアントの管轄でないので文言削除。
[docs/MODEL_FORMAT.ja.md](docs/MODEL_FORMAT.ja.md) の形式の ONNX に自分で変換して使ってください。基本モデルの HuBERT と RMVPE の ONNX も要ります。

~~他人の声をその人の許可なく使わないでください。使うモデルのライセンスの条件にも従ってください。~~
RVCクライアントの管轄でないので文言削除。

フォルダの形は次のとおりです。

```
models/
  base/
    hubert.onnx  (hubert.fp16.onnx)
    rmvpe.onnx   (rmvpe.fp16.onnx)
  voices/
    my_voice/
      config.json
      synth_stream.onnx  (synth_stream.fp16.onnx)
      index_knn.onnx     任意
      display.json       任意
      icon.png           任意
```

画面は実行ファイルの隣の `models/` を探します。そのフォルダが無ければ、実行ファイルから見て `../../models` を、中に `voices/` があるときだけ使います（`target/release/` から動かすときは、リポジトリの直下の `models/` に当たります）。ほかの場所は `rustrvc.json` の `models_dir` で指定できます。

## モデルの変換

`tools/` に、RVC v2 のモデルから上のファイルを作る Python のスクリプトがあります。

次の物が要ります。

- Python 3.10 以降と、`tools/requirements.txt` のパッケージ（`pip install -r tools/requirements.txt`。PyTorch は CPU 版で足ります）。Python は 3.12 と 3.13 で動くことを確かめています。2026 年 12 月の時点では、Python 3.15 用の `onnxruntime` と `faiss-cpu` のパッケージが無いため、3.15 では入れられません。
- [RVC WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI) の手元のコピー。**同梱していません**。自分で入手してください。ブランチ `20240604`（コミット `d60cd3d`）で確かめています。最新の `main` には、スクリプトが使う `infer/lib/infer_pack/models_onnx.py` と `infer/lib/rmvpe.py` が無いので使えません。スクリプトはその合成器と RMVPE のコードを import します。フォルダは `--rvc-webui <フォルダ>` か、環境変数 `RVC_WEBUI_DIR` で指定します。
- 基本モデルのファイル `hubert_base.pt` と `rmvpe.pt`（RVC WebUI 用に配布されている物）。
- 自分の声のモデルの 2 つのファイル：重みの `.safetensors` と、`config`・`version`・`f0`・`sr` を書いた設定の `.json`（RVC v2・F0 あり）。`.index` のファイルがあれば、それも要ります。声のモデルの `.pth` には、スクリプトでも下の画面でも、わざと対応していません。`.pth` は読み込むときにプログラムが実行され得る形式だからです。

```
cd tools
python make_base.py --hubert path/to/hubert_base.pt --rmvpe path/to/rmvpe.pt --out ../models/base --rvc-webui path/to/RVC-WebUI
python make_voice.py --safetensors path/to/my_voice.safetensors --config path/to/my_voice.json --index path/to/my_voice.index --out ../models/voices --name my_voice --display-name "My Voice" --rvc-webui path/to/RVC-WebUI
```

**コマンドの代わりに画面で操作する。** `requirements.txt` のパッケージを入れた Python で、`tools/` から `python convert_gui.py` を実行します。RVC WebUI のフォルダを指定し、ファイルとフォルダを選んで変換のボタンを押すと、スクリプトの出力が画面のログに流れます。変換の途中で中止もできます。「基本モデル」のタブでは `hubert_base.pt` と `rmvpe.pt` を変換します（最初に 1 回だけ）。「声のモデル」のタブでは自分の声を変換します。選ぶのは、重み（`.safetensors`）・設定（`.json`）・任意の `.index`（特徴量の行列の `.npy` も選べます）・声の名前（フォルダ名）・任意の表示名・出力先のフォルダです。fp16 版や `synth.onnx` を作るか、大きな index を k-means で縮めるか、変換の後に元のモデルと出力を比べるかは、「詳細な設定を表示」にあります。画面の言葉は Windows の言語に合わせて日本語か英語になり、切り替えもできます。

`make_base.py` は `hubert.onnx`・`rmvpe.onnx` とその fp16 版を書き出します。`make_voice.py` は `config.json`・`synth_stream.onnx`・`synth_stream.fp16.onnx`・`synth.onnx`・`index_knn.onnx`・`display.json` を書き出します（`--no-fp16` などの指定は `--help` を見てください）。fp32 の各 ONNX は、テスト用の入力で PyTorch の元のモデル（index は NumPy で計算した参照）と出力を比べ、最大の差を表示します（`make_voice.py --no-verify` で声の確認を省けます）。fp16 版（`make_fp16.py`）は数値の比較をせず、変換の後に ONNX のモデルの検査（checker）を通すだけです。

- チェックポイントは `torch.load(..., weights_only=True)` で読み（PyTorch は 2.6 以降を使ってください。それより前のバージョンには、これをすり抜ける方法が知られています。それより前のバージョンでは、スクリプトは読み込まずに止まります）、各ファイルの SHA-256 を表示します。それでも、信頼できる入手先から得た、信頼できるファイルだけを変換してください。
- index は faiss の `IndexFlatL2` のファイルならそのまま読めます。ほかの種類の faiss の index（RVC WebUI が書く IVF の index など）は、任意のパッケージ `faiss-cpu` が要ります。特徴量の行列の `.npy` も使えます。点が 20 万を超えるときは、RVC WebUI と同じく k-means で 1 万点にまとめます（`--no-kmeans` で止められます）。

## 画面の使い方

`ORT_DYLIB_PATH` を設定するか `onnxruntime.dll` を隣に置いてから、`rustrvc.exe` を起動します。開始のボタンで、モデルを読み込んで変換を始めます（読み込みに数秒かかります）。停止のボタンで止めます。

主な項目は次のとおりです。

| 項目 | 既定 | 内容 |
|---|---|---|
| 声のモデル | — | `models/voices/` の中のフォルダ（`display.json` があれば表示名）。変換中も選べ、バックグラウンドで新しい声を読み込んで切り替えます |
| キー（半音） | 0 | 声の高さ（−24〜+24） |
| 声の寄せ具合 | 0.75 | index の割合（0〜1）。学習した声の特徴にどれだけ寄せるか。`index_knn.onnx` が要ります |
| 子音の保護 | 0.33 | 息や子音を元の声に近いまま残す度合い（protect、0〜0.5） |
| 入力（マイク）・出力（ほかのアプリへ） | システムの既定 | マイクと出力先（ふつうは仮想オーディオケーブルの入口） |
| モニターの出力先 | 使わない | 変換後の声を聞くための 2 つ目の出力 |
| 入力の音量（倍） | 2 | 変換の前に掛ける倍率（1〜5） |
| ノイズゲート | 0.016 | 入力の大きさ（RMS）がこれより小さい間は、出力を無音にします。0 で切ります |
| 出力の音量 | 1 | 0〜2 |
| 音量を合わせる | 0.5 | 出力の音量の起伏を、入力の起伏にどれだけ寄せるか（0〜1） |
| 素通し | オフ | 変換せずに、マイクの音をそのまま出します |

詳細設定には、つなぎ方（クロスフェード・SOLA）、先読み（なし・10ms・20ms。遅延が同じだけ増えます）、AI ノイズ抑制、入力の自動音量とその上限、無音の間は休む、GPU、精度（fp16・fp32）、ブロック長、自動調整、クロスフェードの長さ、低遅延モードがあります。画面で項目の名前にマウスを乗せると、説明が出ます。

画面は起動のときに `nvidia-smi --query-gpu=index,name --format=csv,noheader` を実行して、GPU の項目に出す一覧を得ます。`nvidia-smi` が無いときや 5 秒以内に返らないときは、一覧は「GPU 0」だけになります。GPU は名前で覚えます。

画面と CLI は起動のときに、自分のプロセスの環境変数 `CUDA_DEVICE_ORDER` を `PCI_BUS_ID` にします（すでに設定してある値は置き換わります）。そのため、CUDA のデバイスの番号は `nvidia-smi` の並びになります。

キー・声の寄せ具合・子音の保護・ノイズゲート・入力の音量・音量を合わせるは、声ごとに覚えます。

入力と出力のデバイスが同じ仮想ケーブルの両端のときは、ループになるので開始しません。

### 設定ファイル `rustrvc.json`

画面は設定を実行ファイルの隣の `rustrvc.json` に自動で保存します。このファイルが壊れていた場合は既定の値で起動し、元のファイルを `rustrvc.json.bad` として残します。デバイスの ID や個人の設定が入るので、`.gitignore` で Git から外してあります。

例を示します（値は説明のための物です）。

```json
{
  "models_dir": "",
  "voice": "my_voice",
  "input_id": null,
  "output_id": null,
  "monitor_id": null,
  "key": 3.0,
  "index_rate": 0.6,
  "protect": 0.33,
  "out_gain": 1.0,
  "monitor_on": false,
  "monitor_gain": 0.8,
  "block_ms": 20,
  "crossfade_ms": 10,
  "sola_ms": 10,
  "tail_margin_ms": 0,
  "extra_ms": 2000,
  "prefill_ms": 10,
  "low_latency": true,
  "gpu_name": "",
  "auto_block": true,
  "fp16": true,
  "idle_skip": true,
  "denoise": false,
  "agc": false,
  "agc_max_gain": 15.0,
  "gate_threshold": 0.016,
  "volume_follow": 0.5,
  "input_gain": 2.0,
  "voice_profiles": {
    "my_voice": { "key": 3.0, "index_rate": 0.6, "protect": 0.33, "gate_threshold": 0.016, "volume_follow": 0.5, "input_gain": 2.0 }
  }
}
```

- `models_dir` が空なら既定の場所です。`input_id`・`output_id`・`monitor_id` は WASAPI のデバイスの ID です（`null` はシステムの既定・使わない）。
- 範囲外の値は読み込むときに直します。
- 環境変数 `RUSTRVC_SETTINGS` で、別の設定ファイルを使えます。

## CLI の使い方

```
rustrvc-cli devices
rustrvc-cli stream  <base_dir> <voice_dir> <入力.wav> <出力.wav> [オプション]
rustrvc-cli live    <base_dir> <voice_dir> [--in <デバイス>] [--out <デバイス>] [--seconds N] [オプション]
rustrvc-cli offline <base_dir> <voice_dir> <入力.wav> <出力.wav> [オプション]
```

- `devices`：オーディオデバイスの一覧。
- `stream`：リアルタイムと同じ処理でファイルを変換します。
- `live`：`--seconds` の秒数（既定 10 秒）だけリアルタイム変換します。`--in`・`--out` にはデバイスの名前の一部を書きます（当てはまるデバイスが 1 つだけになるように）。省くと Windows の既定の入力・出力のデバイスを使います。
- `offline`：ファイル全体を一度に変換します。声のフォルダに `synth.onnx` が要ります。
- `<base_dir>` は `models/base`、`<voice_dir>` は `models/voices/<名前>` です。
- 入力の WAV は 16kHz だけに対応しています（複数のチャンネルは平均します）。出力は声のサンプリングレートの 32 bit float の WAV です。
- 共通のオプション：`--key N`、`--gpu N`（既定 0。番号は `nvidia-smi` の並び）、`--fp32`（`stream`・`live` だけ。fp16 の合成器の代わりに fp32 の物を使う）。
- `stream`・`live`：`--block MS`、`--crossfade MS`、`--sola MS`、`--tail-margin N`（先読み。10ms のフレーム数）、`--gate X`、`--input-gain X`、`--rms-mix X`（＝ 1 − 画面の「音量を合わせる」）、`--denoise`、`--agc`、`--agc-max X`、`--no-idle-skip`、`--no-parallel`（HuBERT と RMVPE を別スレッドで同時に動かさず、順に動かす）。
- `stream`・`offline`：`--index-rate R`、`--protect P`。`--cpu` で CPU で動かします。
- `stream`：`--extra MS`（文脈の長さ）。
- `live`：`--monitor <デバイス>`（2 つ目の出力）、`--gain X`（出力の音量）、`--bypass`（素通し）、`--auto-block`、`--no-index`、`--no-low-latency`、`--prefill MS`（開始のときに出力のバッファに入れておく無音。推論の時間のゆれを吸収する。既定 20）、`--target-periods N`（出力のデバイスに溜める量。デバイスの周期の何倍か。既定 2）。

次は診断用のコマンドとオプションです。不具合の切り分けに使うもので、ふだんは使いません。

- `rustrvc-cli cable-test --in <デバイス> --out <デバイス>`：出力にクリックを出し、入力に戻るまでの時間を測ります。変換はしません。使う前に、仮想ケーブルなどで出力を入力に戻してください。
- `live --measure-loop`：出力を入力に戻した状態で、変換した声の代わりにクリックを出し、折り返しの時間と変換の遅延の見積もりを出します。
- `live --record <ファイル.wav>`：変換した音を、終わるときに WAV（声のサンプリングレート）に書きます。`--bypass` の間は、代わりにマイクの入力そのもの（AI ノイズ抑制・自動音量をオンにしていれば、それを掛けた後の音）を記録します。同じ名前のファイルがあれば確認せずに上書きし、長さの上限はありません（終わるまで音をメモリーにためます）。
- `live --play <ファイル.wav> --play-dev <デバイス>`：16kHz の WAV を別の出力デバイス（仮想ケーブルなど）に再生し、マイクの代わりの入力にします。
- `stream`：`--xfade power|split|amp`（クロスフェードの形）、`--no-phase-sync`、`--noise-sync`、`--dec-ctx N`、`--rmvpe-frames N` で、中の処理の細かい所を変えます。
- 環境変数：`RUSTRVC_TRACE=1` でブロックごとの処理時間を標準エラーに書きます。`RUSTRVC_NO_MMCSS` を設定すると（値は見ず、設定してあるかだけで決まります）、録音・再生のスレッドの優先度（MMCSS）を上げません。`RUSTRVC_CONV_SEARCH=heuristic|exhaustive|default` で cuDNN の畳み込みの計算方法の選び方を変えます。`RUSTRVC_VRAM_SAVE=0` で VRAM の確保を抑えません。`RUSTRVC_IDLE_KEEPALIVE_MS=N` で、無音で推論を止めている間にも推論する間隔を変えます（既定 40。0 で推論しない）。

## ほかのソフトウェア

[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) を見てください。Release の zip には Rust の crate のライセンスの全文 `THIRD_PARTY_LICENSES.txt` も入れています。推論の処理は [Retrieval-based-Voice-Conversion-WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI)（MIT ライセンス）の方式に合わせています。

## ライセンス

このリポジトリのコードは [MIT ライセンス](LICENSE) です。

## 免責

このソフトウェアは「現状のまま」提供され、いかなる保証もありません。使用によって生じた損害やトラブルについて、作者は責任を負いません。使うモデル、そのモデルが再現する声の権利、変換した音声の使い方については、利用者が責任を持ってください。
