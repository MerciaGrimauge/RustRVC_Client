# RustRVC Client

English | [日本語](README.ja.md)

RustRVC Client is a real-time voice changer for Windows that runs **RVC v2** voice models without Python. It is written in Rust and runs ONNX models with ONNX Runtime (CUDA). Audio is captured and played with WASAPI. It has a GUI (`rustrvc`) and a command-line tool (`rustrvc-cli`).

This repository contains the source code. Windows executables are attached to the [Releases](../../releases) (see [Installing from a release](#installing-from-a-release)). DLLs, base models and voice models are not included in the repository or in the releases. Python scripts for converting your own models are in `tools/` (see [Converting models](#converting-models)).

## Features

- Streaming conversion in small blocks (default 20 ms, selectable 20 / 40 / 60 / 100 ms), joined with SOLA and a crossfade.
- All models run with fixed shapes on ONNX Runtime's CUDA execution provider with **CUDA Graph** enabled, to reduce per-call overhead.
- HuBERT and RMVPE run in parallel (RMVPE on its own thread); feature retrieval ("index") runs on the GPU and only searches the newest frames of each block.
- Optional fp16 models (`*.fp16.onnx`) with fp32 fallback.
- Automatic block-size adjustment when processing cannot keep up.
- WASAPI shared mode, using the low-latency mode (IAudioClient3) when the device supports it; own resampler; clock-drift compensation between input and output devices.
- Noise gate, output-level following (RMS mix), input gain, peak limiting.
- Optional input noise suppression (RNNoise via the `nnnoiseless` crate) and automatic input gain.
- Inference pauses while the noise gate is closed (to free the GPU).
- Voice switching while running, per-voice settings, optional display name and icon per voice.
- Optional monitor output (listen to the converted voice on another device) and bypass.

Actual latency and processing time depend on your GPU, drivers, audio devices and settings.

## Requirements

- Windows 10 / 11 (64-bit). The audio code uses WASAPI, so other operating systems are not supported.
- An NVIDIA GPU with a driver that supports CUDA 13.
- **ONNX Runtime GPU 1.32** (the DLLs; not included).
- **CUDA 13** runtime libraries and **cuDNN 9** (not included).
- To build from source: Rust toolchain with **edition 2024** support (Rust 1.85 or later).
- Models in the format described in [docs/MODEL_FORMAT.md](docs/MODEL_FORMAT.md) (not included).
- To pass the converted voice to another application, a virtual audio cable is usually needed.

The GUI text and the CLI messages are in Japanese. On Windows the GUI uses the system Japanese fonts (Yu Gothic or Meiryo) if present.

## Installing from a release

Each release has a zip file `RustRVC_Client-<version>-windows-x64.zip` with `rustrvc.exe`, `rustrvc-cli.exe`, this README, `LICENSE`, `THIRD_PARTY_NOTICES.md` and `THIRD_PARTY_LICENSES.txt` (the full license texts of the Rust crates built into the executables). The executables are built by GitHub Actions from the commit named in the release.

1. Extract the zip to a folder.
2. Install ONNX Runtime GPU 1.32, CUDA 13 and cuDNN 9 as described in [Building](#building) (put `onnxruntime.dll` and its CUDA provider DLLs next to `rustrvc.exe`, or set `ORT_DYLIB_PATH`).
3. Put your models in a `models/` folder next to `rustrvc.exe` (see [Models](#models)).
4. Start `rustrvc.exe` (GUI) or `rustrvc-cli.exe` (CLI).

## Building

```
cargo build --release
```

This produces `target/release/rustrvc.exe` (GUI) and `target/release/rustrvc-cli.exe` (CLI).

The `ort` crate is built with the `load-dynamic` feature: ONNX Runtime is **not linked at build time** but loaded at run time. The program looks for the DLL in this order:

1. the environment variable `ORT_DYLIB_PATH` (full path to `onnxruntime.dll`);
2. `onnxruntime.dll` next to the executable.

Use the ONNX Runtime GPU 1.32 build. The CUDA execution provider DLLs of that package must be next to `onnxruntime.dll`, and the CUDA 13 and cuDNN 9 DLLs must be findable by Windows (for example on `PATH`). If the CUDA provider cannot be initialised, starting conversion fails with an error (it does not silently fall back to the CPU).

The required DLLs and where to get them (tested with the CUDA 13 combination below):

- ONNX Runtime GPU 1.32: unpack the wheel of `onnxruntime-gpu` 1.32.0 (the CUDA 13 build) from PyPI and use `onnxruntime.dll`, `onnxruntime_providers_cuda.dll` and `onnxruntime_providers_shared.dll` from its `onnxruntime/capi/` folder.
- CUDA 13: `cudart64_13.dll`, `cublas64_13.dll`, `cublasLt64_13.dll` and `cufft64_12.dll` (included in NVIDIA's CUDA Toolkit 13, for example).
- cuDNN 9 (for CUDA 13): all `cudnn*64_9.dll` files.

Unit tests: `cargo test --release`.

## Models

**No models are included.** Prepare a voice model that you own or are permitted to use, and convert it yourself to the ONNX format described in [docs/MODEL_FORMAT.md](docs/MODEL_FORMAT.md). You also need ONNX versions of the HuBERT and RMVPE base models.

Do not use another person's voice without their permission, and follow the license terms of every model you use.

Folder layout:

```
models/
  base/
    hubert.onnx  (hubert.fp16.onnx)
    rmvpe.onnx   (rmvpe.fp16.onnx)
  voices/
    my_voice/
      config.json
      synth_stream.onnx  (synth_stream.fp16.onnx)
      index_knn.onnx     optional
      display.json       optional
      icon.png           optional
```

The GUI looks for `models/` next to the executable. If that folder does not exist, it uses `../../models` relative to the executable, but only if that folder contains `voices/` (this is the repository root when running from `target/release/`). Another location can be set via `models_dir` in `rustrvc.json`.

## Converting models

`tools/` contains Python scripts that create the files above from an RVC v2 model.

They need:

- Python 3.10 or later and the packages in `tools/requirements.txt` (`pip install -r tools/requirements.txt`; a CPU build of PyTorch is enough). Tested with Python 3.12 and 3.13. As of December 2026, Python 3.15 cannot be used because `onnxruntime` and `faiss-cpu` have no packages for it.
- A local copy of [RVC WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI). It is **not included**; clone it yourself. Tested with the branch `20240604` (commit `d60cd3d`), for example `git clone -b 20240604 https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI`. The current `main` lacks `infer/lib/infer_pack/models_onnx.py` and `infer/lib/rmvpe.py`, which the scripts use, so it does not work. The scripts import its synthesizer and RMVPE code. Pass its folder with `--rvc-webui <folder>` or the environment variable `RVC_WEBUI_DIR`.
- The base model files `hubert_base.pt` and `rmvpe.pt` (distributed for RVC WebUI).
- Your voice model as two files: the weights (`.safetensors`) and the settings (`.json` containing `config`, `version`, `f0` and `sr`; RVC v2 with F0), plus its `.index` file if you have one. Voice models in the `.pth` format are intentionally not supported, by either the scripts or the window below: a `.pth` file can run code when it is loaded.

```
cd tools
python make_base.py --hubert path/to/hubert_base.pt --rmvpe path/to/rmvpe.pt --out ../models/base --rvc-webui path/to/RVC-WebUI
python make_voice.py --safetensors path/to/my_voice.safetensors --config path/to/my_voice.json --index path/to/my_voice.index --out ../models/voices --name my_voice --display-name "My Voice" --rvc-webui path/to/RVC-WebUI
```

**Using a window instead of commands.** Run `python convert_gui.py` in `tools/` (with the same Python where you installed `requirements.txt`). Set the RVC WebUI folder, choose the files and folders, then press the convert button; the output of the scripts is shown in the window's log, and a running conversion can be cancelled. The **Base models** tab converts `hubert_base.pt` and `rmvpe.pt` (needed once). The **Voice model** tab converts your voice: the weights (`.safetensors`), the settings (`.json`), an optional `.index` (a `.npy` feature matrix can also be chosen), the voice name (folder name), an optional display name, and the output folder. Options such as making the fp16 version, making `synth.onnx`, k-means reduction of large indexes and checking the output against the original model are under "Show detailed settings". The window is shown in Japanese or English depending on the Windows language, and can be switched.

`make_base.py` writes `hubert.onnx`, `rmvpe.onnx` and their fp16 variants. `make_voice.py` writes `config.json`, `synth_stream.onnx`, `synth_stream.fp16.onnx`, `synth.onnx`, `index_knn.onnx` and `display.json` (see `--help` for options such as `--no-fp16`). Each fp32 ONNX model is run on test inputs and compared with the PyTorch original (the index with a NumPy reference), and the maximum difference is printed (`make_voice.py --no-verify` skips the voice checks). The fp16 variants (`make_fp16.py`) are not compared numerically; they are only validated with the ONNX model checker after conversion.

- Checkpoints are loaded with `torch.load(..., weights_only=True)` (use PyTorch 2.6 or later; earlier versions have a known way around it, and the scripts stop without loading on them), and each file's SHA-256 is printed. Still, only convert files you trust and obtained from a source you trust.
- The index reader handles faiss `IndexFlatL2` files directly. Other faiss index types (such as the IVF index written by RVC WebUI) need the optional `faiss-cpu` package; a `.npy` feature matrix also works. More than 200,000 vectors are reduced to 10,000 with k-means, as RVC WebUI does (`--no-kmeans` to disable).

## Using the GUI

Run `rustrvc.exe` (with `ORT_DYLIB_PATH` set, or `onnxruntime.dll` placed next to it). Press the start button to load the models and start conversion (loading takes a few seconds); press stop to end it.

Main settings (the GUI label is shown in brackets):

| Setting | Default | Description |
|---|---|---|
| Voice (声のモデル) | — | A folder under `models/voices/` (its display name if `display.json` exists). Can be changed while running; the new voice is loaded in the background. |
| Key (キー（半音）) | 0 | Pitch shift, -24 to +24. |
| Index rate (声の寄せ具合) | 0.75 | How strongly features are pulled towards the voice's training features (0–1). Needs `index_knn.onnx`. |
| Protect (子音の保護) | 0.33 | Keeps breath and unvoiced consonants closer to the original (0–0.5). |
| Input device (入力（マイク）) / Output device (出力（ほかのアプリへ）) | system default | Microphone and output (usually the input side of a virtual audio cable). |
| Monitor output (モニターの出力先) | off | A second output to hear the converted voice. |
| Input gain (入力の音量（倍）) | 2 | Multiplier applied before conversion (1–5). |
| Noise gate (ノイズゲート) | 0.016 | Output is muted while the input level (RMS) is below this. 0 disables it. |
| Output gain (出力の音量) | 1 | 0–2. |
| Volume follow (音量を合わせる) | 0.5 | How much the output loudness follows the input loudness (0–1). |
| Bypass (素通し) | off | Outputs the microphone signal without conversion. |

Advanced settings include: seam shape (crossfade / SOLA), look-ahead (0 / 10 / 20 ms, adds the same amount of latency), noise suppression, automatic input gain and its maximum, pausing inference during silence, GPU, precision (fp16 / fp32), block length, automatic block adjustment, crossfade length and low-latency mode. Hover over a setting name in the GUI for a description.

At start-up the GUI runs `nvidia-smi --query-gpu=index,name --format=csv,noheader` to list the GPUs for the GPU setting. If `nvidia-smi` is not found or does not answer within 5 seconds, the list shows only "GPU 0". The GPU is remembered by name.

Both the GUI and the CLI set the environment variable `CUDA_DEVICE_ORDER` to `PCI_BUS_ID` for their own process at start-up (replacing any value you set), so CUDA device numbers follow the `nvidia-smi` order.

Key, index rate, protect, noise gate, input gain and volume follow are remembered per voice.

If the input device and the output device are the two ends of the same virtual cable, the GUI refuses to start (it would create a feedback loop).

### Settings file `rustrvc.json`

The GUI saves its settings automatically to `rustrvc.json` next to the executable. If the file is broken, the defaults are used and the old file is kept as `rustrvc.json.bad`. The file contains your device IDs and personal settings, so it is excluded from Git by `.gitignore`.

Example (values are illustrative):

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

- `models_dir` empty means the default location. `input_id` / `output_id` / `monitor_id` are WASAPI device IDs (`null` = system default / unused).
- Out-of-range values are corrected when the file is loaded.
- The environment variable `RUSTRVC_SETTINGS` can point the GUI to a different settings file.

## Using the CLI

```
rustrvc-cli devices
rustrvc-cli stream  <base_dir> <voice_dir> <input.wav> <output.wav> [options]
rustrvc-cli live    <base_dir> <voice_dir> [--in <device>] [--out <device>] [--seconds N] [options]
rustrvc-cli offline <base_dir> <voice_dir> <input.wav> <output.wav> [options]
```

- `devices` lists audio devices.
- `stream` converts a file with the same processing as real-time conversion.
- `live` runs real-time conversion for `--seconds` seconds (default 10). `--in` / `--out` take part of a device name (it must match exactly one device); without them, the Windows default input / output device is used.
- `offline` converts a whole file at once; it needs `synth.onnx` in the voice folder.
- `<base_dir>` is `models/base`, `<voice_dir>` is `models/voices/<name>`.
- Input WAV files must be 16 kHz (mono or multi-channel; channels are averaged). Output is a 32-bit float WAV at the voice's sample rate.
- Common options: `--key N`, `--gpu N` (default 0; numbers follow the `nvidia-smi` order), `--fp32` (`stream` / `live` only; uses the fp32 synthesizer instead of the fp16 one).
- `stream` / `live`: `--block MS`, `--crossfade MS`, `--sola MS`, `--tail-margin N` (look-ahead in 10 ms frames), `--gate X`, `--input-gain X`, `--rms-mix X` (= 1 − the GUI's "volume follow"), `--denoise`, `--agc`, `--agc-max X`, `--no-idle-skip`, `--no-parallel` (run HuBERT and RMVPE one after the other instead of in parallel threads).
- `stream` / `offline`: `--index-rate R`, `--protect P`; `--cpu` runs on the CPU.
- `stream`: `--extra MS` (context length).
- `live`: `--monitor <device>` (second output), `--gain X` (output gain), `--bypass`, `--auto-block`, `--no-index`, `--no-low-latency`, `--prefill MS` (silence put in the output buffer at the start to absorb variation in inference time; default 20), `--target-periods N` (how many device periods to keep queued on the output device; default 2).

Diagnostic commands and options (for troubleshooting; not needed for normal use):

- `rustrvc-cli cable-test --in <device> --out <device>` sends clicks to the output and measures how long they take to come back on the input (connect the output back to the input, e.g. with a virtual cable). No conversion.
- `live --measure-loop`: with the output connected back to the input, outputs clicks instead of the converted voice and prints the measured round trip and the estimated conversion latency.
- `live --record <file.wav>` writes the converted audio (at the voice's sample rate) to a WAV file when the run ends. While `--bypass` is on, it records the microphone input itself instead (after noise suppression and automatic gain, if enabled). An existing file is overwritten without asking, and there is no length limit (the audio is kept in memory until the end).
- `live --play <file.wav> --play-dev <device>` plays a 16 kHz WAV file to another output device (e.g. a virtual cable) so it can be used as the input instead of a microphone.
- `stream`: `--xfade power|split|amp` (crossfade shape), `--no-phase-sync`, `--noise-sync`, `--dec-ctx N`, `--rmvpe-frames N` change internal processing details.
- Environment variables: `RUSTRVC_TRACE=1` prints per-block timings to standard error; `RUSTRVC_NO_MMCSS` (any value; only whether it is set matters) does not raise the priority of the audio threads (MMCSS); `RUSTRVC_CONV_SEARCH=heuristic|exhaustive|default` selects the cuDNN convolution algorithm search; `RUSTRVC_VRAM_SAVE=0` lets ONNX Runtime allocate VRAM more freely; `RUSTRVC_IDLE_KEEPALIVE_MS=N` sets how often inference still runs while it is paused during silence (default 40, 0 = never).

## Third-party software

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The release zip also contains `THIRD_PARTY_LICENSES.txt` with the full license texts of the Rust crates. The inference pipeline follows the method of [Retrieval-based-Voice-Conversion-WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI) (MIT License).

## License

The code in this repository is licensed under the [MIT License](LICENSE).

## Disclaimer

This software is provided "as is", without warranty of any kind. The authors are not liable for any damage or trouble arising from its use. You are responsible for the models you use, for having the rights to the voices they reproduce, and for how you use the converted audio.
