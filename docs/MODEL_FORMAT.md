# Model format

English | [日本語](MODEL_FORMAT.ja.md)

RustRVC Client ships **no models**. To use it you have to export your own ONNX files in the format described here (the scripts in [`tools/`](../tools) do this from an RVC v2 model; see "Creating the files" below). This document describes what the program expects from each file; the scripts in `tools/` produce files that follow it.

## Folder layout

```
models/
  base/
    hubert.onnx              required
    rmvpe.onnx               required
    hubert.fp16.onnx         optional (used when "fp16" is on)
    rmvpe.fp16.onnx          optional (used when "fp16" is on)
  voices/
    my_voice/                one folder per voice; the folder name is the voice ID
      config.json            required
      synth_stream.onnx      required (real-time conversion)
      synth_stream.fp16.onnx optional (used when "fp16" is on)
      index_knn.onnx         optional (feature retrieval / "index")
      synth.onnx             optional (only for `rustrvc-cli offline`)
      display.json           optional (display name in the GUI)
      icon.png               optional (icon in the GUI)
```

- The GUI lists a folder under `voices/` only if it contains both `config.json` and `synth_stream.onnx`.
- The GUI looks for `models/` next to the executable first; if it does not exist, it uses `../../models` relative to the executable when that folder contains `voices/` (this matches `target/release/` in a source checkout). Any other location can be stored in `rustrvc.json` (`models_dir`).
- The CLI takes the `base` folder and the voice folder as arguments.

## General rules

- All models are loaded with ONNX Runtime (CUDA execution provider, or CPU for some CLI modes).
- For real-time conversion every model runs with **fixed shapes**: the program overrides named (symbolic) dimensions with `with_dimension_override` and binds fixed-size buffers (I/O binding, CUDA Graph). The dimension names listed below should therefore be used as the symbolic dimension names in your ONNX files. The scripts in `tools/` export these names as symbolic dimensions.
- Inputs and outputs are bound by **name**. Tensor names must match exactly.
- The real-time path binds exactly the inputs listed below. Additional required inputs in the model cannot be satisfied.
- **fp16 variants** (`*.fp16.onnx`): the program always feeds and reads fp32 (and int64) tensors, so an fp16 variant must keep **fp32 inputs/outputs** and use fp16 only internally. A variant is chosen per file: `<stem>.fp16.onnx` is used if it exists and fp16 is enabled, otherwise `<stem>.onnx`. `index_knn.onnx` and `synth.onnx` have no fp16 variant.
- Audio fed to the models is mono, 16 kHz, float32, nominal range -1..1. Before inference the program applies the input gain and a 48 Hz high-pass filter (5th-order Butterworth, the same filter RVC uses); your models do not need to do that.

## base/hubert.onnx — content features

| | Name | Type | Shape |
|---|---|---|---|
| Input | `wav16k` | float32 | `[1, samples]` |
| Output | `feats` | float32 | `[1, frames, 768]` |

- Symbolic dimension overridden by the program: `samples`.
- One output frame per 20 ms (320 samples at 16 kHz).
- Real-time path: the input length is `W + 80` (W = window length, a multiple of 320; the last 80 samples are a reflection of the window end) and the program expects exactly `frames = W / 320`. This matches the frame count of the HuBERT convolutional front-end (`floor((samples - 400) / 320) + 1`).
- Offline path: any length is accepted; the frame count is taken from the output shape.
- The feature dimension is fixed at 768 (RVC v2).
- The features are the output of transformer layer 12 of HuBERT Base (768 dims, without the final projection), the same features RVC v2 uses (`tools/hubert_model.py`). They must match the features your voice model was trained on.

## base/rmvpe.onnx — pitch salience

| | Name | Type | Shape |
|---|---|---|---|
| Input | `wav16k` | float32 | `[1, samples]` |
| Output | `salience` | float32 | `[1, frames, 360]` |

- Symbolic dimension overridden by the program: `samples`.
- The model takes the **raw waveform**, so the mel-spectrogram computation must be inside the ONNX graph.
- One frame per 10 ms (hop 160 samples); `frames = samples / 160 + 1` (centered framing).
- The program only uses lengths where `frames` is a multiple of 32: `samples = 160 * (frames - 1)`. Real-time default is 64 frames (`samples = 10080`); the offline path pads with zeros up to the next valid length.
- `salience` is the per-frame activation over 360 pitch bins (values compared with the threshold 0.03, so it is expected to be in 0..1, i.e. after the sigmoid).
- Decoding is done by the program (`dsp::rmvpe_decode`): take the arg-max bin `c`; if its value <= 0.03 the frame is unvoiced (F0 = 0); otherwise compute the salience-weighted mean of `cents(bin) = 20 * bin + 1997.3794084376191` over bins `c-4..c+4`, and `F0 = 10 * 2^(cents / 1200)` Hz. This is the RMVPE decoding used by RVC.

## voices/<name>/config.json

```json
{
  "name": "my_voice",
  "version": "v2",
  "f0": 1,
  "sr": "40k",
  "config": [1025, 32, 192, 192, 768, 2, 6, 3, 0, "1", [3, 7, 11], [[1, 3, 5], [1, 3, 5], [1, 3, 5]], [10, 10, 2, 2], 512, [16, 16, 4, 4], 109, 256, 40000]
}
```

| Key | Type | Required | Meaning |
|---|---|---|---|
| `name` | string | yes | Name (used in error messages). Not the display name — see `display.json`. |
| `version` | string | yes | Must be `"v2"`. |
| `f0` | integer | yes | Must be `1` (pitch-guided model). |
| `sr` | string | no | Read but not used. |
| `config` | array | yes | The synthesizer hyper-parameter list in the order used by RVC v2 model files. |

Only two entries of `config` are used:

- index 12 (13th element): `upsample_rates` (array of integers). Their product is `upp`, the number of output samples per 10 ms frame.
- the last element: the output sample rate (integer, 8000..96000).

The GUI, `rustrvc-cli stream` and `rustrvc-cli live` check that the sample rate is within 8000..96000 and that `upp * 100 == sample rate` (e.g. 10·10·2·2 = 400 and 40000 Hz). `rustrvc-cli offline` does not perform these two checks; it only reads the sample rate. The other entries are not read; the example above is the usual RVC v2 40 kHz list and is shown only for illustration. Only RVC v2 with F0 is supported (v1 and non-F0 models are rejected).

## voices/<name>/synth_stream.onnx — streaming synthesizer (required)

This is **not** a plain export of the RVC synthesizer. It is an RVC v2 synthesizer with a streaming-oriented interface: the whole window goes in, only the tail comes out, and all randomness and the initial sine phase are inputs (random number generation inside a CUDA Graph would repeat the same values on every replay).

Symbolic dimensions overridden by the program:

| Name | Meaning |
|---|---|
| `T` | Window length in 10 ms frames (`W / 160`) |
| `L` | Number of output frames (block + crossfade + SOLA search + tail margin, in 10 ms frames) |
| `C` | Decoder left context in frames (default 8) |
| `NS` | `(C + L) * upp` |

Inputs:

| Name | Type | Shape | Content |
|---|---|---|---|
| `phone` | float32 | `[1, T, 768]` | Content features per 10 ms frame (HuBERT 20 ms frames repeated twice, then index blending and `protect` applied by the program) |
| `pitch` | int64 | `[1, T]` | Coarse pitch 1..255 (see below) |
| `pitchf` | float32 | `[1, T]` | F0 in Hz per frame, 0 = unvoiced |
| `sid` | int64 | `[1]` | Speaker ID; always 0 |
| `rnd` | float32 | `[1, 192, T]` | Latent noise for the flow: standard normal × 0.66666 (channels first) |
| `noise` | float32 | `[1, NS, 1]` | Standard-normal noise for the harmonic source, one value per output sample, covering the last `C + L` frames of the window |
| `phase0` | float32 | `[1, 1, 1]` | Initial phase of the sine source at the start of frame `T - L - C`, in **cycles** (0..1) |
| `len_marker` | float32 | `[L]` | Only the length matters (tells the graph `L`); the program does not write meaningful values |
| `ctx_marker` | float32 | `[C]` | Only the length matters (tells the graph `C`); the program does not write meaningful values |

Output:

| Name | Type | Shape | Content |
|---|---|---|---|
| `audio` | float32 | `[1, 1, L * upp]` | Waveform at the voice's sample rate for the **last `L` frames** of the window |

Behaviour expected by the program:

- The encoder side receives the full window of `T` frames.
- The decoder generates frames `T - L - C .. T`, using the first `C` frames only as left context, and returns the last `L` frames.
- `phase0` is computed by the program as the running sum of `F0 * upp / sample_rate` over the preceding frames, modulo 1, so that the sine phase continues across blocks. The source should start at `phase0` and advance by `F0 / sample_rate` cycles per sample. The bundled export (`tools/export_synth_stream.py`) uses the same computation as RVC's SineGen: a single sine at F0 (no extra harmonics), F0 held constant within each 10 ms frame, the phase accumulated per sample from `phase0`, and unvoiced frames get noise without the sine. Another export may differ internally as long as it keeps this interface.
- `noise` is used as the source's additive noise term (the model applies its own amplitude).
- The coarse pitch is computed as in RVC: `mel = 1127 * ln(1 + f0 / 700)`; if `mel > 0`, `mel = (mel - mel(50)) * 254 / (mel(1100) - mel(50)) + 1`; clamp to 1..255 and round half to even.
- `synth_stream.onnx` has no `phone_lengths` input.

## voices/<name>/synth.onnx — offline synthesizer (optional)

Used only by `rustrvc-cli offline`. Shapes are dynamic (`n` = number of 10 ms frames).

| | Name | Type | Shape |
|---|---|---|---|
| Input | `phone` | float32 | `[1, n, 768]` |
| Input | `phone_lengths` | int64 | `[1]` (value `n`) |
| Input | `pitch` | int64 | `[1, n]` |
| Input | `pitchf` | float32 | `[1, n]` |
| Input | `sid` | int64 | `[1]` (value 0) |
| Input | `rnd` | float32 | `[1, 192, n]` (standard normal × 0.66666) |
| Output | `audio` | float32 | any shape; read as `n * upp` samples |

The sine source's randomness is internal to this model (there are no `noise` / `phase0` inputs).

## voices/<name>/index_knn.onnx — feature retrieval (optional)

| | Name | Type | Shape |
|---|---|---|---|
| Input | `feats` | float32 | `[N, 768]` |
| Output | `retrieved` | float32 | `[N, 768]` |

- Symbolic dimension overridden by the program: `N` (the number of newest HuBERT frames searched per block).
- The index vectors are **embedded in the ONNX file**; the program does not read faiss `.index` files or any other index data.
- The output is expected to be, for each input row, the weighted average of its top-8 nearest neighbours among the training features of the voice (the program blends it as `retrieved * index_rate + feats * (1 - index_rate)`).
- The bundled `tools/build_index_onnx.py` uses the same retrieval as RVC inference: squared L2 distance `d`, the 8 nearest vectors, weights `1 / d²` normalised to sum to 1. The stored vectors and the dot products are fp16; everything else is fp32. It also outputs `score` and `ix`, which the program does not read.
- If the file is missing, retrieval is skipped (equivalent to `index_rate = 0`).

## voices/<name>/display.json (optional)

```json
{ "name": "My Voice" }
```

UTF-8 JSON. `name` is trimmed, control characters are removed, and it is cut to 40 characters. If missing, empty or invalid, the folder name is shown.

## voices/<name>/icon.png (optional)

PNG only, up to 4 MiB. It is shrunk to at most 64 px on the long side; square images look best. Files that are too large or cannot be decoded are ignored.

## Creating the files

The Python scripts in [`tools/`](../tools) create these files from an RVC v2 model you have the rights to use: `make_base.py` (HuBERT and RMVPE) and `make_voice.py` (one voice folder). They need a separately obtained copy of RVC WebUI; see [Converting models](../README.md#converting-models) in the README. You can also write your own export, following the tensor names and shapes above. Voice models are read from safetensors files (with a settings `.json`), which hold only tensors and cannot run code when loaded. The base models `hubert_base.pt` and `rmvpe.pt` are PyTorch checkpoints, which can execute code when loaded; the scripts read them with `weights_only=True` (PyTorch 2.6 or later), which guards against that. Only use base model files from a source you trust.

| File | Script (module in `tools/`) |
|---|---|
| `base/hubert.onnx` | `make_base.py --hubert` (`convert_hubert.py`, `hubert_model.py`) |
| `base/rmvpe.onnx` | `make_base.py --rmvpe` (`convert_rmvpe.py`) |
| `*.fp16.onnx` | `make_fp16.py` (called by both entry scripts unless `--no-fp16`) |
| `config.json`, `synth.onnx` | `make_voice.py --safetensors <weights> --config <settings.json>` (`convert_voice.py`) |
| `synth_stream.onnx` | `make_voice.py` (`export_synth_stream.py`) |
| `index_knn.onnx` | `make_voice.py --index` (`convert_index.py`, `build_index_onnx.py`) |
| `display.json` | `make_voice.py --display-name` |
| (all of the above) | `convert_gui.py` (a window that runs `make_base.py` and `make_voice.py`) |
