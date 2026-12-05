"""RVC v2 voice model (weights .safetensors + settings .json) -> synthesizer module, config.json
and synth.onnx.

Input:
- weights: a safetensors file with the synthesizer's state dict (the same keys as the "weight"
  entry of an RVC inference model, such as "emb_g.weight", "enc_p.*", "flow.*", "dec.*"; fp16 or
  fp32). Training-only "enc_q.*" entries may be present or absent.
- settings: a JSON object with "config" (the 18-element RVC synthesizer config list), "version"
  ("v2"), "f0" (1) and "sr" (for example "40k").

Requires RVC WebUI (infer.lib.infer_pack.models_onnx) on sys.path; see
_common.add_rvc_webui_to_path.

The ONNX export steps (dummy inputs, input names, dynamic axes) follow tools/export_onnx.py of
RVC WebUI (Copyright (c) 2023 liujing04, 源文雨, Ftps; MIT License, see THIRD_PARTY_NOTICES.md).
"""

import json
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from _common import export_onnx, int_safe_clamp, sha256_of

NAMES = ["phone", "phone_lengths", "pitch", "pitchf", "sid", "rnd"]
CONFIG_LEN = 18


def _models_onnx():
    import infer.lib.infer_pack.models_onnx as mo  # RVC WebUI (MIT), supplied by the user

    return mo


def read_voice_files(weights_path, settings_path):
    """Read the weights (.safetensors) and the settings (.json). Returns (weight_dict, settings_dict).

    safetensors files hold only tensors, so reading them does not run code. The sha256 of both
    files is printed so it can be compared with the hash recorded by whoever made the files.
    """
    from safetensors.torch import load_file

    weights_path, settings_path = Path(weights_path), Path(settings_path)
    for p in (weights_path, settings_path):
        print(f"  reading {p.name} (sha256 {sha256_of(p)})")
    try:
        settings = json.loads(settings_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise SystemExit(f"Cannot read the settings file {settings_path}: {e}")
    if not isinstance(settings, dict):
        raise SystemExit(f"The settings file must contain a JSON object: {settings_path}")
    config = settings.get("config")
    if not isinstance(config, list) or len(config) != CONFIG_LEN:
        raise SystemExit(f'"config" in {settings_path.name} must be a list of {CONFIG_LEN} values')
    weight = load_file(str(weights_path), device="cpu")
    if "emb_g.weight" not in weight:
        raise SystemExit(f"{weights_path.name} does not look like an RVC synthesizer (emb_g.weight missing)")
    return weight, settings


def load_voice(weights_path, settings_path, name):
    """Load the weights and settings and build the synthesizer. Returns (net, config_json_dict)."""
    mo = _models_onnx()
    weight, settings = read_voice_files(weights_path, settings_path)
    config = list(settings["config"])
    config[-3] = weight["emb_g.weight"].shape[0]  # speaker count, as RVC does at inference time
    version = settings.get("version", "v1")
    f0 = int(settings.get("f0", 1))
    sr = settings.get("sr")
    print(f"  version={version} f0={f0} sr={sr}")
    if version != "v2" or f0 != 1:
        raise SystemExit("Only RVC v2 models with F0 (pitch guidance) are supported")

    net = mo.SynthesizerTrnMsNSFsidM(*config, is_half=False, version="v2")
    missing, unexpected = net.load_state_dict({k: v.float() for k, v in weight.items()}, strict=False)
    real_missing = [m for m in missing if not m.startswith("enc_q.")]  # enc_q is training-only
    if real_missing:
        raise SystemExit(f"Missing weights in the model file: {real_missing[:10]}")
    print(f"  weights loaded (unused entries: {len(unexpected)})")
    net.eval()

    meta = {
        "name": name,
        "version": "v2",
        "f0": 1,
        "sr": str(sr) if sr is not None else None,
        "config": config,
    }
    return net, meta


def write_config(meta, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "config.json"
    path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("  wrote", path)
    return path


@contextmanager
def _no_noise(mo):
    """Replace the sine source's random numbers with zeros so PyTorch and ONNX can be compared."""
    orig_rand, orig_randn_like = mo.torch.rand, mo.torch.randn_like
    mo.torch.rand = lambda *a, **k: torch.zeros(*a, **{x: y for x, y in k.items() if x != "device"})
    mo.torch.randn_like = torch.zeros_like
    try:
        yield
    finally:
        mo.torch.rand, mo.torch.randn_like = orig_rand, orig_randn_like


def _dummy_inputs(frames, seed=0):
    g = torch.Generator().manual_seed(seed)
    phone = torch.randn(1, frames, 768, generator=g)
    lengths = torch.tensor([frames], dtype=torch.long)
    pitch = torch.randint(5, 255, (1, frames), generator=g)
    pitchf = pitch.float() * 2.0
    sid = torch.tensor([0], dtype=torch.long)
    rnd = torch.randn(1, 192, frames, generator=g) * 0.66666
    return phone, lengths, pitch, pitchf, sid, rnd


def _export(net, path):
    export_onnx(
        net,
        _dummy_inputs(200),
        path,
        input_names=NAMES,
        output_names=["audio"],
        dynamic_axes={"phone": [1], "pitch": [1], "pitchf": [1], "rnd": [2], "audio": [2]},
    )


def export_offline(net, out_path, verify=True):
    """Write synth.onnx (dynamic length, used only by `rustrvc-cli offline`)."""
    mo = _models_onnx()
    out_path = Path(out_path)
    if verify:
        import onnxruntime as ort

        with _no_noise(mo), tempfile.TemporaryDirectory() as td:
            check_path = Path(td) / "check_nonoise.onnx"
            _export(net, check_path)
            sess = ort.InferenceSession(str(check_path), providers=["CPUExecutionProvider"])
            for frames in (64, 200, 333):
                x = _dummy_inputs(frames, seed=frames)
                with torch.no_grad(), int_safe_clamp():
                    a = net(*x).numpy()
                b = sess.run(None, {n: t.numpy() for n, t in zip(NAMES, x)})[0]
                print(f"  ONNX check frames={frames}: max abs diff {np.abs(a - b).max():.3e}")
            del sess
    _export(net, out_path)
    print("  wrote", out_path)
    return out_path
