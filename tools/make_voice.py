r"""Create a voice folder (models/voices/<name>/) from an RVC v2 model and, optionally, its index.

The model is given as two files: the synthesizer weights (.safetensors) and its settings (.json
with "config", "version", "f0" and "sr"). See convert_voice.py for the expected contents.

Writes config.json, synth_stream.onnx, synth_stream.fp16.onnx, synth.onnx, index_knn.onnx and
display.json (each optional part can be turned off).

Example:
  python make_voice.py --safetensors path/to/my_voice.safetensors --config path/to/my_voice.json \
      --index path/to/my_voice.index --out ../models/voices --name my_voice \
      --display-name "My Voice" --rvc-webui path/to/Retrieval-based-Voice-Conversion-WebUI

Only RVC v2 models with F0 are supported.
RVC WebUI can also be given with the environment variable RVC_WEBUI_DIR.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # also works with python -I / -P

from _common import add_rvc_webui_to_path  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--safetensors", type=Path, required=True, help="synthesizer weights (.safetensors)")
    ap.add_argument("--config", type=Path, required=True, help="model settings (.json with config, version, f0, sr)")
    ap.add_argument("--index", type=Path, help="feature index (.index or .npy); omit to skip index_knn.onnx")
    ap.add_argument("--out", type=Path, required=True, help="voices folder (models/voices)")
    ap.add_argument(
        "--name", help="voice ID = folder name (default: the .safetensors file name without extension)"
    )
    ap.add_argument("--display-name", help="name shown in the GUI (writes display.json)")
    ap.add_argument("--rvc-webui", help="RVC WebUI folder (default: environment variable RVC_WEBUI_DIR)")
    ap.add_argument("--no-fp16", action="store_true", help="do not write synth_stream.fp16.onnx")
    ap.add_argument("--no-offline", action="store_true", help="do not write synth.onnx (only used by rustrvc-cli offline)")
    ap.add_argument("--no-kmeans", action="store_true", help="never reduce large indexes with k-means")
    ap.add_argument("--no-verify", action="store_true", help="skip the PyTorch / ONNX comparisons")
    a = ap.parse_args()

    for p in (a.safetensors, a.config, a.index):
        if p is not None and not p.is_file():
            ap.error(f"file not found: {p}")
    name = a.name or a.safetensors.stem
    out = a.out / name
    out.mkdir(parents=True, exist_ok=True)
    verify = not a.no_verify

    add_rvc_webui_to_path(a.rvc_webui)
    from convert_voice import export_offline, load_voice, write_config
    from export_synth_stream import export_stream

    print(f"[{name}] synthesizer")
    net, meta = load_voice(a.safetensors, a.config, name)
    write_config(meta, out)
    if not a.no_offline:
        export_offline(net, out / "synth.onnx", verify=verify)  # must run before export_stream
    stream = export_stream(net, meta["config"], out / "synth_stream.onnx", verify=verify)
    if not a.no_fp16:
        from make_fp16 import make_fp16

        make_fp16("synth", stream, out / "synth_stream.fp16.onnx")

    if a.index:
        from build_index_onnx import build
        from build_index_onnx import verify as verify_index
        from convert_index import read_features, reduce_kmeans

        print(f"[{name}] index")
        x = read_features(a.index)
        if not a.no_kmeans:
            x = reduce_kmeans(x)
        path = build(x, out / "index_knn.onnx")
        if verify:
            verify_index(path, x)

    if a.display_name:
        (out / "display.json").write_text(
            json.dumps({"name": a.display_name}, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print("  wrote", out / "display.json")
    print("done:", out)


if __name__ == "__main__":
    main()
