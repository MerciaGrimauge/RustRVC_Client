r"""Create the shared base models: models/base/hubert.onnx, rmvpe.onnx and their fp16 variants.

Example:
  python make_base.py --hubert path/to/hubert_base.pt --rmvpe path/to/rmvpe.pt \
      --out ../models/base --rvc-webui path/to/Retrieval-based-Voice-Conversion-WebUI

hubert_base.pt and rmvpe.pt are the files distributed for RVC WebUI. Only load files you trust.
RVC WebUI is needed for rmvpe (it can also be given with the environment variable RVC_WEBUI_DIR).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # also works with python -I / -P

from _common import add_rvc_webui_to_path  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hubert", type=Path, help="hubert_base.pt")
    ap.add_argument("--rmvpe", type=Path, help="rmvpe.pt")
    ap.add_argument("--out", type=Path, required=True, help="output folder (models/base)")
    ap.add_argument("--rvc-webui", help="RVC WebUI folder (default: environment variable RVC_WEBUI_DIR)")
    ap.add_argument("--no-fp16", action="store_true", help="do not write the *.fp16.onnx variants")
    a = ap.parse_args()
    if not a.hubert and not a.rmvpe:
        ap.error("give --hubert and/or --rmvpe")

    if a.hubert:
        from convert_hubert import convert_hubert

        print("[hubert]")
        path = convert_hubert(a.hubert, a.out / "hubert.onnx")
        if not a.no_fp16:
            from make_fp16 import make_fp16

            make_fp16("hubert", path, a.out / "hubert.fp16.onnx")

    if a.rmvpe:
        add_rvc_webui_to_path(a.rvc_webui)
        from convert_rmvpe import convert_rmvpe

        print("[rmvpe]")
        path = convert_rmvpe(a.rmvpe, a.out / "rmvpe.onnx")
        if not a.no_fp16:
            from make_fp16 import make_fp16

            make_fp16("rmvpe", path, a.out / "rmvpe.fp16.onnx")


if __name__ == "__main__":
    main()
