"""hubert_base.pt -> hubert.onnx (input `wav16k` [1, samples], output `feats` [1, frames, 768]).

fairseq is not required. If torchaudio is installed, the output is also compared with
torchaudio's HuBERT implementation as an extra check.
"""

from pathlib import Path

import numpy as np
import torch

from _common import export_onnx, load_checkpoint
from hubert_model import load_from_fairseq_state


def _torchaudio_reference(sd):
    """Return torchaudio's HuBERT Base loaded with the same weights, or None if unavailable."""
    try:
        from torchaudio.models import hubert_base
        from torchaudio.models.wav2vec2.utils.import_fairseq import _convert_state_dict
    except Exception:  # torchaudio missing, or its private helper moved
        return None
    ref = hubert_base()
    ref.load_state_dict(_convert_state_dict({k: v.float() for k, v in sd.items()}), strict=False)
    return ref.eval()


def convert_hubert(src, out_path):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cpt = load_checkpoint(src, fairseq=True)
    sd = cpt["model"]
    model = load_from_fairseq_state(sd).eval()

    torch.manual_seed(0)
    wav = torch.randn(1, 16000) * 0.1
    ref = _torchaudio_reference(sd)
    if ref is not None:
        with torch.no_grad():
            mine = model(wav)
            layers, _ = ref.extract_features(wav, num_layers=12)
        diff = (mine - layers[-1]).abs().max().item()
        print(f"  check against torchaudio: max abs diff {diff:.3e}")
        if diff > 1e-3:
            raise SystemExit("HuBERT output does not match torchaudio; aborting")
    else:
        print("  torchaudio not available; skipping the reference check")

    export_onnx(
        model,
        (wav,),
        out_path,
        input_names=["wav16k"],
        output_names=["feats"],
        dynamic_axes={"wav16k": {1: "samples"}, "feats": {1: "frames"}},
    )

    import onnxruntime as ort

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    for n in (8000, 16000, 24320):
        w = torch.randn(1, n) * 0.1
        with torch.no_grad():
            a = model(w).numpy()
        b = sess.run(None, {"wav16k": w.numpy()})[0]
        print(f"  ONNX check samples={n}: frames={b.shape[1]} max abs diff {np.abs(a - b).max():.3e}")
    print("  wrote", out_path)
    return out_path
