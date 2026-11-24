"""rmvpe.pt -> rmvpe.onnx (input `wav16k` [1, samples], output `salience` [1, frames, 360]).

The mel-spectrogram is computed inside the graph with convolutions, so the model takes the raw
16 kHz waveform. Valid input lengths are samples = 160 * (32 * k - 1), which makes the frame count
(samples // 160 + 1) a multiple of 32.

Requires RVC WebUI (infer.lib.rmvpe) on sys.path; see _common.add_rvc_webui_to_path.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from _common import export_onnx, load_checkpoint

N_FFT, HOP = 1024, 160


class ConvMel(nn.Module):
    """torch.stft(center=True, reflect padding) + mel filterbank + log, written as convolutions."""

    def __init__(self, mel_basis: torch.Tensor):
        super().__init__()
        n = torch.arange(N_FFT, dtype=torch.float64)
        window = torch.hann_window(N_FFT, periodic=True, dtype=torch.float64)
        k = torch.arange(N_FFT // 2 + 1, dtype=torch.float64).unsqueeze(1)
        ang = 2 * np.pi * k * n / N_FFT
        self.register_buffer("cos_k", (torch.cos(ang) * window).float().unsqueeze(1))
        self.register_buffer("sin_k", (-torch.sin(ang) * window).float().unsqueeze(1))
        self.register_buffer("mel_basis", mel_basis.float())

    def forward(self, wav):  # (1, N)
        x = F.pad(wav.unsqueeze(1), (N_FFT // 2, N_FFT // 2), mode="reflect")
        re = F.conv1d(x, self.cos_k, stride=HOP)
        im = F.conv1d(x, self.sin_k, stride=HOP)
        mag = torch.sqrt(re * re + im * im)
        mel = torch.matmul(self.mel_basis, mag)
        return torch.log(torch.clamp(mel, min=1e-5))  # (1, 128, T)


class RmvpeOnnx(nn.Module):
    def __init__(self, e2e, mel_basis):
        super().__init__()
        self.mel = ConvMel(mel_basis)
        self.e2e = e2e

    def forward(self, wav16k):
        return self.e2e(self.mel(wav16k))  # (1, T, 360)


def convert_rmvpe(src, out_path):
    from infer.lib.rmvpe import E2E, MelSpectrogram  # RVC WebUI (MIT), supplied by the user

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sd = load_checkpoint(src)
    e2e = E2E(4, 1, (2, 2))
    e2e.load_state_dict(sd)
    e2e.eval()

    ref_mel = MelSpectrogram(False, 128, 16000, N_FFT, HOP, None, 30, 8000)
    model = RmvpeOnnx(e2e, ref_mel.mel_basis).eval()

    torch.manual_seed(0)
    wav = torch.randn(1, HOP * (32 * 4 - 1)) * 0.1
    with torch.no_grad():
        m_ref = ref_mel(wav, center=True)
        m_mine = model.mel(wav)
        print(f"  mel check: max abs diff {(m_ref - m_mine).abs().max():.3e}")
        h_ref = e2e(m_ref)
        h_mine = model(wav)
        print(f"  salience check: max abs diff {(h_ref - h_mine).abs().max():.3e}")

    export_onnx(
        model,
        (wav,),
        out_path,
        input_names=["wav16k"],
        output_names=["salience"],
        dynamic_axes={"wav16k": {1: "samples"}, "salience": {1: "frames"}},
    )

    import onnxruntime as ort

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    for k in (2, 4, 7):
        w = torch.randn(1, HOP * (32 * k - 1)) * 0.1
        with torch.no_grad():
            a = model(w).numpy()
        b = sess.run(None, {"wav16k": w.numpy()})[0]
        print(f"  ONNX check frames={b.shape[1]}: max abs diff {np.abs(a - b).max():.3e}")
    print("  wrote", out_path)
    return out_path
