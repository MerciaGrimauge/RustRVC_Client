"""Streaming synthesizer synth_stream.onnx: the whole window goes in, only the last L frames come out.

- The output length L and the decoder left context C are given as shapes, not values
  (length of len_marker = L, length of ctx_marker = C). With fixed dimensions in ONNX Runtime all
  slicing positions are known in advance, so the graph can be captured as a CUDA Graph.
- No random numbers are generated inside the graph; they are inputs
  (rnd: flow latent noise, noise: harmonic source noise, phase0: initial sine phase in cycles).

Inputs:  phone (1,T,768) f32, pitch (1,T) i64, pitchf (1,T) f32, sid (1) i64, rnd (1,192,T) f32,
         noise (1,NS,1) f32 with NS=(C+L)*upp, phase0 (1,1,1) f32, len_marker (L) f32, ctx_marker (C) f32
Output:  audio (1,1,L*upp)

Parts of this file are adapted from RVC WebUI (Copyright (c) 2023 liujing04, 源文雨, Ftps; MIT License,
see THIRD_PARTY_NOTICES.md): SineGenExt follows the computation of SineGen, and SynthStream.forward
follows the inference path of the synthesizer.
Requires RVC WebUI on sys.path (the synthesizer comes from infer.lib.infer_pack.models_onnx).
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from _common import export_onnx, int_safe_clamp

FLOW_CTX = 24  # extra left frames given to the flow before the decoded range
NAMES = ["phone", "pitch", "pitchf", "sid", "rnd", "noise", "phase0", "len_marker", "ctx_marker"]


class SineGenExt(nn.Module):
    """Same computation as RVC's SineGen, but the initial phase and the noise come from outside
    (set _phase0 and _noise before forward)."""

    def __init__(self, src):
        super().__init__()
        self.sine_amp, self.noise_std = src.sine_amp, src.noise_std
        self.dim, self.sampling_rate, self.voiced_threshold = src.dim, src.sampling_rate, src.voiced_threshold
        self._phase0 = None
        self._noise = None

    def forward(self, f0, upp):
        f0 = f0.unsqueeze(-1)
        a = torch.arange(1, upp + 1, dtype=f0.dtype, device=f0.device)
        rad = f0 / self.sampling_rate * a
        rad2 = torch.fmod(rad[:, :-1, -1:] + 0.5, 1.0) - 0.5
        rad_acc = rad2.cumsum(dim=1).fmod(1.0)
        rad = rad + F.pad(rad_acc, (0, 0, 1, 0), mode="constant")
        rad = rad.reshape(f0.shape[0], -1, 1)
        rad = rad + self._phase0  # initial phase supplied by the caller
        sines = torch.sin(2 * np.pi * rad) * self.sine_amp
        uv = (f0 > self.voiced_threshold).float()
        uv = F.interpolate(uv.transpose(2, 1), scale_factor=float(upp), mode="nearest").transpose(2, 1)
        noise_amp = uv * self.noise_std + (1 - uv) * self.sine_amp / 3
        noise = noise_amp * self._noise
        return sines * uv + noise, uv, noise


class SynthStream(nn.Module):
    def __init__(self, net, upp):
        super().__init__()
        self.net = net
        self.upp = upp
        self.gen = SineGenExt(net.dec.m_source.l_sin_gen)
        net.dec.m_source.l_sin_gen = self.gen

    def forward(self, phone, pitch, pitchf, sid, rnd, noise, phase0, len_marker, ctx_marker):
        net = self.net
        t = phone.shape[1]
        length = len_marker.shape[0]
        ctx = ctx_marker.shape[0]
        lengths = torch.ones(1, dtype=torch.long) * t
        g = net.emb_g(sid).unsqueeze(-1)
        m_p, logs_p, x_mask = net.enc_p(phone, pitch, lengths)
        start = t - length - ctx
        if isinstance(start, int):
            flow_head = max(start - FLOW_CTX, 0)
        else:
            flow_head = torch.clamp(start - FLOW_CTX, min=0)
        m_p = m_p[:, :, flow_head:]
        logs_p = logs_p[:, :, flow_head:]
        x_mask = x_mask[:, :, flow_head:]
        z_p = (m_p + torch.exp(logs_p) * rnd[:, :, flow_head:]) * x_mask
        z = net.flow(z_p, x_mask, g=g, reverse=True)
        d0 = start - flow_head
        z = z[:, :, d0 : d0 + ctx + length]
        f = pitchf[:, start : start + ctx + length]
        self.gen._phase0 = phase0
        self.gen._noise = noise
        o = net.dec(z, f, g=g)
        return o[:, :, ctx * self.upp :]


def _inputs(T, L, C, upp, seed=0):
    g = torch.Generator().manual_seed(seed)
    phone = torch.randn(1, T, 768, generator=g)
    pitch = torch.randint(5, 255, (1, T), generator=g)
    pitchf = pitch.float() * 2.0
    rnd = torch.randn(1, 192, T, generator=g) * 0.66666
    noise = torch.randn(1, (C + L) * upp, 1, generator=g)
    phase0 = torch.rand(1, 1, 1, generator=g)
    return (phone, pitch, pitchf, torch.tensor([0]), rnd, noise, phase0, torch.zeros(L), torch.zeros(C))


def export_stream(net, config, out_path, verify=True):
    """Write synth_stream.onnx. `net` is the synthesizer from convert_voice.load_voice.

    Note: this replaces the sine generator inside `net`, so export synth.onnx before calling this.
    """
    out_path = Path(out_path)
    upp = int(np.prod(config[12]))
    model = SynthStream(net, upp).eval()
    with torch.no_grad():
        export_onnx(
            model,
            _inputs(60, 4, 8, upp),
            out_path,
            input_names=NAMES,
            output_names=["audio"],
            dynamic_axes={
                "phone": {1: "T"},
                "pitch": {1: "T"},
                "pitchf": {1: "T"},
                "rnd": {2: "T"},
                "noise": {1: "NS"},
                "len_marker": {0: "L"},
                "ctx_marker": {0: "C"},
                "audio": {2: "OUT"},
            },
        )
    if verify:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
        for T, L, C in ((60, 4, 8), (54, 4, 8), (100, 12, 4), (70, 3, 1)):
            x = _inputs(T, L, C, upp, seed=T + L)
            with torch.no_grad(), int_safe_clamp():
                a = model(*x).numpy()
            b = sess.run(None, {n: t.numpy() for n, t in zip(NAMES, x)})[0]
            print(f"  ONNX check T={T} L={L} C={C}: output {b.shape} max abs diff {np.abs(a - b).max():.2e}")
    print("  wrote", out_path)
    return out_path
