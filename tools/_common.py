"""Shared helpers for the conversion tools: locating RVC WebUI and loading checkpoints."""

import builtins
import hashlib
import os
import re
import sys
import types
from contextlib import contextmanager
from pathlib import Path

ENV_RVC_WEBUI = "RVC_WEBUI_DIR"
MIN_TORCH = (2, 6)


def add_rvc_webui_to_path(rvc_webui_dir=None):
    """Make the `infer` package of an RVC WebUI checkout importable.

    The folder is taken from the argument, or from the environment variable RVC_WEBUI_DIR.
    It must be the top folder of the checkout (the one that contains `infer/`).
    """
    path = rvc_webui_dir or os.environ.get(ENV_RVC_WEBUI)
    if not path:
        raise SystemExit(
            "RVC WebUI folder not given. Pass --rvc-webui <folder> "
            f"or set the environment variable {ENV_RVC_WEBUI}."
        )
    root = Path(path).resolve()
    if not (root / "infer" / "lib" / "infer_pack" / "models_onnx.py").is_file():
        raise SystemExit(f"Not an RVC WebUI folder (infer/lib/infer_pack/models_onnx.py missing): {root}")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def sha256_of(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _install_fairseq_stub():
    """hubert_base.pt pickles a fairseq Dictionary object. Provide an inert placeholder class so
    the checkpoint can be read with weights_only=True without installing fairseq."""
    import torch

    class Dictionary:
        def __setstate__(self, state):
            self.__dict__.update(state if isinstance(state, dict) else {"state": state})

    for name in ["fairseq", "fairseq.data", "fairseq.data.dictionary"]:
        sys.modules.setdefault(name, types.ModuleType(name))
    Dictionary.__module__ = "fairseq.data.dictionary"
    Dictionary.__qualname__ = "Dictionary"
    sys.modules["fairseq.data.dictionary"].Dictionary = Dictionary
    torch.serialization.add_safe_globals([(Dictionary, "fairseq.data.dictionary.Dictionary")])


def torch_version_ok(version) -> bool:
    """True for PyTorch 2.6 or later (earlier versions have a known way around weights_only=True)."""
    m = re.match(r"(\d+)\.(\d+)", str(version))
    return bool(m) and (int(m[1]), int(m[2])) >= MIN_TORCH


def load_checkpoint(path, fairseq=False):
    """Load a PyTorch checkpoint with weights_only=True (no arbitrary code execution on unpickling).

    Only load files you trust. The sha256 is printed so it can be compared with the hash published
    by the source of the file. Stops without loading when PyTorch is older than 2.6.
    """
    import torch

    if not torch_version_ok(torch.__version__):
        raise SystemExit(
            f"PyTorch {MIN_TORCH[0]}.{MIN_TORCH[1]} or later is required to load checkpoints "
            f"(found {torch.__version__}). Earlier versions have a known way around weights_only=True."
        )
    path = Path(path)
    print(f"  loading {path.name} (sha256 {sha256_of(path)})")
    if fairseq:
        _install_fairseq_stub()
    return torch.load(str(path), map_location="cpu", weights_only=True)


@contextmanager
def int_safe_clamp():
    """Let torch.clamp accept a plain int while running a model eagerly (for the PyTorch / ONNX comparisons).

    RVC WebUI's attentions_onnx.py calls torch.clamp on a length that is a tensor while exporting
    but a plain int when the model runs eagerly, which torch.clamp rejects. Ints are clamped with
    min/max; every other call goes to the original torch.clamp. Restored on exit.
    """
    import torch

    original = torch.clamp

    def clamp(input, min=None, max=None, **kwargs):
        if isinstance(input, int) and not isinstance(input, bool) and not kwargs:
            value = input
            if min is not None:
                value = builtins.max(value, min)
            if max is not None:
                value = builtins.min(value, max)
            return value
        return original(input, min, max, **kwargs)

    torch.clamp = clamp
    try:
        yield
    finally:
        torch.clamp = original


def export_onnx(model, args, path, input_names, output_names, dynamic_axes):
    """Export with the TorchScript-based exporter (opset 18)."""
    import torch

    torch.onnx.export(
        model,
        args,
        str(path),
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=18,
        do_constant_folding=True,
        dynamo=False,
    )
