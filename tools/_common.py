"""Shared helpers for the conversion tools: locating RVC WebUI and loading checkpoints."""

import hashlib
import os
import sys
import types
from pathlib import Path

ENV_RVC_WEBUI = "RVC_WEBUI_DIR"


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


def load_checkpoint(path, fairseq=False):
    """Load a PyTorch checkpoint with weights_only=True (no arbitrary code execution on unpickling).

    Only load files you trust. The sha256 is printed so it can be compared with the hash published
    by the source of the file.
    """
    import torch

    path = Path(path)
    print(f"  loading {path.name} (sha256 {sha256_of(path)})")
    if fairseq:
        _install_fairseq_stub()
    return torch.load(str(path), map_location="cpu", weights_only=True)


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
