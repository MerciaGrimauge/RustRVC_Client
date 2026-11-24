"""Make an fp16 variant of an fp32 ONNX model, keeping fp32 inputs and outputs.

Steps:
  1. Apply ONNX Runtime's basic (hardware-independent) graph optimisations on CPU, such as constant
     folding. This folds the synthesizer's weight normalisation (ReduceL2 -> Div -> Mul) while the
     weights are still fp32.
  2. Convert with onnxruntime.transformers.float16 (keep_io_types=True). Numerically sensitive parts
     are kept in fp32, selected by node name.

Usage: python make_fp16.py {hubert|rmvpe|synth} <input.onnx> <output.onnx> [extra node-name pattern ...]
"""

import argparse
import tempfile
from pathlib import Path

# Node-name patterns kept in fp32, per model kind. A pattern matches when the node name starts with
# it (prefix match); "TOP" matches nodes without a module scope (for example "/Exp").
KEEP_FP32 = {
    # HuBERT: everything fp16 (the CUDA fp16 LayerNorm / Softmax kernels accumulate in fp32)
    "hubert": [],
    # RMVPE: the mel computation (reflect pad, STFT convolutions, magnitude, mel, log)
    "rmvpe": ["/mel/"],
    # Synthesizer: the harmonic source (phase accumulation, fmod, sin) and the top-level nodes
    # (exp of logs_p and the slicing of z_p)
    "synth": ["/dec/m_source/", "TOP"],
}


def _is_top(name):
    return name.startswith("/") and name.count("/") == 1


def _topo_sort(graph):
    """Reorder nodes so the Casts appended by the converter come before their users (no subgraphs)."""
    ready = {i.name for i in graph.input} | {t.name for t in graph.initializer} | {""}
    nodes = list(graph.node)
    out = []
    while nodes:
        rest = []
        for n in nodes:
            if all(i in ready for i in n.input):
                out.append(n)
                ready.update(n.output)
            else:
                rest.append(n)
        if len(rest) == len(nodes):
            raise RuntimeError(f"cannot sort nodes: {rest[0].name} {list(rest[0].input)}")
        nodes = rest
    del graph.node[:]
    graph.node.extend(out)


def _remove_roundtrip_casts(graph):
    """Replace fp32 -> fp16 -> fp32 Cast pairs (inserted at fp16/fp32 boundaries) with a direct cast,
    so fp32 values that only pass through an fp16 region are not rounded. For example, the
    synthesizer's pitchf must reach the fp32 sine source unrounded, or the phase drifts."""
    import onnx

    TF, TH = onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16
    producer = {n.output[0]: n for n in graph.node if n.op_type == "Cast"}

    def cast_to(n):
        return next(a.i for a in n.attribute if a.name == "to")

    n_fix = 0
    for n in graph.node:
        if n.op_type == "Cast" and cast_to(n) == TF and n.input[0] in producer:
            p = producer[n.input[0]]
            if cast_to(p) == TH:
                # One Cast straight from the original tensor to fp32 (also correct for bool / int sources)
                n.input[0] = p.input[0]
                n_fix += 1

    def used_names():
        return {x for m in graph.node for x in m.input} | {o.name for o in graph.output}

    used = used_names()
    changed = True
    while changed:
        keep = [m for m in graph.node if not (m.op_type == "Cast" and all(o not in used for o in m.output))]
        changed = len(keep) != len(graph.node)
        if changed:
            del graph.node[:]
            graph.node.extend(keep)
            used = used_names()
    return n_fix


def make_fp16(kind, src, dst, extra_patterns=()):
    import onnx
    import onnxruntime as ort
    from onnxruntime.transformers.float16 import DEFAULT_OP_BLOCK_LIST, convert_float_to_float16

    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        folded = Path(td) / "folded.onnx"
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        so.optimized_model_filepath = str(folded)
        ort.InferenceSession(str(src), so, providers=["CPUExecutionProvider"])
        print(f"  basic optimisation: {Path(src).stat().st_size / 1e6:.1f} MB -> {folded.stat().st_size / 1e6:.1f} MB")
        m = onnx.load(str(folded))

    patterns = KEEP_FP32[kind] + list(extra_patterns)
    block = []
    for n in m.graph.node:
        for p in patterns:
            if (p == "TOP" and _is_top(n.name)) or (p != "TOP" and n.name.startswith(p)):
                block.append(n.name)
                break
    print(f"  {len(block)} of {len(m.graph.node)} nodes kept in fp32 ({patterns})")
    m16 = convert_float_to_float16(
        m,
        keep_io_types=True,
        op_block_list=list(DEFAULT_OP_BLOCK_LIST),
        node_block_list=block,
    )
    print(f"  removed {_remove_roundtrip_casts(m16.graph)} round-trip casts")
    _topo_sort(m16.graph)
    onnx.save(m16, str(dst))
    onnx.checker.check_model(str(dst))
    print(f"  wrote {dst} ({dst.stat().st_size / 1e6:.1f} MB)")
    return dst


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=sorted(KEEP_FP32))
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("patterns", nargs="*", help="extra node-name patterns to keep in fp32")
    a = ap.parse_args()
    make_fp16(a.kind, a.src, a.dst, a.patterns)


if __name__ == "__main__":
    main()
