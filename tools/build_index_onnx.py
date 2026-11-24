"""Feature matrix -> index_knn.onnx (feats (N,768) -> weighted mean of the top-k neighbours (N,768)).

Same retrieval as RVC inference: squared L2 distance, weights (1/distance)^2 normalised, k=8.
The matrix is embedded in the ONNX file as an fp16 constant; only the dot products are computed in
fp16, everything else in fp32.
"""

from pathlib import Path

import numpy as np

K = 8


def build(x32, out_path):
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    out_path = Path(out_path)
    n, d = x32.shape
    x16 = x32.astype(np.float16)
    xf = x16.astype(np.float32)
    xsq = (xf * xf).sum(1).astype(np.float32)  # (n,)

    inits = [
        numpy_helper.from_array(x16, "X16"),  # (n, d) fp16, used by Gemm and Gather
        numpy_helper.from_array(xsq, "Xsq"),
        numpy_helper.from_array(np.array([K], np.int64), "K"),
        numpy_helper.from_array(np.array([1], np.int64), "Axis1"),
        numpy_helper.from_array(np.array([2], np.int64), "Axis2"),
        numpy_helper.from_array(np.array(1e-12, np.float32), "Eps"),
        numpy_helper.from_array(np.array(-2.0, np.float32), "M2"),
    ]
    nodes = [
        helper.make_node("Cast", ["feats"], ["q16"], to=TensorProto.FLOAT16),
        helper.make_node("Gemm", ["q16", "X16"], ["qx16"], transB=1),  # (N, n), no transposed copy
        helper.make_node("Cast", ["qx16"], ["qx"], to=TensorProto.FLOAT),
        helper.make_node("Mul", ["feats", "feats"], ["qq2"]),
        helper.make_node("ReduceSum", ["qq2", "Axis1"], ["qsq"], keepdims=1),  # (N, 1)
        helper.make_node("Mul", ["qx", "M2"], ["m2qx"]),
        helper.make_node("Add", ["m2qx", "qsq"], ["t1"]),
        helper.make_node("Add", ["t1", "Xsq"], ["dist"]),  # (N, n) squared distance
        helper.make_node("TopK", ["dist", "K"], ["score", "ix"], axis=1, largest=0, sorted=1),
        helper.make_node("Max", ["score", "Eps"], ["score_c"]),
        helper.make_node("Reciprocal", ["score_c"], ["inv"]),
        helper.make_node("Mul", ["inv", "inv"], ["w"]),
        helper.make_node("ReduceSum", ["w", "Axis1"], ["wsum"], keepdims=1),
        helper.make_node("Div", ["w", "wsum"], ["wn"]),  # (N, K)
        helper.make_node("Gather", ["X16", "ix"], ["g16"], axis=0),  # (N, K, d)
        helper.make_node("Cast", ["g16"], ["g"], to=TensorProto.FLOAT),
        helper.make_node("Unsqueeze", ["wn", "Axis2"], ["wn3"]),
        helper.make_node("Mul", ["g", "wn3"], ["gw"]),
        helper.make_node("ReduceSum", ["gw", "Axis1"], ["retrieved"], keepdims=0),
    ]
    graph = helper.make_graph(
        nodes,
        "index_knn",
        [helper.make_tensor_value_info("feats", TensorProto.FLOAT, ["N", d])],
        [
            helper.make_tensor_value_info("retrieved", TensorProto.FLOAT, ["N", d]),
            helper.make_tensor_value_info("score", TensorProto.FLOAT, ["N", K]),
            helper.make_tensor_value_info("ix", TensorProto.INT64, ["N", K]),
        ],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(out_path))
    print(f"  wrote {out_path} ({out_path.stat().st_size / 1e6:.0f} MB, {n} vectors)")
    return out_path


def verify(onnx_path, x32):
    """Compare with an fp32 brute-force search on CPU."""
    import onnxruntime as ort

    x = x32.astype(np.float16).astype(np.float32)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    q = x[rng.choice(len(x), 64)] + rng.standard_normal((64, x.shape[1])).astype(np.float32) * 0.5
    retrieved, _score, ix = sess.run(None, {"feats": q})
    d = (q * q).sum(1, keepdims=True) - 2 * q @ x.T + (x * x).sum(1)[None]
    ref_ix = np.argsort(d, 1)[:, :K]
    ref_score = np.maximum(np.take_along_axis(d, ref_ix, 1), 1e-12)
    w = 1 / ref_score**2
    w /= w.sum(1, keepdims=True)
    ref = (x[ref_ix] * w[:, :, None]).sum(1)
    top1 = np.mean(ix[:, 0] == ref_ix[:, 0]) * 100
    overlap = np.mean([len(set(a) & set(b)) / K for a, b in zip(ix, ref_ix)]) * 100
    print(
        f"  check against fp32 brute force: top-1 match {top1:.0f}%, top-{K} overlap {overlap:.0f}%, "
        f"max abs diff of the weighted mean {np.abs(retrieved - ref).max():.4f}"
    )
