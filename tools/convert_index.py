"""Read the training feature vectors of a voice from an index file, as a float32 matrix (count, 768).

Supported inputs:
- faiss IndexFlatL2 files (.index starting with "IxF2"): read directly, faiss is not needed.
- other faiss indexes (for example IVF,Flat as written by RVC WebUI): read with the `faiss` package
  if it is installed (`pip install faiss-cpu`).
- .npy files with a (count, 768) float array (for example the stacked training features).

Like RVC WebUI, a feature set with more than 200,000 vectors can be reduced to 10,000 cluster
centres with k-means before the index is built (see reduce_kmeans).
"""

import struct
from pathlib import Path

import numpy as np

KMEANS_THRESHOLD = 200_000
KMEANS_K = 10_000


def _read_flat_l2(path):
    with open(path, "rb") as f:
        if f.read(4) != b"IxF2":
            return None
        (d,) = struct.unpack("<i", f.read(4))
        (ntotal,) = struct.unpack("<q", f.read(8))
        f.read(16)  # two unused 64-bit fields
        struct.unpack("<?i", f.read(5))  # is_trained, metric_type
        (n_floats,) = struct.unpack("<q", f.read(8))
        if n_floats != d * ntotal:
            raise SystemExit(f"Unexpected IndexFlatL2 size: {n_floats} != {d} * {ntotal}")
        return np.fromfile(f, dtype="<f4", count=n_floats).reshape(ntotal, d)


def _read_with_faiss(path):
    try:
        import faiss
    except ImportError:
        raise SystemExit(
            f"{Path(path).name} is not an IndexFlatL2 file. Install faiss-cpu to read other index types, "
            "or pass the features as a .npy file."
        )
    index = faiss.read_index(str(path))
    try:
        ivf = faiss.extract_index_ivf(index)
        ivf.make_direct_map()
    except RuntimeError:
        pass  # not an IVF index
    return index.reconstruct_n(0, index.ntotal)


def read_features(path):
    path = Path(path)
    if path.suffix.lower() == ".npy":
        data = np.load(path, allow_pickle=False)
    else:
        data = _read_flat_l2(path)
        if data is None:
            data = _read_with_faiss(path)
    data = np.ascontiguousarray(data, dtype=np.float32)
    if data.ndim != 2 or data.shape[1] != 768:
        raise SystemExit(f"Expected a (count, 768) feature matrix, got {data.shape}")
    if not np.isfinite(data).all():
        raise SystemExit("The feature matrix contains NaN or infinite values")
    print(f"  index: {data.shape[0]} vectors of {data.shape[1]} dims")
    return data


def kmeans(x, k, iters=25, seed=0):
    """Plain Lloyd's k-means with PyTorch (uses CUDA if available). Returns (centres, empty_clusters)."""
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.from_numpy(x).to(device)
    g = torch.Generator(device=device).manual_seed(seed)
    c = x[torch.randperm(len(x), generator=g, device=device)[:k]].clone()
    xsq = (x * x).sum(1, keepdim=True)
    cnt = torch.zeros(k, device=device)
    for _ in range(iters):
        assign = torch.empty(len(x), dtype=torch.long, device=device)
        csq = (c * c).sum(1)
        for s in range(0, len(x), 16384):
            d = xsq[s : s + 16384] - 2 * x[s : s + 16384] @ c.T + csq[None]
            assign[s : s + 16384] = d.argmin(1)
        sums = torch.zeros_like(c).index_add_(0, assign, x)
        cnt = torch.bincount(assign, minlength=k).float()
        nz = cnt > 0
        c[nz] = sums[nz] / cnt[nz, None]  # empty clusters keep their previous centre
    return c.cpu().numpy().astype(np.float32), int((cnt == 0).sum())


def reduce_kmeans(x, threshold=KMEANS_THRESHOLD, k=KMEANS_K, iters=25):
    """Reduce to k centres only when there are more than `threshold` vectors (the RVC WebUI rule)."""
    if len(x) <= threshold:
        return x
    print(f"  k-means: {len(x)} vectors -> {k} centres ({iters} iterations)")
    c, empty = kmeans(x, k, iters)
    if empty:
        print(f"  k-means: {empty} empty clusters")
    return c
