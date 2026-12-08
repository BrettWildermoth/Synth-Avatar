"""Replace Kokoro's ONNX STFT node (no CUDA kernel in onnxruntime -> ~95 ms on CPU per call)
with an exact Conv-based DFT that runs on the GPU.

STFT here: signal [B, L] (or [B, L, 1]), hop 5, periodic Hann window 20, frame 20, onesided -> [B, F, 11, 2].
Replacement: Reshape [B, 1, L] -> Conv(W[22,1,20], stride 5) -> Reshape [B, 2, 11, F] -> Transpose [B, F, 11, 2]
with W = window * cos / -window * sin (ONNX STFT uses exp(-i 2 pi k n / N)).

  .venv/Scripts/python fix_stft.py [models/kokoro-v1.0.onnx] [models/kokoro-v1.0-nostft.onnx]
"""
from __future__ import annotations

import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper as nh


def patch(src: str, dst: str) -> None:
    m = onnx.load(src)
    g = m.graph
    inits = {i.name: nh.to_array(i) for i in g.initializer}
    idx = [i for i, n in enumerate(g.node) if n.op_type == "STFT"]
    assert len(idx) == 1, f"expected one STFT node, found {len(idx)}"
    i = idx[0]
    n = g.node[i]
    sig, step, win, flen = n.input
    hop, window, N = int(inits[step]), inits[win].astype(np.float32), int(inits[flen])
    onesided = next((a.i for a in n.attribute if a.name == "onesided"), 1)
    assert onesided == 1 and window.shape == (N,)
    K = N // 2 + 1
    k = np.arange(K)[:, None]
    t = np.arange(N)[None, :]
    ang = 2 * np.pi * k * t / N
    W = np.concatenate([window * np.cos(ang), -window * np.sin(ang)], 0).astype(np.float32)[:, None, :]  # [2K,1,N]

    p = n.name + "_dft"
    new_inits = [nh.from_array(W, p + "_W"), nh.from_array(np.array([0, 2, K, -1], np.int64), p + "_shape"),
                 nh.from_array(np.array([0, 1, -1], np.int64), p + "_xshape")]
    nodes = [
        helper.make_node("Reshape", [sig, p + "_xshape"], [p + "_x"], name=p + "_R0"),
        helper.make_node("Conv", [p + "_x", p + "_W"], [p + "_c"], strides=[hop], kernel_shape=[N], name=p + "_conv"),
        helper.make_node("Reshape", [p + "_c", p + "_shape"], [p + "_r"], name=p + "_reshape"),
        helper.make_node("Transpose", [p + "_r"], [n.output[0]], perm=[0, 3, 2, 1], name=p + "_T1"),
    ]
    del g.node[i]
    for j, nd in enumerate(nodes):
        g.node.insert(i + j, nd)
    g.initializer.extend(new_inits)
    onnx.checker.check_model(m)
    onnx.save(m, dst)
    print(f"patched {n.name}: hop {hop}, N {N}, K {K} -> {dst}")


if __name__ == "__main__":
    a = sys.argv[1:] + [None, None]
    patch(a[0] or "models/kokoro-v1.0.onnx", a[1] or "models/kokoro-v1.0-nostft.onnx")
