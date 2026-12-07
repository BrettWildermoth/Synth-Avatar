"""Build a TensorRT engine for LivePortrait warping+SPADE (no custom plugin).

TRT 11 is strongly typed: precision comes from the ONNX tensor types, so for fp16 we
convert the graph to fp16 first (IO kept fp32), optionally keeping GridSample in fp32.

  python build_engine.py --precision fp32|fp16 [--opset20]
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import onnx
import tensorrt as trt

HERE = Path(__file__).resolve().parent
CK = HERE / "checkpoints" / "liveportrait_onnx"


def to_opset20(m: onnx.ModelProto) -> onnx.ModelProto:
    """GridSample-16 is 4-D only in the spec; GridSample-20 is N-D ('bilinear' -> 'linear')."""
    for op in m.opset_import:
        if op.domain in ("", "ai.onnx"):
            op.version = 20
    for n in m.graph.node:
        if n.op_type == "GridSample":
            for a in n.attribute:
                if a.name == "mode" and a.s == b"bilinear":
                    a.s = b"linear"
    return m


def to_fp16(m: onnx.ModelProto) -> onnx.ModelProto:
    from onnxconverter_common import float16
    return float16.convert_float_to_float16(m, keep_io_types=True, op_block_list=["GridSample"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--precision", choices=["fp32", "fp16"], default="fp16")
    ap.add_argument("--opset20", action="store_true")
    a = ap.parse_args()

    m = onnx.load(str(CK / "warping_spade.onnx"))
    if a.opset20:
        m = to_opset20(m)
    if a.precision == "fp16":
        m = to_fp16(m)
    tag = f"{a.precision}{'_op20' if a.opset20 else ''}"
    onnx_path = CK / f"warping_spade_{tag}.onnx"
    onnx.save(m, str(onnx_path))

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    net = builder.create_network(0)  # strongly typed is the only mode in TRT 11
    parser = trt.OnnxParser(net, logger)
    if not parser.parse_from_file(str(onnx_path)):
        for i in range(parser.num_errors):
            print("PARSE ERROR:", parser.get_error(i))
        raise SystemExit(1)
    for i in range(net.num_inputs):
        t = net.get_input(i); print("in ", t.name, t.shape, t.dtype)
    for i in range(net.num_outputs):
        t = net.get_output(i); print("out", t.name, t.shape, t.dtype)

    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 3 << 30)  # 3 GB, laptop has 8
    t0 = time.perf_counter()
    blob = builder.build_serialized_network(net, cfg)
    if blob is None:
        raise SystemExit("engine build failed")
    out = CK / f"warping_spade_{tag}.trt"
    out.write_bytes(bytes(blob))
    print(f"built {out.name} in {time.perf_counter() - t0:.0f} s, {out.stat().st_size / 2**20:.0f} MiB")


if __name__ == "__main__":
    main()
