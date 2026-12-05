#!/usr/bin/env python3
"""Gate before any firmware work: can TensorFlow Lite Micro run this .tflite on the ESP32?

Checks
  1. every builtin op is in the TFLM op list below (fails otherwise)
  2. the model is fully integer: no float32 activations between ops (warns; floats run, but slowly and need more RAM)
  3. input/output dtype, shape, scale, zero-point (needed by the firmware pre/post-processing)
  4. size budget: flatbuffer size vs flash, and a lower bound of the tensor arena vs ESP32 DRAM

Exit code: 0 = OK for TFLM, 1 = unsupported op(s), 2 = could not load the model.

Usage: python ai/pico/inspect_ops.py model.tflite [--json report.json] [--resolver firmware/esp32/main/ops.inc]

--resolver writes the exact MicroMutableOpResolver registration lines for the firmware (B-06).

The TFLM list is from tflite-micro's micro_mutable_op_resolver.h. Re-check it against the esp-tflite-micro
version pinned in firmware/esp32 once ESP-IDF is installed (see firmware/esp32/README.md).
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

# Builtin ops with a TFLM kernel (MicroMutableOpResolver::Add<Op>), tflite-micro main, 2024–2025.
TFLM_OPS = {
    "ABS", "ADD", "ADD_N", "ARG_MAX", "ARG_MIN", "ASSIGN_VARIABLE", "AVERAGE_POOL_2D", "BATCH_MATMUL",
    "BATCH_TO_SPACE_ND", "BROADCAST_ARGS", "BROADCAST_TO", "CALL_ONCE", "CAST", "CEIL", "CONCATENATION",
    "CONV_2D", "COS", "CUMSUM", "DEPTH_TO_SPACE", "DEPTHWISE_CONV_2D", "DEQUANTIZE", "DIV", "ELU",
    "EMBEDDING_LOOKUP", "EQUAL", "EXP", "EXPAND_DIMS", "FILL", "FLOOR", "FLOOR_DIV", "FLOOR_MOD",
    "FULLY_CONNECTED", "GATHER", "GATHER_ND", "GREATER", "GREATER_EQUAL", "HARD_SWISH", "IF",
    "L2_NORMALIZATION", "L2_POOL_2D", "LEAKY_RELU", "LESS", "LESS_EQUAL", "LOG", "LOG_SOFTMAX",
    "LOGICAL_AND", "LOGICAL_NOT", "LOGICAL_OR", "LOGISTIC", "MAX_POOL_2D", "MAXIMUM", "MEAN", "MINIMUM",
    "MIRROR_PAD", "MUL", "NEG", "NOT_EQUAL", "PACK", "PAD", "PADV2", "PRELU", "QUANTIZE", "READ_VARIABLE",
    "REDUCE_MAX", "RELU", "RELU6", "RESHAPE", "RESIZE_BILINEAR", "RESIZE_NEAREST_NEIGHBOR", "ROUND",
    "RSQRT", "SELECT_V2", "SHAPE", "SIN", "SLICE", "SOFTMAX", "SPACE_TO_BATCH_ND", "SPACE_TO_DEPTH",
    "SPLIT", "SPLIT_V", "SQRT", "SQUARE", "SQUARED_DIFFERENCE", "SQUEEZE", "STRIDED_SLICE", "SUB", "SUM",
    "SVDF", "TANH", "TRANSPOSE", "TRANSPOSE_CONV", "UNIDIRECTIONAL_SEQUENCE_LSTM", "UNPACK",
    "VAR_HANDLE", "WHILE", "ZEROS_LIKE",
}
# Name used by MicroMutableOpResolver::Add<Name>() when it differs from the CamelCase of the op.
RESOLVER_NAME = {"CONV_2D": "Conv2D", "DEPTHWISE_CONV_2D": "DepthwiseConv2D", "MAX_POOL_2D": "MaxPool2D",
                 "AVERAGE_POOL_2D": "AveragePool2D", "L2_POOL_2D": "L2Pool2D", "RESIZE_NEAREST_NEIGHBOR":
                 "ResizeNearestNeighbor", "BATCH_MATMUL": "BatchMatMul", "SELECT_V2": "SelectV2",
                 "SPLIT_V": "SplitV", "PADV2": "PadV2", "LOGISTIC": "Logistic", "HARD_SWISH": "HardSwish",
                 "TRANSPOSE_CONV": "TransposeConv", "BATCH_TO_SPACE_ND": "BatchToSpaceNd",
                 "SPACE_TO_BATCH_ND": "SpaceToBatchNd", "GATHER_ND": "GatherNd", "ADD_N": "AddN",
                 "ARG_MAX": "ArgMax", "ARG_MIN": "ArgMin", "FULLY_CONNECTED": "FullyConnected",
                 "REDUCE_MAX": "ReduceMax", "LOG_SOFTMAX": "LogSoftmax", "L2_NORMALIZATION": "L2Normalization",
                 "SQUARED_DIFFERENCE": "SquaredDifference", "RESIZE_BILINEAR": "ResizeBilinear",
                 "STRIDED_SLICE": "StridedSlice", "EXPAND_DIMS": "ExpandDims"}

ESP32_FLASH_APP_BUDGET = 1_500_000   # bytes we allow one model to take in the 4 MB flash (two models + app + LittleFS)
ESP32_ARENA_TARGET = 100 * 1024      # plan: tensor arena target
ESP32_ARENA_CEILING = 150 * 1024     # plan: practical ceiling (static DRAM)


def load_interpreter(path: str):
    """Load WITHOUT the default XNNPACK delegate: with it, groups of ops show up as a single 'DELEGATE' node
    and the real op list (what TFLM must run) is hidden."""
    errs = []
    for mod, attr in (("ai_edge_litert.interpreter", "Interpreter"), ("tensorflow.lite", "Interpreter"),
                      ("tflite_runtime.interpreter", "Interpreter")):
        try:
            m = __import__(mod, fromlist=[attr])
            cls = getattr(m, attr)
            ort = getattr(m, "OpResolverType", None) or getattr(getattr(m, "experimental", None), "OpResolverType", None)
            kw = {"experimental_op_resolver_type": ort.BUILTIN_WITHOUT_DEFAULT_DELEGATES} if ort else {}
            it = cls(model_path=path, **kw)
            it.allocate_tensors()
            return it
        except Exception as e:  # noqa: BLE001
            errs.append(f"{mod}: {e}")
    raise RuntimeError("cannot load model with any TFLite interpreter:\n  " + "\n  ".join(errs))


def camel(op: str) -> str:
    return RESOLVER_NAME.get(op) or "".join(p.capitalize() for p in op.lower().split("_"))


def analyse(path: str) -> dict:
    it = load_interpreter(path)
    ops = it._get_ops_details()  # noqa: SLF001 — public enough, used by TF's own analyzer
    tensors = {t["index"]: t for t in it.get_tensor_details()}
    counts = collections.Counter(o["op_name"] for o in ops)
    unsupported = sorted(op for op in counts if op not in TFLM_OPS)

    # float activations flowing between ops (constants/weights excluded: they have no producer... approximate by
    # looking at op outputs, which are always activations)
    float_outs = collections.Counter()
    for o in ops:
        for ti in o["outputs"]:
            if ti >= 0 and tensors[ti]["dtype"] == np.float32:
                float_outs[o["op_name"]] += 1

    # arena lower bound: the largest live set of a single op (its inputs that are activations + its outputs)
    produced = {ti for o in ops for ti in o["outputs"]}
    inp_idx = {d["index"] for d in it.get_input_details()}

    def nbytes(ti):
        t = tensors[ti]
        return int(np.prod(t["shape"])) * np.dtype(t["dtype"]).itemsize

    # Lifetime of every activation tensor (model input from step 0, outputs until the end); at each op, everything
    # alive is summed. This counts skip connections (tensors kept for a later Concat/Add). TFLM's greedy planner
    # needs at least this much (plus alignment/fragmentation and ~2-4 KB of runtime structs).
    out_idx = {d["index"] for d in it.get_output_details()}
    first, last = {t: 0 for t in inp_idx}, {}
    for i, o in enumerate(ops):
        for t in o["outputs"]:
            if t >= 0:
                first.setdefault(t, i)
        for t in o["inputs"]:
            if t >= 0 and (t in produced or t in inp_idx):
                last[t] = i
    for t in out_idx:
        last[t] = len(ops) - 1
    peak, peak_op, peak_i = 0, None, -1
    for i, o in enumerate(ops):
        live = sum(nbytes(t) for t in first if first[t] <= i <= last.get(t, first[t]))
        if live > peak:
            peak, peak_op, peak_i = live, o["op_name"], i

    def io(d):
        return {"name": d["name"], "shape": [int(x) for x in d["shape"]], "dtype": np.dtype(d["dtype"]).name,
                "scale": float(d["quantization"][0]), "zero_point": int(d["quantization"][1])}

    size = Path(path).stat().st_size
    return {
        "model": str(path), "size_bytes": size, "n_ops": len(ops), "op_counts": dict(counts.most_common()),
        "unsupported_ops": unsupported, "float_activation_ops": dict(float_outs),
        "inputs": [io(d) for d in it.get_input_details()], "outputs": [io(d) for d in it.get_output_details()],
        "arena_lower_bound_bytes": peak, "arena_peak_op": f"{peak_op} (op #{peak_i})",
        "fits_flash_budget": size <= ESP32_FLASH_APP_BUDGET,
        "arena_vs_target": "ok" if peak <= ESP32_ARENA_TARGET else ("tight" if peak <= ESP32_ARENA_CEILING else "too big"),
        "resolver": [f"op_resolver.Add{camel(op)}();" for op in sorted(counts) if op in TFLM_OPS],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--json")
    ap.add_argument("--resolver", help="write MicroMutableOpResolver Add*() lines to this file")
    a = ap.parse_args(argv)
    try:
        r = analyse(a.model)
    except Exception as e:  # noqa: BLE001
        print(f"ERROR: {e}", file=sys.stderr)
        return 2

    print(f"model: {r['model']}  ({r['size_bytes'] / 1024:.1f} KB, {r['n_ops']} ops)")
    for d in r["inputs"]:
        print(f"  input  {d['shape']} {d['dtype']} scale={d['scale']:.6g} zp={d['zero_point']}")
    for d in r["outputs"]:
        print(f"  output {d['shape']} {d['dtype']} scale={d['scale']:.6g} zp={d['zero_point']}")
    print("ops:", ", ".join(f"{k}×{v}" for k, v in r["op_counts"].items()))
    print(f"arena lower bound: {r['arena_lower_bound_bytes'] / 1024:.1f} KB at {r['arena_peak_op']} → {r['arena_vs_target']}"
          f" (target {ESP32_ARENA_TARGET // 1024} KB, ceiling {ESP32_ARENA_CEILING // 1024} KB)")
    print(f"flash: {'ok' if r['fits_flash_budget'] else 'TOO BIG'} (budget {ESP32_FLASH_APP_BUDGET // 1024} KB per model)")
    if r["float_activation_ops"]:
        print("WARNING float32 activations (not fully integer):", r["float_activation_ops"])
    if a.json:
        Path(a.json).write_text(json.dumps(r, indent=2))
    if a.resolver:
        Path(a.resolver).write_text(f"// generated by ai/pico/inspect_ops.py from {Path(a.model).name}\n"
                                    f"// MicroMutableOpResolver<{len(r['resolver'])}> op_resolver;\n"
                                    + "\n".join(r["resolver"]) + "\n")
    if r["unsupported_ops"]:
        print("FAIL unsupported by TFLM:", ", ".join(r["unsupported_ops"]))
        return 1
    print("PASS all ops supported by TFLM")
    return 0


if __name__ == "__main__":
    sys.exit(main())
