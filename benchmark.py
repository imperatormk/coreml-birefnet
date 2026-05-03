"""
Benchmark BiRefNet CoreML model end-to-end on this machine.

Runs N predictions and reports min/median/p95 latency.
Usage:
    python benchmark.py BiRefNet_ios16_fp16.mlpackage --runs 30 --units cpuAndGPU
"""

import argparse
import statistics
import sys
import time

import coremltools as ct
import numpy as np


UNIT_MAP = {
    "all":         ct.ComputeUnit.ALL,
    "cpuOnly":     ct.ComputeUnit.CPU_ONLY,
    "cpuAndGPU":   ct.ComputeUnit.CPU_AND_GPU,
    "cpuAndNE":    ct.ComputeUnit.CPU_AND_NE,
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", help="Path to .mlpackage")
    p.add_argument("--size", type=int, default=1024)
    p.add_argument("--runs", type=int, default=20)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--units", choices=UNIT_MAP.keys(), default="cpuAndGPU")
    args = p.parse_args()

    print(f"Loading {args.model} (units={args.units})...")
    t0 = time.perf_counter()
    mlmodel = ct.models.MLModel(args.model, compute_units=UNIT_MAP[args.units])
    print(f"  loaded in {time.perf_counter() - t0:.2f}s")

    spec = mlmodel.get_spec()
    input_name = spec.description.input[0].name
    output_name = spec.description.output[0].name
    print(f"  input:  {input_name}")
    print(f"  output: {output_name}")

    # Match the input shape the model was traced with.
    img = np.random.randn(1, 3, args.size, args.size).astype(np.float32)
    feed = {input_name: img}

    print(f"Warmup ({args.warmup} runs)...")
    for _ in range(args.warmup):
        mlmodel.predict(feed)

    print(f"Benchmark ({args.runs} runs at {args.size}x{args.size})...")
    times = []
    for i in range(args.runs):
        t = time.perf_counter()
        out = mlmodel.predict(feed)
        dt = (time.perf_counter() - t) * 1000
        times.append(dt)
        print(f"  run {i+1:2d}: {dt:7.1f} ms")

    times.sort()
    print()
    print(f"Results ({args.units}, {args.size}x{args.size}, {args.runs} runs):")
    print(f"  min:    {times[0]:7.1f} ms")
    print(f"  median: {statistics.median(times):7.1f} ms")
    print(f"  p95:    {times[int(len(times) * 0.95)]:7.1f} ms")
    print(f"  max:    {times[-1]:7.1f} ms")
    print(f"  mean:   {statistics.mean(times):7.1f} ms")

    # Verify output shape sanity
    arr = out[output_name]
    print(f"\nOutput {output_name}: shape={arr.shape}, dtype={arr.dtype}, "
          f"min={arr.min():.3f}, max={arr.max():.3f}, has_nan={np.isnan(arr).any()}")


if __name__ == "__main__":
    main()
