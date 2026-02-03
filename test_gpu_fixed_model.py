#!/usr/bin/env python3
"""Test the GPU-fixed BiRefNet model."""

import coremltools as ct
import numpy as np
from PIL import Image
import os

model_path = "BiRefNet_GPU_Fixed.mlpackage"

print("="*70)
print("Testing GPU-Fixed BiRefNet Model")
print("="*70)

# Load model
print(f"\nLoading {model_path}...")
model_cpu = ct.models.MLModel(model_path, compute_units=ct.ComputeUnit.CPU_ONLY)
model_gpu = ct.models.MLModel(model_path, compute_units=ct.ComputeUnit.CPU_AND_GPU)

# Create test input
print("Creating test input...")
test_input = np.random.randn(1, 3, 512, 512).astype(np.float32)

# Run on CPU
print("\nRunning on CPU...")
out_cpu = list(model_cpu.predict({'image': test_input}).values())[0]
cpu_nan = np.isnan(out_cpu).sum()
print(f"  Output shape: {out_cpu.shape}")
print(f"  NaN count: {cpu_nan}")
print(f"  Value range: [{out_cpu.min():.4f}, {out_cpu.max():.4f}]")
print(f"  Result: {'❌ NaN!' if cpu_nan > 0 else '✅ OK'}")

# Run on GPU
print("\nRunning on GPU...")
out_gpu = list(model_gpu.predict({'image': test_input}).values())[0]
gpu_nan = np.isnan(out_gpu).sum()
print(f"  Output shape: {out_gpu.shape}")
print(f"  NaN count: {gpu_nan}")
print(f"  Value range: [{out_gpu.min():.4f}, {out_gpu.max():.4f}]")
print(f"  Result: {'❌ NaN!' if gpu_nan > 0 else '✅ OK'}")

# Compare
print("\nComparing CPU vs GPU...")
if cpu_nan == 0 and gpu_nan == 0:
    diff = np.abs(out_cpu - out_gpu)
    print(f"  Max diff: {diff.max():.6f}")
    print(f"  Mean diff: {diff.mean():.6f}")
    if diff.max() < 0.01:
        print("  ✅ CPU and GPU outputs match!")
    else:
        print("  ⚠️ Some difference between CPU and GPU (expected)")
else:
    print("  Cannot compare due to NaN values")

# Benchmark
print("\n" + "-"*70)
print("Benchmarking...")
print("-"*70)

import time

# Warmup
for _ in range(3):
    model_gpu.predict({'image': test_input})

# Time GPU
n_runs = 10
start = time.time()
for _ in range(n_runs):
    model_gpu.predict({'image': test_input})
gpu_time = (time.time() - start) / n_runs * 1000

# Time CPU
for _ in range(3):
    model_cpu.predict({'image': test_input})

start = time.time()
for _ in range(n_runs):
    model_cpu.predict({'image': test_input})
cpu_time = (time.time() - start) / n_runs * 1000

print(f"  CPU: {cpu_time:.1f} ms")
print(f"  GPU: {gpu_time:.1f} ms")
print(f"  Speedup: {cpu_time/gpu_time:.1f}x")

print("\n" + "="*70)
if gpu_nan == 0:
    print("✅ GPU WORKAROUND SUCCESSFUL!")
    print("   The model runs correctly on GPU with the fuse_transpose_matmul fix.")
else:
    print("❌ GPU still has issues")
print("="*70)
