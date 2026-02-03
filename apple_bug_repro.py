#!/usr/bin/env python3
"""
CoreML GPU Bug - Minimal Reproduction
=====================================

BUG: CoreML produces NaN values on GPU when running transformer attention
with fused QKV projection on macOS Tahoe (26.x).

ENVIRONMENT:
- macOS Tahoe 26.2
- Apple Silicon (M1/M3)
- CoreMLTools 8.3.0
- PyTorch 2.5.0

RUN: pip install coremltools torch numpy && python apple_bug_repro.py

EXPECTED: GPU NaN count = 0
ACTUAL: GPU NaN count > 0 (typically ~350 out of 110592)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import coremltools as ct
import numpy as np
import tempfile
import os
import platform


class MinimalBuggyAttention(nn.Module):
    """Standard transformer attention - triggers GPU bug."""
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(192, 576)  # Fused QKV projection
        self.bias = nn.Parameter(torch.randn(1, 6, 144, 144) * 0.1)
        self.scale = 32 ** -0.5

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, 6, 32)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # Slice from same tensor

        attn = (q * self.scale) @ k.transpose(-2, -1)
        attn = attn + self.bias
        attn = F.softmax(attn, dim=-1)
        out = attn @ v
        return out


def test_gpu_bug():
    print("=" * 60)
    print("CoreML GPU Bug Reproduction")
    print("=" * 60)
    print(f"macOS: {platform.mac_ver()[0]}")
    print(f"Python: {platform.python_version()}")
    print(f"CoreMLTools: {ct.__version__}")
    print(f"PyTorch: {torch.__version__}")
    print()

    # Create and trace model
    model = MinimalBuggyAttention()
    model.eval()
    x = torch.randn(4, 144, 192)

    with torch.no_grad():
        traced = torch.jit.trace(model, x)

    # Convert to CoreML (default settings)
    print("Converting to CoreML...")
    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name='x', shape=(4, 144, 192))],
        compute_precision=ct.precision.FLOAT32,
    )

    # Test on CPU vs GPU
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, 'model.mlpackage')
        mlmodel.save(path)

        print("Loading model...")
        model_cpu = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_ONLY)
        model_gpu = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_AND_GPU)

        test_input = np.random.randn(4, 144, 192).astype(np.float32)

        print("Running inference...")
        out_cpu = list(model_cpu.predict({'x': test_input}).values())[0]
        out_gpu = list(model_gpu.predict({'x': test_input}).values())[0]

        cpu_nan = np.isnan(out_cpu).sum()
        gpu_nan = np.isnan(out_gpu).sum()

        print()
        print("Results:")
        print(f"  CPU NaN count: {cpu_nan} / {out_cpu.size}")
        print(f"  GPU NaN count: {gpu_nan} / {out_gpu.size}")
        print()

        if gpu_nan > 0:
            print("❌ BUG CONFIRMED: GPU produces NaN while CPU does not")
            print()
            print("Root cause: common::fuse_transpose_matmul optimization pass")
            print("Workaround: Remove the pass during conversion:")
            print()
            print("    pipeline = ct.PassPipeline.DEFAULT")
            print("    pipeline.remove_passes(['common::fuse_transpose_matmul'])")
            print("    mlmodel = ct.convert(..., pass_pipeline=pipeline)")
            return True
        else:
            print("✅ No bug detected on this system")
            return False


def test_workaround():
    """Verify the workaround fixes the bug."""
    print()
    print("=" * 60)
    print("Testing Workaround")
    print("=" * 60)

    model = MinimalBuggyAttention()
    model.eval()
    x = torch.randn(4, 144, 192)

    with torch.no_grad():
        traced = torch.jit.trace(model, x)

    # Convert WITH workaround
    pipeline = ct.PassPipeline.DEFAULT
    pipeline.remove_passes(['common::fuse_transpose_matmul'])

    print("Converting with workaround (removed fuse_transpose_matmul)...")
    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name='x', shape=(4, 144, 192))],
        compute_precision=ct.precision.FLOAT32,
        pass_pipeline=pipeline,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, 'model.mlpackage')
        mlmodel.save(path)

        model_gpu = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_AND_GPU)
        test_input = np.random.randn(4, 144, 192).astype(np.float32)
        out_gpu = list(model_gpu.predict({'x': test_input}).values())[0]
        gpu_nan = np.isnan(out_gpu).sum()

        print(f"  GPU NaN count: {gpu_nan} / {out_gpu.size}")
        print()

        if gpu_nan == 0:
            print("✅ WORKAROUND SUCCESSFUL: GPU works correctly")
        else:
            print("❌ Workaround did not fix the issue")


if __name__ == "__main__":
    bug_present = test_gpu_bug()
    if bug_present:
        test_workaround()
