#!/usr/bin/env python3
"""
================================================================================
CoreML GPU Bug - ROOT CAUSE IDENTIFIED
================================================================================

BUG: NaN values when running attention with bias on GPU (macOS Tahoe)

ROOT CAUSE:
    The CoreML optimization pass `common::fuse_transpose_matmul` triggers
    a GPU bug when the fused matmul (with transpose_y=True) is followed
    by add + softmax.

TRIGGER CONDITIONS:
    1. Attention pattern: Q @ K.T + bias -> softmax -> @ V
    2. `fuse_transpose_matmul` pass converts separate transpose+matmul to
       matmul with transpose_y=True flag
    3. This fused matmul, followed by add + softmax, causes NaN on GPU
    4. Batch size above threshold (e.g., >= 3 for seq=144, dim=192)

EVIDENCE:
    - Without optimization passes: ✅ GPU works (80 ops)
    - With passes 0-49: ✅ GPU works (78 ops)
    - With passes 0-52 (adding fuse_transpose_matmul): ❌ GPU NaN (80 ops)

    The pass changes:
        transpose(K, perm=[0,1,3,2]) -> matmul(Q, K_T)
    To:
        matmul(Q, K, transpose_y=True)

    This single-op change triggers the GPU NaN bug.

WORKAROUND:
    1. Use CPU_ONLY compute unit (slowest but always works)
    2. Skip the `fuse_transpose_matmul` pass during conversion:

       pipeline = ct.PassPipeline.DEFAULT
       pipeline.remove_passes(['common::fuse_transpose_matmul'])
       mlmodel = ct.convert(..., pass_pipeline=pipeline)

AFFECTED:
    - macOS Tahoe (26.x)
    - Models with attention + bias: Swin, BiRefNet, any ViT with relative pos
    - CoreMLTools 8.x (tested on 8.3.0)

================================================================================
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
    """Minimal attention that triggers the bug."""
    def __init__(self, dim=192, num_heads=6, seq_len=144):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, 3 * dim)
        self.attn_bias = nn.Parameter(torch.randn(1, num_heads, seq_len, seq_len) * 0.1)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q * self.scale) @ k.transpose(-2, -1)
        attn = attn + self.attn_bias
        attn = F.softmax(attn, dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return out


def test_conversion(traced, test_input, pass_pipeline, name):
    """Test model with given pass pipeline."""
    batch, seq, dim = test_input.shape

    try:
        mlmodel = ct.convert(
            traced,
            inputs=[ct.TensorType(name='x', shape=(batch, seq, dim))],
            minimum_deployment_target=ct.target.iOS16,
            compute_precision=ct.precision.FLOAT32,
            pass_pipeline=pass_pipeline,
        )
    except Exception as e:
        return None, None, str(e)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, 'model.mlpackage')
        mlmodel.save(path)

        model_cpu = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_ONLY)
        model_gpu = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_AND_GPU)

        out_cpu = list(model_cpu.predict({'x': test_input}).values())[0]
        out_gpu = list(model_gpu.predict({'x': test_input}).values())[0]

        cpu_nan = np.isnan(out_cpu).sum()
        gpu_nan = np.isnan(out_gpu).sum()

        num_ops = len(list(mlmodel._mil_program.functions['main'].operations))

        return cpu_nan, gpu_nan, num_ops


def main():
    print("="*70)
    print("CoreML GPU Bug - Root Cause Verification")
    print("="*70)
    print(f"macOS: {platform.mac_ver()[0]}")
    print(f"CoreMLTools: {ct.__version__}")
    print(f"PyTorch: {torch.__version__}")

    batch, seq, dim, heads = 4, 144, 192, 6

    model = MinimalBuggyAttention(dim, heads, seq)
    model.eval()

    x = torch.randn(batch, seq, dim)
    with torch.no_grad():
        traced = torch.jit.trace(model, x)

    test_input = np.random.randn(batch, seq, dim).astype(np.float32)

    # Test 1: Default pipeline (bug present)
    print("\n" + "-"*70)
    print("Test 1: Default pipeline (all passes)")
    print("-"*70)

    pipeline_default = ct.PassPipeline.DEFAULT
    cpu_nan, gpu_nan, num_ops = test_conversion(traced, test_input, pipeline_default, "default")
    print(f"  Ops: {num_ops}, CPU NaN: {cpu_nan}, GPU NaN: {gpu_nan}")
    print(f"  Result: {'❌ BUG PRESENT' if gpu_nan > 0 else '✅ OK'}")

    # Test 2: Pipeline without fuse_transpose_matmul (workaround)
    print("\n" + "-"*70)
    print("Test 2: Pipeline WITHOUT fuse_transpose_matmul (WORKAROUND)")
    print("-"*70)

    pipeline_fixed = ct.PassPipeline.DEFAULT
    pipeline_fixed.remove_passes(['common::fuse_transpose_matmul'])
    cpu_nan, gpu_nan, num_ops = test_conversion(traced, test_input, pipeline_fixed, "fixed")
    print(f"  Ops: {num_ops}, CPU NaN: {cpu_nan}, GPU NaN: {gpu_nan}")
    print(f"  Result: {'❌ BUG PRESENT' if gpu_nan > 0 else '✅ WORKAROUND WORKS'}")

    # Test 3: Empty pipeline (no passes)
    print("\n" + "-"*70)
    print("Test 3: Empty pipeline (no optimization passes)")
    print("-"*70)

    pipeline_empty = ct.PassPipeline.EMPTY
    cpu_nan, gpu_nan, num_ops = test_conversion(traced, test_input, pipeline_empty, "empty")
    print(f"  Ops: {num_ops}, CPU NaN: {cpu_nan}, GPU NaN: {gpu_nan}")
    print(f"  Result: {'❌ BUG PRESENT' if gpu_nan > 0 else '✅ OK'}")

    # Test 4: Only the culprit pass
    print("\n" + "-"*70)
    print("Test 4: ONLY fuse_transpose_matmul pass (isolate culprit)")
    print("-"*70)

    pipeline_culprit = ct.PassPipeline.EMPTY
    pipeline_culprit.append_pass('common::fuse_transpose_matmul')
    cpu_nan, gpu_nan, num_ops = test_conversion(traced, test_input, pipeline_culprit, "culprit only")
    print(f"  Ops: {num_ops}, CPU NaN: {cpu_nan}, GPU NaN: {gpu_nan}")
    print(f"  Result: {'❌ CULPRIT CONFIRMED - pass alone triggers bug' if gpu_nan > 0 else '✅ OK'}")

    print("\n" + "="*70)
    print("CONCLUSION")
    print("="*70)
    print("""
ROOT CAUSE: `common::fuse_transpose_matmul` optimization pass

This CoreML pass fuses transpose + matmul into matmul(transpose_y=True).
The fused operation triggers a GPU bug when followed by add + softmax
in the attention pattern.

WORKAROUND CODE:
    pipeline = ct.PassPipeline.DEFAULT
    pipeline.remove_passes(['common::fuse_transpose_matmul'])
    mlmodel = ct.convert(model, ..., pass_pipeline=pipeline)

This allows GPU acceleration while avoiding the buggy kernel path.
""")


if __name__ == "__main__":
    main()
