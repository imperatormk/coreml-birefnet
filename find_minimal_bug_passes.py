#!/usr/bin/env python3
"""
Find the MINIMAL set of passes needed to trigger the bug.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import coremltools as ct
import numpy as np
import tempfile
import os


class MinimalBuggyAttention(nn.Module):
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


def test_with_passes(traced, passes, test_input):
    batch, seq, dim = test_input.shape

    pipeline = ct.PassPipeline.EMPTY
    for p in passes:
        try:
            pipeline.append_pass(p)
        except:
            pass

    try:
        mlmodel = ct.convert(
            traced,
            inputs=[ct.TensorType(name='x', shape=(batch, seq, dim))],
            minimum_deployment_target=ct.target.iOS16,
            compute_precision=ct.precision.FLOAT32,
            pass_pipeline=pipeline,
        )
    except Exception as e:
        return None, None, str(e)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, 'model.mlpackage')
        mlmodel.save(path)
        model_gpu = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_AND_GPU)
        out_gpu = list(model_gpu.predict({'x': test_input}).values())[0]
        gpu_nan = np.isnan(out_gpu).sum()
        num_ops = len(list(mlmodel._mil_program.functions['main'].operations))
        return gpu_nan, num_ops, None


def main():
    batch, seq, dim, heads = 4, 144, 192, 6

    model = MinimalBuggyAttention(dim, heads, seq)
    model.eval()

    x = torch.randn(batch, seq, dim)
    with torch.no_grad():
        traced = torch.jit.trace(model, x)

    test_input = np.random.randn(batch, seq, dim).astype(np.float32)

    # Get all passes up to and including fuse_transpose_matmul
    all_passes = list(ct.PassPipeline.DEFAULT.passes)
    fuse_idx = next(i for i, p in enumerate(all_passes) if 'fuse_transpose_matmul' in p)

    print(f"fuse_transpose_matmul is pass #{fuse_idx}")
    print(f"\n{'='*70}")
    print(f"Finding minimal passes needed before fuse_transpose_matmul")
    print(f"{'='*70}")

    # First test: just fuse_transpose_matmul
    passes = ['common::fuse_transpose_matmul']
    nan, ops, err = test_with_passes(traced, passes, test_input)
    print(f"\nJust fuse_transpose_matmul: {nan} NaN, {ops} ops {'❌' if nan else '✅'}")

    # Test binary search to find minimal prefix needed
    # Start with passes 0-52 which we know triggers bug

    # Does the first half trigger without fuse?
    mid = fuse_idx // 2
    passes = all_passes[:mid+1] + ['common::fuse_transpose_matmul']
    nan, ops, err = test_with_passes(traced, passes, test_input)
    print(f"\nPasses 0-{mid} + fuse: {nan} NaN {'❌' if nan else '✅'}")

    # Binary search for minimum
    lo, hi = 0, fuse_idx
    while lo < hi:
        mid = (lo + hi) // 2
        passes = all_passes[:mid+1] + ['common::fuse_transpose_matmul']
        nan, ops, err = test_with_passes(traced, passes, test_input)
        if nan and nan > 0:
            hi = mid
        else:
            lo = mid + 1

    print(f"\n{'='*70}")
    print(f"Minimum prefix: passes 0-{lo}")
    print(f"{'='*70}")

    # Show which passes are needed
    print("\nMinimal pass set:")
    for i in range(lo+1):
        print(f"  {i}: {all_passes[i]}")

    # Verify
    passes = all_passes[:lo+1] + ['common::fuse_transpose_matmul']
    nan, ops, err = test_with_passes(traced, passes, test_input)
    print(f"\nVerification: passes 0-{lo} + fuse: {nan} NaN {'❌' if nan else '✅'}")

    # One less
    if lo > 0:
        passes = all_passes[:lo] + ['common::fuse_transpose_matmul']
        nan, ops, err = test_with_passes(traced, passes, test_input)
        print(f"Passes 0-{lo-1} + fuse: {nan} NaN {'❌' if nan else '✅'}")


if __name__ == "__main__":
    main()
