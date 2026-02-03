#!/usr/bin/env python3
"""
Find which passes interact with fuse_transpose_matmul to trigger the bug.

The pass alone doesn't cause the bug, but it's required for the bug.
Something else must set up the conditions for the bug to manifest.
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

    # Get all passes
    all_passes = list(ct.PassPipeline.DEFAULT.passes)

    # Find index of fuse_transpose_matmul
    fuse_idx = None
    for i, p in enumerate(all_passes):
        if 'fuse_transpose_matmul' in p:
            fuse_idx = i
            print(f"fuse_transpose_matmul is pass #{i}")
            break

    if fuse_idx is None:
        print("fuse_transpose_matmul not found!")
        return

    # Test passes up to and including fuse_transpose_matmul
    print(f"\n{'='*70}")
    print(f"Testing: passes 0-{fuse_idx} (up to fuse_transpose_matmul)")
    print(f"{'='*70}")

    passes_through_fuse = all_passes[:fuse_idx+1]
    nan, ops, err = test_with_passes(traced, passes_through_fuse, test_input)
    print(f"Result: {nan} NaN, {ops} ops {'❌' if nan else '✅'}")

    # Now find what pass AFTER fuse_transpose_matmul triggers the bug
    print(f"\n{'='*70}")
    print(f"Testing: passes after fuse_transpose_matmul one by one")
    print(f"{'='*70}")

    base_passes = all_passes[:fuse_idx+1]  # Up to and including fuse

    for i in range(fuse_idx+1, min(fuse_idx+20, len(all_passes))):
        passes_to_test = all_passes[:i+1]
        nan, ops, err = test_with_passes(traced, passes_to_test, test_input)
        if err:
            print(f"  Pass {i} ({all_passes[i]}): ERROR")
        elif nan and nan > 0:
            print(f"  Pass {i} ({all_passes[i]}): {nan} NaN ❌ INTERACTION!")
        else:
            print(f"  Pass {i} ({all_passes[i]}): OK ✅")

    # Test: just fuse + each later pass individually
    print(f"\n{'='*70}")
    print(f"Testing: fuse_transpose_matmul + ONE other pass")
    print(f"{'='*70}")

    for i in range(fuse_idx+1, min(fuse_idx+20, len(all_passes))):
        passes_to_test = ['common::fuse_transpose_matmul', all_passes[i]]
        nan, ops, err = test_with_passes(traced, passes_to_test, test_input)
        if err:
            print(f"  fuse + {all_passes[i]}: ERROR")
        elif nan and nan > 0:
            print(f"  fuse + {all_passes[i]}: {nan} NaN ❌")
        else:
            print(f"  fuse + {all_passes[i]}: OK ✅")


if __name__ == "__main__":
    main()
