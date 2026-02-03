#!/usr/bin/env python3
"""
Bisect CoreML optimization passes to find which one introduces the GPU bug.

We know:
- EMPTY pipeline (no passes) -> ✅ OK
- DEFAULT pipeline (all passes) -> ❌ BUG

Now find which pass introduces the bug.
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


def test_with_passes(traced, passes_to_use, test_input):
    """Test model with specific passes enabled."""
    batch, seq, dim = 4, 144, 192

    # Create custom pipeline
    pipeline = ct.PassPipeline.EMPTY
    for pass_name in passes_to_use:
        try:
            pipeline.append_pass(pass_name)
        except Exception as e:
            # print(f"  Warning: Could not add pass {pass_name}: {e}")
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

        return len(list(mlmodel._mil_program.functions['main'].operations)), gpu_nan, None


def main():
    batch, seq, dim, heads = 4, 144, 192, 6

    model = MinimalBuggyAttention(dim, heads, seq)
    model.eval()

    x = torch.randn(batch, seq, dim)
    with torch.no_grad():
        traced = torch.jit.trace(model, x)

    test_input = np.random.randn(batch, seq, dim).astype(np.float32)

    # Get all passes from default pipeline
    default_pipeline = ct.PassPipeline.DEFAULT
    all_passes = list(default_pipeline.passes)

    print("="*70)
    print(f"Bisecting {len(all_passes)} optimization passes")
    print("="*70)

    # First, test with no passes
    ops, nan, err = test_with_passes(traced, [], test_input)
    print(f"\nNo passes: {ops} ops, {nan} NaN {'❌' if nan else '✅'}")

    # Binary search for the first pass that introduces the bug
    print("\n" + "-"*70)
    print("Testing pass groups to find culprit...")
    print("-"*70)

    # Test incrementally adding passes
    last_good = 0
    for i in range(0, len(all_passes), 10):
        passes = all_passes[:i+10]
        ops, nan, err = test_with_passes(traced, passes, test_input)
        if err:
            print(f"  Passes 0-{i+9}: ERROR - {err[:50]}")
        elif nan and nan > 0:
            print(f"  Passes 0-{i+9}: {ops} ops, {nan} NaN ❌ FIRST FAILURE")
            # Found the range, now narrow down
            print("\n  Narrowing down...")
            for j in range(last_good, min(i+10, len(all_passes))):
                passes_j = all_passes[:j+1]
                ops_j, nan_j, err_j = test_with_passes(traced, passes_j, test_input)
                if err_j:
                    print(f"    Pass {j} ({all_passes[j]}): ERROR")
                elif nan_j and nan_j > 0:
                    print(f"    Pass {j} ({all_passes[j]}): {ops_j} ops, {nan_j} NaN ❌ CULPRIT!")
                    return all_passes[j]
                else:
                    print(f"    Pass {j} ({all_passes[j]}): {ops_j} ops, OK ✅")
            break
        else:
            print(f"  Passes 0-{i+9}: {ops} ops, OK ✅")
            last_good = i + 10

    # Also test each pass individually
    print("\n" + "-"*70)
    print("Testing individual suspicious passes...")
    print("-"*70)

    suspicious = [
        'common::fuse_matmul_weight_bias',
        'common::fuse_linear_bias',
        'common::const_elimination',
        'common::noop_elimination',
        'common::dead_code_elimination',
        'common::reduce_transposes',
        'common::fuse_transpose_softmax',  # This sounds relevant!
        'common::fuse_layernorm_or_instancenorm',
        'common::fuse_softmax_with_attention',  # This too!
    ]

    for pass_name in suspicious:
        if pass_name in all_passes:
            ops, nan, err = test_with_passes(traced, [pass_name], test_input)
            if err:
                print(f"  {pass_name}: ERROR - {err[:40]}")
            elif nan and nan > 0:
                print(f"  {pass_name}: {ops} ops, {nan} NaN ❌")
            else:
                print(f"  {pass_name}: {ops} ops, OK ✅")
        else:
            print(f"  {pass_name}: NOT FOUND")

    return None


if __name__ == "__main__":
    culprit = main()
    if culprit:
        print(f"\n{'='*70}")
        print(f"CULPRIT PASS: {culprit}")
        print(f"{'='*70}")
