#!/usr/bin/env python3
"""
Find EXACT threshold where CoreML GPU bug triggers.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import coremltools as ct
import numpy as np
import tempfile
import os


class AttentionWithBias(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, 3 * dim)
        self.attn_bias = nn.Parameter(torch.randn(1, num_heads, 1, 1) * 0.1)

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


def test(batch, seq, dim, heads):
    if dim % heads != 0:
        return None, None  # Invalid config
    model = AttentionWithBias(dim, heads)
    model.eval()
    x = torch.randn(batch, seq, dim)

    with torch.no_grad():
        traced = torch.jit.trace(model, x)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, 'model.mlpackage')
        mlmodel = ct.convert(
            traced,
            inputs=[ct.TensorType(name='x', shape=(batch, seq, dim))],
            minimum_deployment_target=ct.target.iOS16,
            compute_precision=ct.precision.FLOAT32,
        )
        mlmodel.save(path)

        model_gpu = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_AND_GPU)
        test_input = np.random.randn(batch, seq, dim).astype(np.float32)
        out_gpu = list(model_gpu.predict({'x': test_input}).values())[0]

        nan_count = np.isnan(out_gpu).sum()
        return nan_count > 0, nan_count


print("="*70)
print("Finding exact CoreML GPU bug threshold")
print("="*70)

# Test BiRefNet-like dimensions with varying batch
print("\n1. BiRefNet dimensions (seq=144, dim=192, heads=6), varying batch:")
print("-" * 50)
for batch in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 50, 100]:
    has_nan, count = test(batch, 144, 192, 6)
    if has_nan is not None:
        status = f"❌ NaN({count})" if has_nan else "✅ OK"
        print(f"  batch={batch:3d}: {status}")

# Test smaller dimensions
print("\n2. Smaller dimensions (seq=49, dim=96, heads=3), varying batch:")
print("-" * 50)
for batch in [1, 5, 10, 20, 50, 100, 200]:
    has_nan, count = test(batch, 49, 96, 3)
    if has_nan is not None:
        status = f"❌ NaN({count})" if has_nan else "✅ OK"
        print(f"  batch={batch:3d}: {status}")

# Test very small dimensions
print("\n3. Very small dimensions (seq=16, dim=64, heads=2), varying batch:")
print("-" * 50)
for batch in [1, 10, 50, 100, 500, 1000]:
    has_nan, count = test(batch, 16, 64, 2)
    if has_nan is not None:
        status = f"❌ NaN({count})" if has_nan else "✅ OK"
        print(f"  batch={batch:4d}: {status}")

# Test varying seq length
print("\n4. batch=100, dim=192, heads=6, varying seq:")
print("-" * 50)
for seq in [16, 36, 49, 64, 81, 100, 121, 144, 169, 196]:
    has_nan, count = test(100, seq, 192, 6)
    if has_nan is not None:
        status = f"❌ NaN({count})" if has_nan else "✅ OK"
        print(f"  seq={seq:3d}: {status}")

# Test varying dim
print("\n5. batch=100, seq=144, heads=6, varying dim:")
print("-" * 50)
for dim in [48, 96, 144, 192, 288, 384]:
    if dim % 6 == 0:
        has_nan, count = test(100, 144, dim, 6)
        if has_nan is not None:
            status = f"❌ NaN({count})" if has_nan else "✅ OK"
            print(f"  dim={dim:3d}: {status}")

print("\n" + "="*70)
print("SUMMARY")
print("="*70)
