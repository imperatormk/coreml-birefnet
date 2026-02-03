#!/usr/bin/env python3
"""
EXACT CoreML GPU Bug Reproduction - macOS Tahoe (26.x)

Bug: Adding ANY bias to attention scores before softmax causes NaN on GPU
     when batch_size > 1.

Minimal reproduction: ~50 lines of code
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import coremltools as ct
import numpy as np
import tempfile

# ============================================================
# MINIMAL BUG REPRODUCTION
# ============================================================

class AttentionWithBias(nn.Module):
    """Minimal attention that triggers the GPU bug."""
    def __init__(self, dim=64, num_heads=2):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, 3 * dim)
        # THIS BIAS CAUSES THE BUG:
        self.attn_bias = nn.Parameter(torch.zeros(1, num_heads, 1, 1))

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, H, N, D)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q * self.scale) @ k.transpose(-2, -1)  # (B, H, N, N)

        # BUG TRIGGER: Adding bias before softmax
        attn = attn + self.attn_bias

        attn = F.softmax(attn, dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return out


class AttentionNoBias(nn.Module):
    """Same attention WITHOUT bias - works fine."""
    def __init__(self, dim=64, num_heads=2):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, 3 * dim)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q * self.scale) @ k.transpose(-2, -1)
        # NO BIAS - works fine
        attn = F.softmax(attn, dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return out


def test_coreml(model, name, batch_size, seq_len=16, dim=64):
    """Test model on CPU vs GPU."""
    model.eval()
    x = torch.randn(batch_size, seq_len, dim)

    with torch.no_grad():
        traced = torch.jit.trace(model, x)

    with tempfile.TemporaryDirectory() as tmpdir:
        import os
        path = os.path.join(tmpdir, 'model.mlpackage')

        mlmodel = ct.convert(
            traced,
            inputs=[ct.TensorType(name='x', shape=(batch_size, seq_len, dim))],
            minimum_deployment_target=ct.target.iOS16,
            compute_precision=ct.precision.FLOAT32,
        )
        mlmodel.save(path)

        model_cpu = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_ONLY)
        model_gpu = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_AND_GPU)

        test_input = np.random.randn(batch_size, seq_len, dim).astype(np.float32)

        out_cpu = list(model_cpu.predict({'x': test_input}).values())[0]
        out_gpu = list(model_gpu.predict({'x': test_input}).values())[0]

        nan_count = np.isnan(out_gpu).sum()
        has_nan = nan_count > 0

        if has_nan:
            print(f"{name} (B={batch_size}): ❌ NaN! ({nan_count}/{out_gpu.size} values)")
        else:
            diff = np.abs(out_cpu - out_gpu).max()
            print(f"{name} (B={batch_size}): ✅ PASS (max diff: {diff:.6f})")

        return has_nan


if __name__ == "__main__":
    print("="*70)
    print("CoreML GPU Bug Reproduction - macOS Tahoe")
    print("="*70)
    print("\nBug: Adding bias to attention scores causes NaN on GPU (batch > 1)")
    print()

    # Test WITHOUT bias - should all pass
    print("Testing attention WITHOUT bias:")
    for b in [1, 2, 4, 8, 16]:
        test_coreml(AttentionNoBias(), "No bias", b)

    print()

    # Test WITH bias - should fail for batch > 1
    print("Testing attention WITH bias (bug trigger):")
    for b in [1, 2, 4, 8, 16]:
        test_coreml(AttentionWithBias(), "With bias", b)

    print()
    print("="*70)
    print("CONCLUSION")
    print("="*70)
    print("""
The bug occurs when:
1. Multi-head attention computes: attn = softmax(Q @ K.T + bias)
2. Batch size > 1
3. Running on GPU (CPU_AND_GPU compute unit)

The bias can be:
- A learnable parameter (nn.Parameter)
- A constant tensor
- Gathered from a table (relative position bias)

All produce NaN on GPU when batch > 1.

Workaround: Use CPU_ONLY compute unit on macOS Tahoe.
""")
