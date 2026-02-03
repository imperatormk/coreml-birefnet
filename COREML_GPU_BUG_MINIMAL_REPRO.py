#!/usr/bin/env python3
"""
================================================================================
MINIMAL CoreML GPU Bug Reproduction - macOS Tahoe (26.x)
================================================================================

BUG SUMMARY:
  CoreML GPU backend produces NaN values when running multi-head attention
  with bias added before softmax, at certain batch sizes.

TRIGGER CONDITIONS:
  - Multi-head attention: attn = softmax(Q @ K.T + bias) @ V
  - Batch size above threshold (threshold depends on attention matrix size)
  - GPU compute unit (CPU_AND_GPU)

THRESHOLDS FOUND:
  - seq=144, dim=192: batch >= 4 triggers NaN
  - seq=49, dim=96:   batch >= 20 triggers NaN
  - seq=16, dim=64:   batch >= 100 triggers NaN

WORKAROUND:
  Use CPU_ONLY compute unit on macOS Tahoe.

AFFECTED:
  - BiRefNet and other vision transformers with relative position bias
  - Swin Transformer
  - Any model using attention bias
================================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import coremltools as ct
import numpy as np
import tempfile
import os


class MinimalBuggyAttention(nn.Module):
    """Minimal attention that triggers the CoreML GPU bug."""

    def __init__(self, dim=192, num_heads=6, seq_len=144):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, 3 * dim)

        # ANY non-zero bias added to attention scores triggers the bug
        # This can be:
        # - A learned parameter (like here)
        # - A constant (like causal mask)
        # - Gathered from a table (like relative position bias)
        # NOTE: Zero bias doesn't trigger the bug - must have actual values!
        self.attn_bias = nn.Parameter(torch.randn(1, num_heads, seq_len, seq_len) * 0.1)

    def forward(self, x):
        B, N, C = x.shape

        # Standard QKV projection and reshape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, heads, N, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Compute attention scores
        attn = (q * self.scale) @ k.transpose(-2, -1)  # (B, heads, N, N)

        # THIS LINE TRIGGERS THE BUG ON GPU:
        attn = attn + self.attn_bias

        # Softmax and output
        attn = F.softmax(attn, dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return out


def test_coreml_gpu(batch_size=4, seq_len=144, dim=192, num_heads=6):
    """Test if CoreML GPU produces NaN for given dimensions."""

    model = MinimalBuggyAttention(dim, num_heads, seq_len)
    model.eval()

    x = torch.randn(batch_size, seq_len, dim)

    with torch.no_grad():
        traced = torch.jit.trace(model, x)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, 'model.mlpackage')

        mlmodel = ct.convert(
            traced,
            inputs=[ct.TensorType(name='x', shape=(batch_size, seq_len, dim))],
            minimum_deployment_target=ct.target.iOS16,
            compute_precision=ct.precision.FLOAT32,
        )
        mlmodel.save(path)

        # Test on CPU (should always work)
        model_cpu = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_ONLY)

        # Test on GPU (may produce NaN)
        model_gpu = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_AND_GPU)

        test_input = np.random.randn(batch_size, seq_len, dim).astype(np.float32)

        out_cpu = list(model_cpu.predict({'x': test_input}).values())[0]
        out_gpu = list(model_gpu.predict({'x': test_input}).values())[0]

        cpu_nan = np.isnan(out_cpu).sum()
        gpu_nan = np.isnan(out_gpu).sum()

        return {
            'batch_size': batch_size,
            'seq_len': seq_len,
            'dim': dim,
            'cpu_nan_count': int(cpu_nan),
            'gpu_nan_count': int(gpu_nan),
            'gpu_has_nan': gpu_nan > 0,
            'total_elements': out_gpu.size,
        }


if __name__ == "__main__":
    import platform

    print("="*70)
    print("CoreML GPU Bug Reproduction")
    print("="*70)
    print(f"\nmacOS Version: {platform.mac_ver()[0]}")
    print(f"Python: {platform.python_version()}")
    print(f"CoreMLTools: {ct.__version__}")
    print(f"PyTorch: {torch.__version__}")

    print("\n" + "-"*70)
    print("Testing BiRefNet-like dimensions (seq=144, dim=192, heads=6)")
    print("-"*70)

    for batch in [1, 2, 3, 4, 5, 10, 100]:
        result = test_coreml_gpu(batch_size=batch)
        if result['gpu_has_nan']:
            print(f"  batch={batch:3d}: ❌ GPU NaN! ({result['gpu_nan_count']}/{result['total_elements']} values)")
        else:
            print(f"  batch={batch:3d}: ✅ OK")

    print("\n" + "="*70)
    print("CONCLUSION")
    print("="*70)
    print("""
The bug triggers when:
  1. Attention uses: softmax(Q @ K.T + bias) @ V
  2. Batch size exceeds a threshold (depends on seq_len and dim)
  3. Running on GPU (CPU_AND_GPU compute unit)

Root cause appears to be in CoreML's Metal GPU kernel for attention
with bias, possibly a race condition or numerical instability in the
fused softmax+matmul kernel when batch size exceeds internal limits.

WORKAROUND: Use CPU_ONLY compute unit for models with attention bias.
""")
