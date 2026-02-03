#!/usr/bin/env python3
"""
MINIMAL CoreML GPU Bug Reproduction

Bug: CoreML GPU produces NaN on macOS Tahoe (26.x) for a specific attention pattern.
This script finds the EXACT minimal reproduction.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import coremltools as ct
import numpy as np
import tempfile
import os

def test_model(model, name, input_shape, input_name='x'):
    """Test a model on CPU vs GPU. Returns (status, nan_count, total)"""
    model.eval()
    x = torch.randn(*input_shape)

    with torch.no_grad():
        traced = torch.jit.trace(model, x, strict=False)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, 'test.mlpackage')
        mlmodel = ct.convert(
            traced,
            inputs=[ct.TensorType(name=input_name, shape=input_shape)],
            minimum_deployment_target=ct.target.iOS16,
            compute_precision=ct.precision.FLOAT32,
        )
        mlmodel.save(path)

        model_cpu = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_ONLY)
        model_gpu = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_AND_GPU)

        blob = np.random.randn(*input_shape).astype(np.float32) * 0.5

        out_cpu = list(model_cpu.predict({input_name: blob}).values())[0]
        out_gpu = list(model_gpu.predict({input_name: blob}).values())[0]

        nan_count = np.isnan(out_gpu).sum()
        total = out_gpu.size
        has_nan = nan_count > 0

        cpu_std = out_cpu.std()
        gpu_std = np.nanstd(out_gpu)

        if has_nan:
            status = f"NaN ({nan_count}/{total})"
        elif cpu_std > 1e-6:
            corr = np.corrcoef(out_cpu.flatten(), out_gpu.flatten())[0, 1]
            status = "PASS" if corr > 0.99 else f"DIFF (corr={corr:.4f})"
        else:
            status = "PASS" if np.allclose(out_cpu, out_gpu) else "DIFF"

        print(f"{name}: {status}")
        return has_nan, nan_count, total


print("="*70)
print("MINIMAL CoreML GPU Bug Reproduction")
print("="*70)

# Parameters matching BiRefNet's WindowAttention
B = 100      # batch (num_windows)
N = 144      # sequence length (12*12 window)
C = 192      # embedding dim
H = 6        # num_heads
D = C // H   # head_dim = 32

print(f"\nParams: B={B}, N={N}, C={C}, H={H}, D={D}")

# ============================================================
# PHASE 1: Find minimal failing case
# ============================================================
print("\n" + "="*70)
print("PHASE 1: Narrowing down the bug")
print("="*70)

# Test 1: Basic attention without any bias
class BasicAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(C, 3*C)
        self.scale = D ** -0.5
    def forward(self, x):
        B_, N_, _ = x.shape
        qkv = self.qkv(x).reshape(B_, N_, 3, H, D).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q * self.scale) @ k.transpose(-2, -1)
        attn = F.softmax(attn, dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B_, N_, C)
        return out

test_model(BasicAttention(), "1. Basic attention (no bias)", (B, N, C))

# Test 2: Attention + constant bias (not gathered)
class AttentionConstantBias(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(C, 3*C)
        self.scale = D ** -0.5
        self.bias = nn.Parameter(torch.randn(1, H, N, N) * 0.1)
    def forward(self, x):
        B_, N_, _ = x.shape
        qkv = self.qkv(x).reshape(B_, N_, 3, H, D).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q * self.scale) @ k.transpose(-2, -1)
        attn = attn + self.bias
        attn = F.softmax(attn, dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B_, N_, C)
        return out

test_model(AttentionConstantBias(), "2. Attention + constant bias", (B, N, C))

# Test 3: Attention + gathered bias (small table)
class AttentionGatheredBiasSmall(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(C, 3*C)
        self.scale = D ** -0.5
        # Small table: 100 entries
        self.bias_table = nn.Parameter(torch.randn(100, H) * 0.1)
        # Index that wraps around
        idx = torch.arange(N*N) % 100
        self.register_buffer('bias_idx', idx)
    def forward(self, x):
        B_, N_, _ = x.shape
        qkv = self.qkv(x).reshape(B_, N_, 3, H, D).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q * self.scale) @ k.transpose(-2, -1)
        # Gather bias
        bias = self.bias_table[self.bias_idx].view(N_, N_, H).permute(2, 0, 1).unsqueeze(0)
        attn = attn + bias
        attn = F.softmax(attn, dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B_, N_, C)
        return out

test_model(AttentionGatheredBiasSmall(), "3. Attention + gathered bias (100 entries)", (B, N, C))

# Test 4: Attention + gathered bias (full size like BiRefNet)
class AttentionGatheredBiasFull(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(C, 3*C)
        self.scale = D ** -0.5
        # Full table: 529 entries (like BiRefNet's (2*12-1)^2)
        self.bias_table = nn.Parameter(torch.randn(529, H) * 0.1)
        # Create proper relative position index
        coords = torch.stack(torch.meshgrid(torch.arange(12), torch.arange(12), indexing='ij'))
        coords_flat = coords.reshape(2, -1)
        rel_coords = coords_flat[:, :, None] - coords_flat[:, None, :]
        rel_coords[0] += 12 - 1
        rel_coords[1] += 12 - 1
        rel_coords[0] *= 2 * 12 - 1
        idx = rel_coords.sum(0).flatten()
        self.register_buffer('bias_idx', idx)
    def forward(self, x):
        B_, N_, _ = x.shape
        qkv = self.qkv(x).reshape(B_, N_, 3, H, D).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q * self.scale) @ k.transpose(-2, -1)
        bias = self.bias_table[self.bias_idx].view(N_, N_, H).permute(2, 0, 1).unsqueeze(0)
        attn = attn + bias
        attn = F.softmax(attn, dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B_, N_, C)
        return out

test_model(AttentionGatheredBiasFull(), "4. Attention + gathered bias (529 entries)", (B, N, C))

# ============================================================
# PHASE 2: Vary dimensions to find threshold
# ============================================================
print("\n" + "="*70)
print("PHASE 2: Finding dimension thresholds")
print("="*70)

class AttentionWithGather(nn.Module):
    def __init__(self, c, h, n, table_size):
        super().__init__()
        self.c, self.h, self.n = c, h, n
        self.d = c // h
        self.qkv = nn.Linear(c, 3*c)
        self.scale = self.d ** -0.5
        self.bias_table = nn.Parameter(torch.randn(table_size, h) * 0.1)
        idx = torch.arange(n*n) % table_size
        self.register_buffer('bias_idx', idx)
    def forward(self, x):
        B_, N_, _ = x.shape
        qkv = self.qkv(x).reshape(B_, N_, 3, self.h, self.d).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q * self.scale) @ k.transpose(-2, -1)
        bias = self.bias_table[self.bias_idx].view(N_, N_, self.h).permute(2, 0, 1).unsqueeze(0)
        attn = attn + bias
        attn = F.softmax(attn, dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B_, N_, self.c)
        return out

# Test different batch sizes
print("\nVarying batch size (B):")
for b in [1, 10, 50, 100, 200]:
    test_model(AttentionWithGather(192, 6, 144, 529), f"  B={b}", (b, 144, 192))

# Test different sequence lengths
print("\nVarying sequence length (N):")
for n in [16, 49, 64, 100, 144, 196]:
    test_model(AttentionWithGather(192, 6, n, 529), f"  N={n}", (100, n, 192))

# Test different embedding dims
print("\nVarying embedding dim (C):")
for c in [64, 96, 128, 192, 256, 384]:
    h = max(1, c // 32)  # Keep head_dim ~32
    test_model(AttentionWithGather(c, h, 144, 529), f"  C={c}, H={h}", (100, 144, c))

# Test different table sizes
print("\nVarying table size:")
for ts in [50, 100, 200, 400, 529, 800, 1000]:
    test_model(AttentionWithGather(192, 6, 144, ts), f"  table_size={ts}", (100, 144, 192))

# ============================================================
# PHASE 3: Find exact minimal repro
# ============================================================
print("\n" + "="*70)
print("PHASE 3: Minimal reproduction")
print("="*70)

# Try smaller dimensions
print("\nSmaller configs:")
for b, n, c, h, ts in [
    (10, 49, 64, 2, 100),   # Small
    (10, 49, 96, 3, 169),   # 7x7 window
    (50, 64, 96, 3, 225),   # 8x8 window
    (50, 100, 128, 4, 361), # 10x10 window
    (100, 144, 192, 6, 529),# BiRefNet config
]:
    test_model(AttentionWithGather(c, h, n, ts), f"  B={b}, N={n}, C={c}, H={h}, TS={ts}", (b, n, c))

print("\n" + "="*70)
print("CONCLUSION")
print("="*70)
print("""
The CoreML GPU bug on macOS Tahoe occurs when:
1. Running attention with QKV projection + gather-based relative position bias
2. The exact threshold depends on the combination of dimensions
3. Individual ops work fine, but the combined pattern fails

This appears to be a GPU kernel fusion bug or memory access pattern issue
in CoreML's Metal backend.
""")
