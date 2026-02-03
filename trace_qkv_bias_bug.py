#!/usr/bin/env python3
"""
RPB alone works, QKV alone works, but QKV + RPB fails.
Let's test with actual model weights.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import coremltools as ct
import numpy as np
import tempfile
import os
import sys
import re

HF_CACHE_DIR = os.path.expanduser("~/.cache/huggingface/hub/models--ZhengPeng7--BiRefNet/snapshots/26e7919b869d089e5096e898c0492898f935604c")

sys.path.insert(0, HF_CACHE_DIR)
sys.path.insert(0, '/Users/zimski/projects/oss/coreml-deform-conv')

from convert_birefnet import register_deform_conv2d_decomposed
register_deform_conv2d_decomposed()

from safetensors.torch import load_file

birefnet_path = os.path.join(HF_CACHE_DIR, "birefnet.py")
with open(birefnet_path, 'r') as f:
    birefnet_code = f.read()

birefnet_code = re.sub(
    r'\[x\.item\(\) for x in (torch\.linspace\([^)]+\))\]',
    r'\1.tolist()',
    birefnet_code
)
birefnet_code = birefnet_code.replace(
    'from .BiRefNet_config import BiRefNetConfig',
    'from BiRefNet_config import BiRefNetConfig'
)

birefnet_namespace = {}
exec(compile(birefnet_code, birefnet_path, 'exec'), birefnet_namespace)

BiRefNet = birefnet_namespace['BiRefNet']
BiRefNetConfig = birefnet_namespace['BiRefNetConfig']


def test_model(model, name, input_shape, input_name='image'):
    """Test a model on CPU vs GPU."""
    print(f"\n{'='*60}")
    print(f"Testing: {name}")
    print(f"Input shape: {input_shape}")
    print(f"{'='*60}")

    model.eval()
    x = torch.randn(*input_shape)

    print("Tracing...")
    with torch.no_grad():
        traced = torch.jit.trace(model, x, strict=False)

    print("Converting...")
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, 'test.mlpackage')
        mlmodel = ct.convert(
            traced,
            inputs=[ct.TensorType(name=input_name, shape=input_shape)],
            minimum_deployment_target=ct.target.iOS16,
            compute_precision=ct.precision.FLOAT32,
        )
        mlmodel.save(path)

        print("Testing CPU...")
        model_cpu = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_ONLY)
        print("Testing GPU...")
        model_gpu = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_AND_GPU)

        blob = np.random.randn(*input_shape).astype(np.float32) * 0.5

        out_cpu = list(model_cpu.predict({input_name: blob}).values())[0]
        out_gpu = list(model_gpu.predict({input_name: blob}).values())[0]

        has_nan = np.isnan(out_gpu).any()
        has_inf = np.isinf(out_gpu).any()

        print(f"CPU: range=[{out_cpu.min():.4f}, {out_cpu.max():.4f}], std={out_cpu.std():.4f}")
        print(f"GPU: range=[{np.nanmin(out_gpu):.4f}, {np.nanmax(out_gpu):.4f}], std={np.nanstd(out_gpu):.4f}")

        if has_nan:
            print("*** GPU HAS NaN! ***")
            nan_count = np.isnan(out_gpu).sum()
            print(f"  NaN count: {nan_count} / {out_gpu.size}")
            return "NaN"

        if has_inf:
            print("*** GPU HAS Inf! ***")
            return "Inf"

        diff = np.abs(out_cpu - out_gpu).max()
        if out_cpu.std() > 1e-6:
            corr = np.corrcoef(out_cpu.flatten(), out_gpu.flatten())[0, 1]
        else:
            corr = 1.0 if np.allclose(out_cpu, out_gpu) else 0.0
        status = "PASS" if corr > 0.9 else "FAIL"
        print(f"Diff: {diff:.4f}, Corr: {corr:.4f} [{status}]")
        return status


print("Loading BiRefNet...")
config = BiRefNetConfig()
model = BiRefNet(config)
weights = load_file(os.path.join(HF_CACHE_DIR, "model.safetensors"))
model.load_state_dict(weights)
model.eval()

swin = model.bb
layer0 = swin.layers[0]
block0 = layer0.blocks[0]
attn = block0.attn

dim = 192
window_size = 12
num_heads = 6
head_dim = dim // num_heads  # 32
N = window_size * window_size  # 144
B = 100

scale = attn.scale

print(f"\nModel params:")
print(f"  dim: {dim}, num_heads: {num_heads}, head_dim: {head_dim}")
print(f"  N: {N}, B: {B}")
print(f"  scale: {scale}")
print(f"  qkv weight shape: {attn.qkv.weight.shape}")
print(f"  rpb_table shape: {attn.relative_position_bias_table.shape}")

# ============================================================
# Exact replicas of the WindowAttention code paths
# ============================================================

# Test A: QKV only (no bias) - SHOULD PASS
class QKVOnly(nn.Module):
    def __init__(self, qkv, num_heads, scale, C):
        super().__init__()
        self.qkv = qkv
        self.num_heads = num_heads
        self.scale = scale
        self.C = C
    def forward(self, x):
        B_, N, _ = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, self.C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = q * self.scale
        attn = q @ k.transpose(-2, -1)
        attn = F.softmax(attn, dim=-1)
        out = attn @ v
        out = out.transpose(1, 2).reshape(B_, N, self.C)
        return out

test_model(QKVOnly(attn.qkv, num_heads, scale, dim), "A. QKV only (no RPB)", input_shape=(B, N, dim))

# Test B: QKV + RPB (using actual weights) - SHOULD FAIL
class QKVWithRPB(nn.Module):
    def __init__(self, qkv, num_heads, scale, C, rpb_table, rpb_index):
        super().__init__()
        self.qkv = qkv
        self.num_heads = num_heads
        self.scale = scale
        self.C = C
        self.rpb_table = rpb_table
        self.register_buffer('rpb_index', rpb_index)
    def forward(self, x):
        B_, N, _ = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, self.C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = q * self.scale
        attn = q @ k.transpose(-2, -1)

        # Add relative position bias
        rpb = self.rpb_table[self.rpb_index.view(-1)].view(N, N, -1).permute(2, 0, 1).contiguous()
        attn = attn + rpb.unsqueeze(0)

        attn = F.softmax(attn, dim=-1)
        out = attn @ v
        out = out.transpose(1, 2).reshape(B_, N, self.C)
        return out

test_model(QKVWithRPB(attn.qkv, num_heads, scale, dim, attn.relative_position_bias_table, attn.relative_position_index),
           "B. QKV + RPB (actual weights)", input_shape=(B, N, dim))

# Test C: Same as B but with ZEROS for RPB table (test if it's the data)
class QKVWithZeroRPB(nn.Module):
    def __init__(self, qkv, num_heads, scale, C, rpb_index):
        super().__init__()
        self.qkv = qkv
        self.num_heads = num_heads
        self.scale = scale
        self.C = C
        # Create zero RPB table with same shape
        self.rpb_table = nn.Parameter(torch.zeros(529, num_heads))
        self.register_buffer('rpb_index', rpb_index)
    def forward(self, x):
        B_, N, _ = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, self.C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = q * self.scale
        attn = q @ k.transpose(-2, -1)

        rpb = self.rpb_table[self.rpb_index.view(-1)].view(N, N, -1).permute(2, 0, 1).contiguous()
        attn = attn + rpb.unsqueeze(0)

        attn = F.softmax(attn, dim=-1)
        out = attn @ v
        out = out.transpose(1, 2).reshape(B_, N, self.C)
        return out

test_model(QKVWithZeroRPB(attn.qkv, num_heads, scale, dim, attn.relative_position_index),
           "C. QKV + ZERO RPB", input_shape=(B, N, dim))

# Test D: Same as B but with RANDOM RPB table
class QKVWithRandomRPB(nn.Module):
    def __init__(self, qkv, num_heads, scale, C, rpb_index):
        super().__init__()
        self.qkv = qkv
        self.num_heads = num_heads
        self.scale = scale
        self.C = C
        # Create random RPB table with same shape
        self.rpb_table = nn.Parameter(torch.randn(529, num_heads) * 0.1)
        self.register_buffer('rpb_index', rpb_index)
    def forward(self, x):
        B_, N, _ = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, self.C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = q * self.scale
        attn = q @ k.transpose(-2, -1)

        rpb = self.rpb_table[self.rpb_index.view(-1)].view(N, N, -1).permute(2, 0, 1).contiguous()
        attn = attn + rpb.unsqueeze(0)

        attn = F.softmax(attn, dim=-1)
        out = attn @ v
        out = out.transpose(1, 2).reshape(B_, N, self.C)
        return out

test_model(QKVWithRandomRPB(attn.qkv, num_heads, scale, dim, attn.relative_position_index),
           "D. QKV + RANDOM RPB", input_shape=(B, N, dim))

# Test E: Use the full WindowAttention module
class FullWindowAttn(nn.Module):
    def __init__(self, attn):
        super().__init__()
        self.attn = attn
    def forward(self, x):
        return self.attn(x, mask=None)

test_model(FullWindowAttn(attn), "E. Full WindowAttention module", input_shape=(B, N, dim))

print("\n" + "="*60)
print("SUMMARY")
print("="*60)
