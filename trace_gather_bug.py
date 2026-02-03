#!/usr/bin/env python3
"""
The bug is in gather operation when combined with QKV.
Test different gather patterns.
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
num_heads = 6
N = 144
B = 100

rpb_index = attn.relative_position_index

print(f"\nRPB Index details:")
print(f"  shape: {rpb_index.shape}")
print(f"  dtype: {rpb_index.dtype}")
print(f"  range: [{rpb_index.min()}, {rpb_index.max()}]")
print(f"  unique values: {rpb_index.unique().numel()}")

# ============================================================
# Test gather patterns
# ============================================================

# Test 1: Simple linear + gather (separate)
class LinearThenGather(nn.Module):
    def __init__(self, qkv, table, index, N, num_heads):
        super().__init__()
        self.qkv = qkv
        self.table = nn.Parameter(table)
        self.register_buffer('index', index)
        self.N = N
        self.num_heads = num_heads
    def forward(self, x):
        # Linear
        qkv_out = self.qkv(x)
        # Gather (separate operation)
        rpb = self.table[self.index.view(-1)].view(self.N, self.N, self.num_heads)
        # Return both summed (to ensure both paths are used)
        return qkv_out.mean() + rpb.mean()

# This might pass because they're separate paths
test_model(LinearThenGather(attn.qkv, attn.relative_position_bias_table, rpb_index, N, num_heads),
           "1. Linear then Gather (separate)", input_shape=(B, N, dim))

# Test 2: Gather alone (no linear)
class GatherOnly(nn.Module):
    def __init__(self, table, index, N, num_heads):
        super().__init__()
        self.table = nn.Parameter(table)
        self.register_buffer('index', index)
        self.N = N
        self.num_heads = num_heads
    def forward(self, x):
        rpb = self.table[self.index.view(-1)].view(self.N, self.N, self.num_heads)
        return rpb + x

test_model(GatherOnly(attn.relative_position_bias_table, rpb_index, N, num_heads),
           "2. Gather only", input_shape=(N, N, num_heads))

# Test 3: Large gather (same index size as in model)
class LargeGather(nn.Module):
    def __init__(self, index, N, num_heads):
        super().__init__()
        self.table = nn.Parameter(torch.randn(529, num_heads) * 0.1)
        self.register_buffer('index', index)
        self.N = N
        self.num_heads = num_heads
    def forward(self, x):
        rpb = self.table[self.index.view(-1)].view(self.N, self.N, self.num_heads)
        return rpb + x

test_model(LargeGather(rpb_index, N, num_heads),
           "3. Large gather (random table)", input_shape=(N, N, num_heads))

# Test 4: Batched matmul + gather add
class MatmulAndGatherAdd(nn.Module):
    def __init__(self, table, index, N, num_heads):
        super().__init__()
        self.table = nn.Parameter(table)
        self.register_buffer('index', index)
        self.N = N
        self.num_heads = num_heads
    def forward(self, x):
        # x shape: (B, heads, N, N) - represents attn scores
        rpb = self.table[self.index.view(-1)].view(self.N, self.N, self.num_heads)
        rpb = rpb.permute(2, 0, 1).unsqueeze(0)  # (1, heads, N, N)
        return x + rpb

test_model(MatmulAndGatherAdd(attn.relative_position_bias_table, rpb_index, N, num_heads),
           "4. Matmul + Gather add", input_shape=(B, num_heads, N, N))

# Test 5: Full attention computation but RPB added BEFORE softmax
class FullAttnRPBBeforeSoftmax(nn.Module):
    def __init__(self, qkv, scale, table, index, N, num_heads, C):
        super().__init__()
        self.qkv = qkv
        self.scale = scale
        self.table = nn.Parameter(table)
        self.register_buffer('index', index)
        self.N = N
        self.num_heads = num_heads
        self.C = C
    def forward(self, x):
        B_, N, _ = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, self.C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = q * self.scale
        attn = q @ k.transpose(-2, -1)

        # RPB
        rpb = self.table[self.index.view(-1)].view(N, N, self.num_heads)
        rpb = rpb.permute(2, 0, 1).unsqueeze(0)
        attn = attn + rpb

        attn = F.softmax(attn, dim=-1)
        out = attn @ v
        out = out.transpose(1, 2).reshape(B_, N, self.C)
        return out

test_model(FullAttnRPBBeforeSoftmax(attn.qkv, attn.scale, attn.relative_position_bias_table, rpb_index, N, num_heads, dim),
           "5. Full attention (RPB before softmax)", input_shape=(B, N, dim))

# Test 6: Check if it's the number of ops that triggers the bug
# Try with minimal ops: just QKV + gather + add
class MinimalQKVGather(nn.Module):
    def __init__(self, qkv, table, index, N, num_heads, C):
        super().__init__()
        self.qkv = qkv
        self.table = nn.Parameter(table)
        self.register_buffer('index', index)
        self.N = N
        self.num_heads = num_heads
        self.C = C
    def forward(self, x):
        B_, N, _ = x.shape
        qkv = self.qkv(x)  # Just the linear layer

        # RPB gather
        rpb = self.table[self.index.view(-1)]  # Just the gather

        # Combine them somehow
        return qkv.mean() + rpb.mean()

test_model(MinimalQKVGather(attn.qkv, attn.relative_position_bias_table, rpb_index, N, num_heads, dim),
           "6. Minimal QKV + Gather (mean)", input_shape=(B, N, dim))

print("\n" + "="*60)
print("SUMMARY: Testing gather patterns")
print("="*60)
