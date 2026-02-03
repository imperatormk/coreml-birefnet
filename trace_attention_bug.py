#!/usr/bin/env python3
"""
Trace the GPU bug in WindowAttention specifically.
We found WindowAttention produces NaN. Now isolate the exact op.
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

# Load BiRefNet code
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
        corr = np.corrcoef(out_cpu.flatten(), out_gpu.flatten())[0, 1]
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

# Get dimensions
dim = block0.dim  # 192
window_size = layer0.window_size  # 12
num_heads = attn.num_heads  # 6
head_dim = dim // num_heads  # 32
scale = attn.scale  # 1/sqrt(32)

print(f"\nWindowAttention params:")
print(f"  dim: {dim}")
print(f"  window_size: {window_size}")
print(f"  num_heads: {num_heads}")
print(f"  head_dim: {head_dim}")
print(f"  scale: {scale}")

# Shapes for attention
B = 100  # num_windows
N = window_size * window_size  # 144 (sequence length per window)

print(f"\nTest shapes:")
print(f"  B (num_windows): {B}")
print(f"  N (seq per window): {N}")

# ============================================================
# Decompose WindowAttention step by step
# ============================================================

# Test 1: QKV projection
class QKVTest(nn.Module):
    def __init__(self, qkv):
        super().__init__()
        self.qkv = qkv
    def forward(self, x):
        return self.qkv(x)

test_model(QKVTest(attn.qkv), "1. QKV projection", input_shape=(B, N, dim))

# Test 2: QKV + reshape to (3, B, num_heads, N, head_dim)
class QKVReshapeTest(nn.Module):
    def __init__(self, qkv, num_heads):
        super().__init__()
        self.qkv = qkv
        self.num_heads = num_heads
    def forward(self, x):
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        return qkv  # (3, B, num_heads, N, head_dim)

test_model(QKVReshapeTest(attn.qkv, num_heads), "2. QKV + reshape", input_shape=(B, N, dim))

# Test 3: Q*K^T (attention scores without softmax)
class QKTest(nn.Module):
    def __init__(self, qkv, num_heads, scale):
        super().__init__()
        self.qkv = qkv
        self.num_heads = num_heads
        self.scale = scale
    def forward(self, x):
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = q * self.scale
        attn = q @ k.transpose(-2, -1)  # (B, num_heads, N, N)
        return attn

test_model(QKTest(attn.qkv, num_heads, scale), "3. Q*K^T (attn scores)", input_shape=(B, N, dim))

# Test 4: Q*K^T + relative position bias
class QKBiasTest(nn.Module):
    def __init__(self, qkv, num_heads, scale, rpb_table, rpb_index):
        super().__init__()
        self.qkv = qkv
        self.num_heads = num_heads
        self.scale = scale
        self.relative_position_bias_table = rpb_table
        self.relative_position_index = rpb_index
    def forward(self, x):
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = q * self.scale
        attn = q @ k.transpose(-2, -1)

        # Add relative position bias
        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            N, N, -1)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)
        return attn

test_model(QKBiasTest(attn.qkv, num_heads, scale, attn.relative_position_bias_table, attn.relative_position_index),
           "4. Q*K^T + pos bias", input_shape=(B, N, dim))

# Test 5: Softmax only (on pre-computed attention scores)
class SoftmaxTest(nn.Module):
    def forward(self, x):
        return F.softmax(x, dim=-1)

test_model(SoftmaxTest(), "5. Softmax only", input_shape=(B, num_heads, N, N))

# Test 6: Q*K^T + bias + softmax
class QKBiasSoftmaxTest(nn.Module):
    def __init__(self, qkv, num_heads, scale, rpb_table, rpb_index):
        super().__init__()
        self.qkv = qkv
        self.num_heads = num_heads
        self.scale = scale
        self.relative_position_bias_table = rpb_table
        self.relative_position_index = rpb_index
    def forward(self, x):
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = q * self.scale
        attn = q @ k.transpose(-2, -1)

        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            N, N, -1)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)

        attn = F.softmax(attn, dim=-1)
        return attn

test_model(QKBiasSoftmaxTest(attn.qkv, num_heads, scale, attn.relative_position_bias_table, attn.relative_position_index),
           "6. Q*K^T + bias + softmax", input_shape=(B, N, dim))

# Test 7: Full attention without output projection
class FullAttnNoProj(nn.Module):
    def __init__(self, qkv, num_heads, scale, rpb_table, rpb_index):
        super().__init__()
        self.qkv = qkv
        self.num_heads = num_heads
        self.scale = scale
        self.relative_position_bias_table = rpb_table
        self.relative_position_index = rpb_index
    def forward(self, x):
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = q * self.scale
        attn = q @ k.transpose(-2, -1)

        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            N, N, -1)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)

        attn = F.softmax(attn, dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        return x

test_model(FullAttnNoProj(attn.qkv, num_heads, scale, attn.relative_position_bias_table, attn.relative_position_index),
           "7. Full attention (no proj)", input_shape=(B, N, dim))

# Test 8: Full WindowAttention
class FullWindowAttn(nn.Module):
    def __init__(self, attn):
        super().__init__()
        self.attn = attn
    def forward(self, x):
        return self.attn(x, mask=None)

test_model(FullWindowAttn(attn), "8. Full WindowAttention", input_shape=(B, N, dim))

print("\n" + "="*60)
print("SUMMARY: Tracing NaN source in WindowAttention")
print("="*60)
