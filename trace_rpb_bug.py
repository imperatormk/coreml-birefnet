#!/usr/bin/env python3
"""
The bug is in relative position bias indexing!
Let's isolate exactly which part.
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
N = window_size * window_size  # 144

rpb_table = attn.relative_position_bias_table
rpb_index = attn.relative_position_index

print(f"\nRelative Position Bias params:")
print(f"  rpb_table shape: {rpb_table.shape}")  # (num_relative_positions, num_heads)
print(f"  rpb_index shape: {rpb_index.shape}")  # (N, N)
print(f"  rpb_index range: [{rpb_index.min()}, {rpb_index.max()}]")
print(f"  N: {N}")

# ============================================================
# Test relative position bias operations
# ============================================================

# Test 1: Simple gather (index into table)
class GatherTest(nn.Module):
    def __init__(self, table, index):
        super().__init__()
        self.table = nn.Parameter(table)
        self.register_buffer('index', index)
    def forward(self, x):
        # Just return the gathered values
        flat_idx = self.index.view(-1)
        gathered = self.table[flat_idx]
        return gathered + x  # Add x just to make it depend on input

test_model(GatherTest(rpb_table, rpb_index), "1. Gather from table",
           input_shape=(N*N, num_heads))

# Test 2: Gather + reshape
class GatherReshapeTest(nn.Module):
    def __init__(self, table, index, N, num_heads):
        super().__init__()
        self.table = nn.Parameter(table)
        self.register_buffer('index', index)
        self.N = N
        self.num_heads = num_heads
    def forward(self, x):
        flat_idx = self.index.view(-1)
        gathered = self.table[flat_idx]  # (N*N, num_heads)
        reshaped = gathered.view(self.N, self.N, -1)  # (N, N, num_heads)
        return reshaped + x

test_model(GatherReshapeTest(rpb_table, rpb_index, N, num_heads), "2. Gather + reshape",
           input_shape=(N, N, num_heads))

# Test 3: Gather + reshape + permute
class GatherReshapePermuteTest(nn.Module):
    def __init__(self, table, index, N, num_heads):
        super().__init__()
        self.table = nn.Parameter(table)
        self.register_buffer('index', index)
        self.N = N
        self.num_heads = num_heads
    def forward(self, x):
        flat_idx = self.index.view(-1)
        gathered = self.table[flat_idx]
        reshaped = gathered.view(self.N, self.N, -1)
        permuted = reshaped.permute(2, 0, 1).contiguous()  # (num_heads, N, N)
        return permuted + x

test_model(GatherReshapePermuteTest(rpb_table, rpb_index, N, num_heads), "3. Gather + reshape + permute",
           input_shape=(num_heads, N, N))

# Test 4: Full bias computation (unsqueeze for batch)
class FullBiasTest(nn.Module):
    def __init__(self, table, index, N, num_heads):
        super().__init__()
        self.table = nn.Parameter(table)
        self.register_buffer('index', index)
        self.N = N
        self.num_heads = num_heads
    def forward(self, x):
        flat_idx = self.index.view(-1)
        gathered = self.table[flat_idx]
        reshaped = gathered.view(self.N, self.N, -1)
        bias = reshaped.permute(2, 0, 1).contiguous().unsqueeze(0)  # (1, num_heads, N, N)
        return x + bias

test_model(FullBiasTest(rpb_table, rpb_index, N, num_heads), "4. Full bias (broadcast add)",
           input_shape=(100, num_heads, N, N))

# Test 5: Attention scores + bias + softmax
class AttnBiasSoftmaxTest(nn.Module):
    def __init__(self, table, index, N, num_heads):
        super().__init__()
        self.table = nn.Parameter(table)
        self.register_buffer('index', index)
        self.N = N
        self.num_heads = num_heads
    def forward(self, x):
        # x is attention scores (B, heads, N, N)
        flat_idx = self.index.view(-1)
        gathered = self.table[flat_idx]
        reshaped = gathered.view(self.N, self.N, -1)
        bias = reshaped.permute(2, 0, 1).contiguous().unsqueeze(0)
        x = x + bias
        x = F.softmax(x, dim=-1)
        return x

test_model(AttnBiasSoftmaxTest(rpb_table, rpb_index, N, num_heads), "5. Attn + bias + softmax",
           input_shape=(100, num_heads, N, N))

# Test 6: Full attention with bias + matmul with V
class FullAttnWithBias(nn.Module):
    def __init__(self, table, index, N, num_heads, head_dim):
        super().__init__()
        self.table = nn.Parameter(table)
        self.register_buffer('index', index)
        self.N = N
        self.num_heads = num_heads
        self.head_dim = head_dim
    def forward(self, x):
        # x shape: (B, heads, N, N + head_dim) - attn scores concat with V
        attn_scores = x[:, :, :, :self.N]
        v = x[:, :, :, self.N:]

        flat_idx = self.index.view(-1)
        gathered = self.table[flat_idx]
        reshaped = gathered.view(self.N, self.N, -1)
        bias = reshaped.permute(2, 0, 1).contiguous().unsqueeze(0)

        attn = attn_scores + bias
        attn = F.softmax(attn, dim=-1)
        out = attn @ v
        return out

test_model(FullAttnWithBias(rpb_table, rpb_index, N, num_heads, 32),
           "6. Full attn with bias (attn @ v)",
           input_shape=(100, num_heads, N, N + 32))

# Test 7: Everything including transpose+reshape
class FullAttnComplete(nn.Module):
    def __init__(self, table, index, N, num_heads, head_dim, C):
        super().__init__()
        self.table = nn.Parameter(table)
        self.register_buffer('index', index)
        self.N = N
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.C = C
    def forward(self, x):
        B = x.shape[0]
        attn_scores = x[:, :, :, :self.N]
        v = x[:, :, :, self.N:]

        flat_idx = self.index.view(-1)
        gathered = self.table[flat_idx]
        reshaped = gathered.view(self.N, self.N, -1)
        bias = reshaped.permute(2, 0, 1).contiguous().unsqueeze(0)

        attn = attn_scores + bias
        attn = F.softmax(attn, dim=-1)
        out = attn @ v  # (B, heads, N, head_dim)
        out = out.transpose(1, 2).reshape(B, self.N, self.C)
        return out

test_model(FullAttnComplete(rpb_table, rpb_index, N, num_heads, 32, dim),
           "7. Complete attention with bias",
           input_shape=(100, num_heads, N, N + 32))

print("\n" + "="*60)
print("SUMMARY: Tracing relative position bias bug")
print("="*60)
