#!/usr/bin/env python3
"""
Trace the GPU bug in Layer 0 specifically.
Layer 0 has 2 Swin transformer blocks. We test components individually.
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

# Load BiRefNet code and patch it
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

# Get actual dimensions from the model
dim = block0.dim  # 96 for layer 0
window_size = layer0.window_size  # 12
num_heads = block0.attn.num_heads  # 3

print(f"\nLayer 0 params:")
print(f"  dim: {dim}")
print(f"  window_size: {window_size}")
print(f"  num_heads: {num_heads}")
print(f"  blocks: {len(layer0.blocks)}")
for i, blk in enumerate(layer0.blocks):
    print(f"    block {i}: shift_size={blk.shift_size}")

# For 512x512 image with patch_size=4: H=W=128
H, W = 128, 128
L = H * W  # 16384
num_windows = (H // window_size) * (W // window_size)  # ~113 windows

print(f"\nDerived shapes:")
print(f"  H, W: {H}, {W}")
print(f"  L (seq len): {L}")
print(f"  num_windows: {num_windows}")

# ============================================================
# Test individual components
# ============================================================

# Test 1: LayerNorm
class LayerNormTest(nn.Module):
    def __init__(self, ln):
        super().__init__()
        self.ln = ln
    def forward(self, x):
        return self.ln(x)

test_model(LayerNormTest(block0.norm1), "LayerNorm", input_shape=(1, L, dim))

# Test 2: QKV Linear
class QKVTest(nn.Module):
    def __init__(self, qkv):
        super().__init__()
        self.qkv = qkv
    def forward(self, x):
        return self.qkv(x)

test_model(QKVTest(block0.attn.qkv), "QKV Linear", input_shape=(num_windows, window_size*window_size, dim))

# Test 3: Attention output projection
class ProjTest(nn.Module):
    def __init__(self, proj):
        super().__init__()
        self.proj = proj
    def forward(self, x):
        return self.proj(x)

test_model(ProjTest(block0.attn.proj), "Attention Proj", input_shape=(num_windows, window_size*window_size, dim))

# Test 4: MLP
class MLPTest(nn.Module):
    def __init__(self, mlp):
        super().__init__()
        self.mlp = mlp
    def forward(self, x):
        return self.mlp(x)

test_model(MLPTest(block0.mlp), "MLP", input_shape=(1, L, dim))

# Test 5: Full WindowAttention (no mask)
class WindowAttnTest(nn.Module):
    def __init__(self, attn):
        super().__init__()
        self.attn = attn
    def forward(self, x):
        return self.attn(x, mask=None)

test_model(WindowAttnTest(block0.attn), "WindowAttention", input_shape=(num_windows, window_size*window_size, dim))

# Test 6: Full Block 0 (no shift)
class FullBlockTest(nn.Module):
    def __init__(self, block, H, W):
        super().__init__()
        self.block = block
        self.block.H = H
        self.block.W = W
    def forward(self, x):
        return self.block(x, None)

test_model(FullBlockTest(block0, H, W), "Full Block 0 (no shift)", input_shape=(1, L, dim))

# Test 7: Full Block 1 (with shift)
block1 = layer0.blocks[1]
test_model(FullBlockTest(block1, H, W), "Full Block 1 (shifted)", input_shape=(1, L, dim))

# Test 8: Both blocks in sequence
class TwoBlocksTest(nn.Module):
    def __init__(self, b0, b1, H, W):
        super().__init__()
        self.b0 = b0
        self.b1 = b1
        self.b0.H = H
        self.b0.W = W
        self.b1.H = H
        self.b1.W = W
    def forward(self, x):
        x = self.b0(x, None)
        x = self.b1(x, None)
        return x

test_model(TwoBlocksTest(layer0.blocks[0], layer0.blocks[1], H, W), "Block 0 + Block 1", input_shape=(1, L, dim))

print("\n" + "="*60)
print("SUMMARY: Looking for where NaN starts")
print("="*60)
