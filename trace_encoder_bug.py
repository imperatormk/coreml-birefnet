#!/usr/bin/env python3
"""
Trace the GPU bug in the Swin encoder specifically.
We found that the encoder alone produces NaN on GPU!
"""

import torch
import torch.nn as nn
import coremltools as ct
import numpy as np
import tempfile
import os
import sys
import re

HF_CACHE_DIR = os.path.expanduser("~/.cache/huggingface/hub/models--ZhengPeng7--BiRefNet/snapshots/26e7919b869d089e5096e898c0492898f935604c")

# Setup path and register converter
sys.path.insert(0, HF_CACHE_DIR)
sys.path.insert(0, '/Users/zimski/projects/oss/coreml-deform-conv')

from convert_birefnet import register_deform_conv2d_decomposed
register_deform_conv2d_decomposed()

from safetensors.torch import load_file

# Load BiRefNet code and patch it (same as convert_birefnet.py)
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

# Execute into a separate namespace to avoid polluting globals
birefnet_namespace = {}
exec(compile(birefnet_code, birefnet_path, 'exec'), birefnet_namespace)

BiRefNet = birefnet_namespace['BiRefNet']
BiRefNetConfig = birefnet_namespace['BiRefNetConfig']


def test_model(model, name, input_shape=(1, 3, 512, 512), input_name='image'):
    """Test a model on CPU vs GPU."""
    print(f"\n{'='*60}")
    print(f"Testing: {name}")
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

        blob = np.zeros(input_shape, dtype=np.float32)
        if len(input_shape) == 4 and input_shape[2] >= 100:
            blob[:, :, 50:input_shape[2]-50, 50:input_shape[3]-50] = 1.0
        else:
            blob.fill(0.5)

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

# Get the Swin backbone
swin = model.bb

print(f"\nSwin backbone structure:")
print(f"  patch_embed: {type(swin.patch_embed).__name__}")
print(f"  layers: {len(swin.layers)} stages")
for i, layer in enumerate(swin.layers):
    print(f"    layer {i}: {len(layer.blocks)} blocks")

# Test 1: Just patch embedding
class PatchEmbedOnly(nn.Module):
    def __init__(self, swin):
        super().__init__()
        self.patch_embed = swin.patch_embed

    def forward(self, x):
        # patch_embed returns 4D: (B, C, Wh, Ww)
        return self.patch_embed(x)

test_model(PatchEmbedOnly(swin), "Patch embedding only")

# Test 2: Patch embed + first layer (2 blocks)
class PatchAndLayer0(nn.Module):
    def __init__(self, swin):
        super().__init__()
        self.patch_embed = swin.patch_embed
        self.layer0 = swin.layers[0]

    def forward(self, x):
        # patch_embed returns 4D: (B, C, Wh, Ww)
        x = self.patch_embed(x)
        Wh, Ww = x.size(2), x.size(3)
        # Flatten to (B, L, C) like SwinTransformer.forward does
        x = x.flatten(2).transpose(1, 2)
        # layer returns: x_out, H, W, x, Wh, Ww (6 values)
        x_out, H, W, x, Wh, Ww = self.layer0(x, Wh, Ww)
        return x_out

test_model(PatchAndLayer0(swin), "Patch + Layer0 (2 blocks)")

# Test 3: Patch embed + layers 0,1 (4 blocks)
class PatchAndLayers01(nn.Module):
    def __init__(self, swin):
        super().__init__()
        self.patch_embed = swin.patch_embed
        self.layer0 = swin.layers[0]
        self.layer1 = swin.layers[1]

    def forward(self, x):
        x = self.patch_embed(x)
        Wh, Ww = x.size(2), x.size(3)
        x = x.flatten(2).transpose(1, 2)
        x_out, H, W, x, Wh, Ww = self.layer0(x, Wh, Ww)
        x_out, H, W, x, Wh, Ww = self.layer1(x, Wh, Ww)
        return x_out

test_model(PatchAndLayers01(swin), "Patch + Layers 0,1 (4 blocks)")

# Test 4: First 3 layers (22 blocks)
class PatchAndLayers012(nn.Module):
    def __init__(self, swin):
        super().__init__()
        self.patch_embed = swin.patch_embed
        self.layers = nn.ModuleList([swin.layers[i] for i in range(3)])

    def forward(self, x):
        x = self.patch_embed(x)
        Wh, Ww = x.size(2), x.size(3)
        x = x.flatten(2).transpose(1, 2)
        for layer in self.layers:
            x_out, H, W, x, Wh, Ww = layer(x, Wh, Ww)
        return x_out

test_model(PatchAndLayers012(swin), "Patch + Layers 0,1,2 (22 blocks)")

# Test 5: All 4 layers (full encoder)
class FullEncoder(nn.Module):
    def __init__(self, swin):
        super().__init__()
        self.patch_embed = swin.patch_embed
        self.layers = swin.layers
        self.norm = getattr(swin, 'norm3', None)  # norm for last layer

    def forward(self, x):
        x = self.patch_embed(x)
        Wh, Ww = x.size(2), x.size(3)
        x = x.flatten(2).transpose(1, 2)
        for layer in self.layers:
            x_out, H, W, x, Wh, Ww = layer(x, Wh, Ww)
        if self.norm is not None:
            x_out = self.norm(x_out)
        return x_out

test_model(FullEncoder(swin), "Full encoder (24 blocks)")

print("\n" + "="*60)
print("SUMMARY")
print("="*60)
