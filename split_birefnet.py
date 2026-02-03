#!/usr/bin/env python3
"""Split BiRefNet into encoder and decoder to find GPU divergence."""

import torch
import torch.nn as nn
import coremltools as ct
import numpy as np
import tempfile
import os
import sys

# Use the same loading trick as convert_birefnet.py
HF_CACHE_DIR = os.path.expanduser("~/.cache/huggingface/hub/models--ZhengPeng7--BiRefNet/snapshots/26e7919b869d089e5096e898c0492898f935604c")
sys.path.insert(0, HF_CACHE_DIR)

# Register deform conv converter
sys.path.insert(0, '/Users/zimski/projects/oss/coreml-deform-conv')
from convert_birefnet import register_deform_conv2d_decomposed
register_deform_conv2d_decomposed()

import re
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

exec(compile(birefnet_code, birefnet_path, 'exec'), globals())

print("Loading BiRefNet...")
config = BiRefNetConfig()
model = BiRefNet(config)
weights = load_file(os.path.join(HF_CACHE_DIR, "model.safetensors"))
model.load_state_dict(weights)
model.eval()

print("\nBiRefNet children:")
for name, child in model.named_children():
    print(f"  {name}: {type(child).__name__}")

# Create encoder-only wrapper
class EncoderOnly(nn.Module):
    def __init__(self, full_model):
        super().__init__()
        self.bb = full_model.bb  # backbone

    def forward(self, x):
        return self.bb(x)[-1]  # Return last feature map

# Create decoder-only wrapper (takes encoder output)
class DecoderOnly(nn.Module):
    def __init__(self, full_model):
        super().__init__()
        self.squeeze_module = full_model.squeeze_module
        self.decoder = full_model.decoder
        self.lateral_cfgs = full_model.lateral_cfgs

    def forward(self, encoder_features):
        # encoder_features is the output from bb (backbone)
        x = self.squeeze_module(encoder_features)
        # decoder expects list of features, we only have the last one
        # This is simplified - real decoder uses multi-scale
        return x

def test_module(module, input_shape, name):
    """Convert and test a module on CPU vs GPU."""
    module.eval()
    x = torch.randn(*input_shape)

    with torch.no_grad():
        traced = torch.jit.trace(module, x, strict=False)

    with tempfile.TemporaryDirectory() as tmpdir:
        mlmodel = ct.convert(
            traced,
            inputs=[ct.TensorType(name='x', shape=input_shape)],
            minimum_deployment_target=ct.target.iOS16,
        )
        path = os.path.join(tmpdir, 'test.mlpackage')
        mlmodel.save(path)

        # Test with normalized image-like input
        test_input = np.random.randn(*input_shape).astype(np.float32)

        model_cpu = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_ONLY)
        model_gpu = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_AND_GPU)

        out_cpu = list(model_cpu.predict({'x': test_input}).values())[0]
        out_gpu = list(model_gpu.predict({'x': test_input}).values())[0]

        max_diff = np.abs(out_cpu - out_gpu).max()
        corr = np.corrcoef(out_cpu.flatten(), out_gpu.flatten())[0,1]
        cpu_pos = (out_cpu > 0).sum()
        gpu_pos = (out_gpu > 0).sum()

        print(f"\n{name}:")
        print(f"  CPU: range=[{out_cpu.min():.4f}, {out_cpu.max():.4f}], +ve={cpu_pos}")
        print(f"  GPU: range=[{out_gpu.min():.4f}, {out_gpu.max():.4f}], +ve={gpu_pos}")
        print(f"  Max diff: {max_diff:.4f}, Correlation: {corr:.4f}")

        if gpu_pos == 0 and cpu_pos > 1000:
            print("  *** BUG FOUND: GPU all-negative! ***")
            return True
        return False

# Test encoder only
print("\n" + "="*60)
print("Testing Encoder (Swin backbone) only")
print("="*60)

encoder = EncoderOnly(model)
bug_in_encoder = test_module(encoder, (1, 3, 512, 512), "Encoder (bb)")

# Test squeeze module
print("\n" + "="*60)
print("Testing Squeeze module only")
print("="*60)

class SqueezeOnly(nn.Module):
    def __init__(self, full_model):
        super().__init__()
        self.squeeze_module = full_model.squeeze_module

    def forward(self, x):
        return self.squeeze_module(x)

squeeze = SqueezeOnly(model)
# Squeeze expects output from backbone - shape depends on backbone
# For Swin with 512x512 input, last feature is typically [B, C, H/32, W/32] = [1, 768, 16, 16]
bug_in_squeeze = test_module(squeeze, (1, 768, 16, 16), "Squeeze module")

# Now let's test each unique op type
print("\n" + "="*60)
print("Testing individual op types")
print("="*60)

# Test gather
class GatherTest(nn.Module):
    def forward(self, x):
        # Simple gather-like operation
        B, C, H, W = x.shape
        indices = torch.arange(C, device=x.device) % (C // 2)
        indices = indices.view(1, C, 1, 1).expand(B, C, H, W)
        return torch.gather(x, 1, indices)

gather_model = GatherTest()
test_module(gather_model, (1, 64, 32, 32), "Gather op")

# Test scatter
class ScatterTest(nn.Module):
    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.zeros(B, C*2, H, W, device=x.device)
        indices = torch.arange(C, device=x.device).view(1, C, 1, 1).expand(B, C, H, W)
        return out.scatter_(1, indices, x)

# scatter_model = ScatterTest()
# test_module(scatter_model, (1, 64, 32, 32), "Scatter op")

print("\n" + "="*60)
print("Done!")
print("="*60)
