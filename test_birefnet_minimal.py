#!/usr/bin/env python3
"""Test minimal BiRefNet with random weights to see if architecture itself causes GPU divergence."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import coremltools as ct
import numpy as np
import tempfile
import sys
import os

# Add BiRefNet path
HF_CACHE_DIR = os.path.expanduser("~/.cache/huggingface/hub/models--ZhengPeng7--BiRefNet/snapshots/26e7919b869d089e5096e898c0492898f935604c")
sys.path.insert(0, HF_CACHE_DIR)

# Register deform conv
sys.path.insert(0, '/Users/zimski/projects/oss/coreml-deform-conv')
from convert_birefnet import register_deform_conv2d_decomposed
register_deform_conv2d_decomposed()

import re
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

exec(compile(birefnet_code, birefnet_path, 'exec'), globals())

def test_model(model, name, input_shape=(1, 3, 512, 512)):
    """Test a model on CPU vs GPU."""
    model.eval()
    x = torch.randn(*input_shape)

    print(f"\n{'='*60}")
    print(f"Testing: {name}")
    print(f"{'='*60}")

    print("Tracing...")
    with torch.no_grad():
        traced = torch.jit.trace(model, x, strict=False)

    print("Converting...")
    with tempfile.TemporaryDirectory() as tmpdir:
        mlmodel = ct.convert(
            traced,
            inputs=[ct.TensorType(name='image', shape=input_shape)],
            minimum_deployment_target=ct.target.iOS16,
            compute_precision=ct.precision.FLOAT32,
        )
        path = f'{tmpdir}/test.mlpackage'
        mlmodel.save(path)

        print("Loading models...")
        model_cpu = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_ONLY)
        model_gpu = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_AND_GPU)

        # Test with blob pattern
        blob = np.zeros(input_shape, dtype=np.float32)
        blob[:, :, 150:350, 150:350] = 1.0

        print("Running inference...")
        out_cpu = list(model_cpu.predict({'image': blob}).values())[0]
        out_gpu = list(model_gpu.predict({'image': blob}).values())[0]

        diff = np.abs(out_cpu - out_gpu).max()
        if out_cpu.std() > 0 and out_gpu.std() > 0:
            corr = np.corrcoef(out_cpu.flatten(), out_gpu.flatten())[0,1]
        else:
            corr = 1.0 if np.allclose(out_cpu, out_gpu) else 0.0

        print(f"CPU: [{out_cpu.min():.4f}, {out_cpu.max():.4f}], std={out_cpu.std():.4f}")
        print(f"GPU: [{out_gpu.min():.4f}, {out_gpu.max():.4f}], std={out_gpu.std():.4f}")
        print(f"Diff: {diff:.4f}, Corr: {corr:.4f}")

        status = "PASS" if corr > 0.9 else "FAIL"
        print(f"Result: {status}")

        return corr > 0.9


if __name__ == "__main__":
    # Load pretrained model
    print("Loading BiRefNet with PRETRAINED weights...")
    config = BiRefNetConfig()
    model = BiRefNet(config)
    weights = load_file(os.path.join(HF_CACHE_DIR, "model.safetensors"))
    model.load_state_dict(weights)
    model.eval()

    test_model(model, "BiRefNet (pretrained)")

    # Now test with randomized weights to see if it's the weights or architecture
    print("\n" + "="*60)
    print("Testing with RANDOMIZED weights...")
    print("="*60)

    # Randomize all weights
    for param in model.parameters():
        nn.init.normal_(param, mean=0, std=0.02)

    test_model(model, "BiRefNet (randomized weights)")
