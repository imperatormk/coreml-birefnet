#!/usr/bin/env python3
"""
Trace the CoreML GPU bug by surgically testing parts of BiRefNet.

Strategy:
1. Analyze the op structure of BiRefNet
2. Create partial models by truncating at different points
3. Find the exact point where GPU divergence starts
"""

import coremltools as ct
from coremltools.models import MLModel
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import Program, Function
import numpy as np
import tempfile
import os


def analyze_model(model_path):
    """Analyze the op structure of a CoreML model."""
    print(f"Analyzing: {model_path}")
    spec = ct.utils.load_spec(model_path)

    # Find the right block
    block = None
    for block_name in spec.mlProgram.functions['main'].block_specializations:
        block = spec.mlProgram.functions['main'].block_specializations[block_name]
        print(f"Using block: {block_name}")
        break

    ops = list(block.operations)
    print(f"Total ops: {len(ops)}")

    # Count op types
    op_counts = {}
    for op in ops:
        op_counts[op.type] = op_counts.get(op.type, 0) + 1

    print("\nOp counts:")
    for op_type, count in sorted(op_counts.items(), key=lambda x: -x[1])[:15]:
        print(f"  {op_type}: {count}")

    # Find op type positions
    op_positions = {}
    for i, op in enumerate(ops):
        if op.type not in op_positions:
            op_positions[op.type] = []
        op_positions[op.type].append(i)

    print("\nOp types and positions:")
    for op_type, positions in sorted(op_positions.items(), key=lambda x: x[1][0]):
        print(f"  {op_type}: first={positions[0]}, last={positions[-1]}, count={len(positions)}")

    return ops, op_positions


def test_cpu_vs_gpu(model_path, input_name='image', input_shape=(1, 3, 512, 512)):
    """Test CPU vs GPU for a CoreML model."""
    blob = np.zeros(input_shape, dtype=np.float32)
    blob[:, :, 150:350, 150:350] = 1.0

    model_cpu = ct.models.MLModel(model_path, compute_units=ct.ComputeUnit.CPU_ONLY)
    model_gpu = ct.models.MLModel(model_path, compute_units=ct.ComputeUnit.CPU_AND_GPU)

    out_cpu = list(model_cpu.predict({input_name: blob}).values())[0]
    out_gpu = list(model_gpu.predict({input_name: blob}).values())[0]

    diff = np.abs(out_cpu - out_gpu).max()
    if out_cpu.std() > 1e-6 and out_gpu.std() > 1e-6:
        corr = np.corrcoef(out_cpu.flatten(), out_gpu.flatten())[0, 1]
    else:
        corr = 1.0 if np.allclose(out_cpu, out_gpu) else 0.0

    return {
        'diff': diff,
        'corr': corr,
        'cpu_std': out_cpu.std(),
        'gpu_std': out_gpu.std(),
        'cpu_range': (out_cpu.min(), out_cpu.max()),
        'gpu_range': (out_gpu.min(), out_gpu.max()),
        'pass': corr > 0.9
    }


def find_divergence_point():
    """
    Binary search to find where GPU divergence starts.

    Idea: The model has distinct phases:
    - Encoder (Swin): ops 0-5200 (layer_norm, linear, matmul, softmax, gelu, gather)
    - Decoder: ops 5200+ (resample, concat, conv, relu, sigmoid)

    Test each phase separately.
    """
    print("="*60)
    print("Finding GPU divergence point")
    print("="*60)

    # First, let's test the encoder-only vs decoder-only
    # by creating wrapper models

    import torch
    import torch.nn as nn
    import sys
    import os

    HF_CACHE_DIR = os.path.expanduser("~/.cache/huggingface/hub/models--ZhengPeng7--BiRefNet/snapshots/26e7919b869d089e5096e898c0492898f935604c")
    sys.path.insert(0, HF_CACHE_DIR)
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

    print("\nLoading BiRefNet...")
    config = BiRefNetConfig()
    model = BiRefNet(config)
    weights = load_file(os.path.join(HF_CACHE_DIR, "model.safetensors"))
    model.load_state_dict(weights)
    model.eval()

    # Test 1: Encoder only (Swin backbone)
    print("\n" + "="*60)
    print("Test 1: Encoder only (Swin backbone)")
    print("="*60)

    class EncoderOnly(nn.Module):
        def __init__(self, full_model):
            super().__init__()
            self.bb = full_model.bb

        def forward(self, x):
            features = self.bb(x)
            # Return just the last feature map
            return features[-1]

    encoder = EncoderOnly(model)
    encoder.eval()

    x = torch.randn(1, 3, 512, 512)
    with torch.no_grad():
        traced = torch.jit.trace(encoder, x, strict=False)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, 'encoder.mlpackage')
        mlmodel = ct.convert(
            traced,
            inputs=[ct.TensorType(name='image', shape=(1, 3, 512, 512))],
            minimum_deployment_target=ct.target.iOS16,
            compute_precision=ct.precision.FLOAT32,
        )
        mlmodel.save(path)

        result = test_cpu_vs_gpu(path)
        status = "PASS" if result['pass'] else "FAIL"
        print(f"  Result: {status}")
        print(f"  Diff: {result['diff']:.4f}, Corr: {result['corr']:.4f}")
        print(f"  CPU std: {result['cpu_std']:.4f}, GPU std: {result['gpu_std']:.4f}")

    # Test 2: Squeeze module only
    print("\n" + "="*60)
    print("Test 2: Squeeze module only")
    print("="*60)

    class SqueezeOnly(nn.Module):
        def __init__(self, full_model):
            super().__init__()
            self.squeeze_module = full_model.squeeze_module

        def forward(self, x):
            return self.squeeze_module(x)

    squeeze = SqueezeOnly(model)
    squeeze.eval()

    # Squeeze expects [B, 768, 16, 16] input (last encoder feature)
    x = torch.randn(1, 768, 16, 16)
    with torch.no_grad():
        traced = torch.jit.trace(squeeze, x, strict=False)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, 'squeeze.mlpackage')
        mlmodel = ct.convert(
            traced,
            inputs=[ct.TensorType(name='image', shape=(1, 768, 16, 16))],
            minimum_deployment_target=ct.target.iOS16,
            compute_precision=ct.precision.FLOAT32,
        )
        mlmodel.save(path)

        result = test_cpu_vs_gpu(path, input_shape=(1, 768, 16, 16))
        status = "PASS" if result['pass'] else "FAIL"
        print(f"  Result: {status}")
        print(f"  Diff: {result['diff']:.4f}, Corr: {result['corr']:.4f}")
        print(f"  CPU std: {result['cpu_std']:.4f}, GPU std: {result['gpu_std']:.4f}")

    # Test 3: Encoder + Squeeze
    print("\n" + "="*60)
    print("Test 3: Encoder + Squeeze")
    print("="*60)

    class EncoderAndSqueeze(nn.Module):
        def __init__(self, full_model):
            super().__init__()
            self.bb = full_model.bb
            self.squeeze_module = full_model.squeeze_module

        def forward(self, x):
            features = self.bb(x)
            return self.squeeze_module(features[-1])

    enc_squeeze = EncoderAndSqueeze(model)
    enc_squeeze.eval()

    x = torch.randn(1, 3, 512, 512)
    with torch.no_grad():
        traced = torch.jit.trace(enc_squeeze, x, strict=False)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, 'enc_squeeze.mlpackage')
        mlmodel = ct.convert(
            traced,
            inputs=[ct.TensorType(name='image', shape=(1, 3, 512, 512))],
            minimum_deployment_target=ct.target.iOS16,
            compute_precision=ct.precision.FLOAT32,
        )
        mlmodel.save(path)

        result = test_cpu_vs_gpu(path)
        status = "PASS" if result['pass'] else "FAIL"
        print(f"  Result: {status}")
        print(f"  Diff: {result['diff']:.4f}, Corr: {result['corr']:.4f}")
        print(f"  CPU std: {result['cpu_std']:.4f}, GPU std: {result['gpu_std']:.4f}")

    # Test 4: Full model
    print("\n" + "="*60)
    print("Test 4: Full BiRefNet")
    print("="*60)

    result = test_cpu_vs_gpu('BiRefNet_gpu.mlpackage')
    status = "PASS" if result['pass'] else "FAIL"
    print(f"  Result: {status}")
    print(f"  Diff: {result['diff']:.4f}, Corr: {result['corr']:.4f}")
    print(f"  CPU std: {result['cpu_std']:.4f}, GPU std: {result['gpu_std']:.4f}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "--analyze":
        analyze_model("BiRefNet_gpu.mlpackage")
    else:
        find_divergence_point()
