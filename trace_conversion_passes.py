#!/usr/bin/env python3
"""
Trace CoreML conversion passes to find where the bug is introduced.

The PyTorch model triggers NaN but direct MIL doesn't.
This script tests:
1. Convert PyTorch WITHOUT optimization passes
2. Compare MIL before/after each pass
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import Program
from coremltools.converters.mil.converter import mil_convert
import numpy as np
import tempfile
import os


class MinimalBuggyAttention(nn.Module):
    """Minimal attention that triggers the CoreML GPU bug."""
    def __init__(self, dim=192, num_heads=6, seq_len=144):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, 3 * dim)
        self.attn_bias = nn.Parameter(torch.randn(1, num_heads, seq_len, seq_len) * 0.1)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q * self.scale) @ k.transpose(-2, -1)
        attn = attn + self.attn_bias
        attn = F.softmax(attn, dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return out


def test_model_on_gpu(mlmodel_or_path, inputs_dict):
    """Test a model on GPU and return NaN count."""
    with tempfile.TemporaryDirectory() as tmpdir:
        if isinstance(mlmodel_or_path, str):
            path = mlmodel_or_path
        else:
            path = os.path.join(tmpdir, 'model.mlpackage')
            mlmodel_or_path.save(path)

        model_cpu = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_ONLY)
        model_gpu = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_AND_GPU)

        out_cpu = list(model_cpu.predict(inputs_dict).values())[0]
        out_gpu = list(model_gpu.predict(inputs_dict).values())[0]

        cpu_nan = np.isnan(out_cpu).sum()
        gpu_nan = np.isnan(out_gpu).sum()

        return cpu_nan, gpu_nan


def print_mil_program_ops(prog):
    """Print ops in a MIL program."""
    for fn_name, fn in prog.functions.items():
        print(f"  Function {fn_name}: {len(fn.operations)} ops")
        for i, op in enumerate(list(fn.operations)[:30]):  # First 30
            outputs = [f"{out.name}" for out in op.outputs]
            print(f"    {i:3d}. {op.op_type:20s} -> {outputs[0] if outputs else '?'}")
        if len(fn.operations) > 30:
            print(f"    ... and {len(fn.operations) - 30} more ops")


def test_with_different_pass_pipelines():
    """Test conversion with different pass pipelines."""
    batch, seq, dim, heads = 4, 144, 192, 6

    model = MinimalBuggyAttention(dim, heads, seq)
    model.eval()

    x = torch.randn(batch, seq, dim)
    with torch.no_grad():
        traced = torch.jit.trace(model, x)

    test_input = np.random.randn(batch, seq, dim).astype(np.float32)

    print("="*70)
    print("Test 1: Normal conversion (all passes)")
    print("="*70)

    mlmodel_normal = ct.convert(
        traced,
        inputs=[ct.TensorType(name='x', shape=(batch, seq, dim))],
        minimum_deployment_target=ct.target.iOS16,
        compute_precision=ct.precision.FLOAT32,
    )

    print("\nMIL after all passes:")
    print_mil_program_ops(mlmodel_normal._mil_program)

    cpu_nan, gpu_nan = test_model_on_gpu(mlmodel_normal, {'x': test_input})
    print(f"\n  CPU NaN: {cpu_nan}, GPU NaN: {gpu_nan}")
    print(f"  Result: {'❌ BUG!' if gpu_nan > 0 else '✅ OK'}")

    print("\n" + "="*70)
    print("Test 2: Skip optimization passes")
    print("="*70)

    # Use pass_pipeline to skip certain passes
    mlmodel_no_opt = ct.convert(
        traced,
        inputs=[ct.TensorType(name='x', shape=(batch, seq, dim))],
        minimum_deployment_target=ct.target.iOS16,
        compute_precision=ct.precision.FLOAT32,
        pass_pipeline=ct.PassPipeline.EMPTY,  # No passes
    )

    print("\nMIL with no passes:")
    print_mil_program_ops(mlmodel_no_opt._mil_program)

    cpu_nan, gpu_nan = test_model_on_gpu(mlmodel_no_opt, {'x': test_input})
    print(f"\n  CPU NaN: {cpu_nan}, GPU NaN: {gpu_nan}")
    print(f"  Result: {'❌ BUG!' if gpu_nan > 0 else '✅ OK'}")

    print("\n" + "="*70)
    print("Test 3: Default passes only (no backend-specific)")
    print("="*70)

    mlmodel_default = ct.convert(
        traced,
        inputs=[ct.TensorType(name='x', shape=(batch, seq, dim))],
        minimum_deployment_target=ct.target.iOS16,
        compute_precision=ct.precision.FLOAT32,
        pass_pipeline=ct.PassPipeline.DEFAULT,
    )

    print("\nMIL with default passes:")
    print_mil_program_ops(mlmodel_default._mil_program)

    cpu_nan, gpu_nan = test_model_on_gpu(mlmodel_default, {'x': test_input})
    print(f"\n  CPU NaN: {cpu_nan}, GPU NaN: {gpu_nan}")
    print(f"  Result: {'❌ BUG!' if gpu_nan > 0 else '✅ OK'}")


def inspect_available_passes():
    """Inspect what optimization passes are available."""
    print("\n" + "="*70)
    print("Available CoreML optimization passes")
    print("="*70)

    # Get available pipelines
    print("\nPassPipeline options:")
    for attr in dir(ct.PassPipeline):
        if not attr.startswith('_'):
            print(f"  {attr}")

    # Check if we can get individual passes
    print("\nDefault pipeline passes:")
    default_pipeline = ct.PassPipeline.DEFAULT
    for p in default_pipeline.passes[:30]:
        print(f"  {p}")
    if len(default_pipeline.passes) > 30:
        print(f"  ... and {len(default_pipeline.passes) - 30} more")


if __name__ == "__main__":
    inspect_available_passes()
    test_with_different_pass_pipelines()
