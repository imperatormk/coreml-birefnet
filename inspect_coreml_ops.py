#!/usr/bin/env python3
"""
Inspect the actual CoreML MIL ops generated for the buggy attention pattern.
We want to see exactly what ops CoreML generates and which one causes NaN.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import coremltools as ct
from coremltools.converters.mil import Builder as mb
import numpy as np
import tempfile
import os


class BuggyAttention(nn.Module):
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


def inspect_mlmodel(model_path):
    """Inspect the MIL ops in a CoreML model."""
    spec = ct.utils.load_spec(model_path)

    print("=" * 70)
    print("CoreML Model Inspection")
    print("=" * 70)

    # Get the ML Program
    prog = spec.mlProgram

    # Find the main function
    main_fn = prog.functions['main']

    # Get the block
    for block_name in main_fn.block_specializations:
        block = main_fn.block_specializations[block_name]
        print(f"\nBlock: {block_name}")
        print(f"Total ops: {len(block.operations)}")

        # Count op types
        op_counts = {}
        for op in block.operations:
            op_type = op.type
            op_counts[op_type] = op_counts.get(op_type, 0) + 1

        print("\nOp counts:")
        for op_type, count in sorted(op_counts.items(), key=lambda x: -x[1]):
            print(f"  {op_type}: {count}")

        print("\nOp sequence (first 50 ops):")
        for i, op in enumerate(block.operations[:50]):
            outputs_str = ", ".join([out.name for out in op.outputs])
            print(f"  {i:3d}. {op.type:20s} -> {outputs_str}")

        # Find softmax ops
        print("\nSoftmax operations:")
        for i, op in enumerate(block.operations):
            if op.type == 'softmax':
                print(f"  Op {i}: softmax")
                print(f"    Inputs: {[inp.name for inp in op.inputs.values()]}")
                print(f"    Outputs: {[out.name for out in op.outputs]}")

        # Find add ops near softmax
        print("\nAdd operations:")
        for i, op in enumerate(block.operations):
            if op.type == 'add':
                print(f"  Op {i}: add -> {[out.name for out in op.outputs]}")

        break


def create_and_inspect():
    """Create the buggy model and inspect its MIL representation."""

    batch, seq, dim, heads = 4, 144, 192, 6

    model = BuggyAttention(dim, heads, seq)
    model.eval()

    x = torch.randn(batch, seq, dim)

    with torch.no_grad():
        traced = torch.jit.trace(model, x)

    # Convert with verbose output
    print("Converting to CoreML...")
    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name='x', shape=(batch, seq, dim))],
        minimum_deployment_target=ct.target.iOS16,
        compute_precision=ct.precision.FLOAT32,
    )

    # Save and inspect
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, 'model.mlpackage')
        mlmodel.save(path)

        inspect_mlmodel(path)

        # Also print the MIL program
        print("\n" + "=" * 70)
        print("MIL Program (text representation)")
        print("=" * 70)

        # Get MIL from the converted model
        print(mlmodel._mil_program)


def test_individual_mil_ops():
    """Test if we can isolate the bug to specific MIL ops."""

    print("\n" + "=" * 70)
    print("Testing individual MIL op patterns")
    print("=" * 70)

    batch, heads, seq = 4, 6, 144

    # Test 1: Just add + softmax (the core pattern)
    @mb.program(input_specs=[mb.TensorSpec(shape=(batch, heads, seq, seq))])
    def add_softmax_prog(x):
        bias = mb.const(val=np.random.randn(1, heads, seq, seq).astype(np.float32) * 0.1)
        added = mb.add(x=x, y=bias)
        result = mb.softmax(x=added, axis=-1)
        return result

    print("\nTest 1: add + softmax")
    mlmodel = ct.convert(add_softmax_prog, compute_precision=ct.precision.FLOAT32)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, 'test.mlpackage')
        mlmodel.save(path)

        model_cpu = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_ONLY)
        model_gpu = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_AND_GPU)

        test_input = np.random.randn(batch, heads, seq, seq).astype(np.float32)

        out_cpu = list(model_cpu.predict({'x': test_input}).values())[0]
        out_gpu = list(model_gpu.predict({'x': test_input}).values())[0]

        nan_count = np.isnan(out_gpu).sum()
        print(f"  CPU NaN: {np.isnan(out_cpu).sum()}")
        print(f"  GPU NaN: {nan_count}")
        print(f"  Result: {'❌ BUG!' if nan_count > 0 else '✅ OK'}")

    # Test 2: Just softmax (no add)
    @mb.program(input_specs=[mb.TensorSpec(shape=(batch, heads, seq, seq))])
    def softmax_only_prog(x):
        result = mb.softmax(x=x, axis=-1)
        return result

    print("\nTest 2: softmax only (no add)")
    mlmodel = ct.convert(softmax_only_prog, compute_precision=ct.precision.FLOAT32)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, 'test.mlpackage')
        mlmodel.save(path)

        model_cpu = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_ONLY)
        model_gpu = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_AND_GPU)

        test_input = np.random.randn(batch, heads, seq, seq).astype(np.float32)

        out_cpu = list(model_cpu.predict({'x': test_input}).values())[0]
        out_gpu = list(model_gpu.predict({'x': test_input}).values())[0]

        nan_count = np.isnan(out_gpu).sum()
        print(f"  CPU NaN: {np.isnan(out_cpu).sum()}")
        print(f"  GPU NaN: {nan_count}")
        print(f"  Result: {'❌ BUG!' if nan_count > 0 else '✅ OK'}")

    # Test 3: matmul + add + softmax (closer to attention)
    @mb.program(input_specs=[
        mb.TensorSpec(shape=(batch, heads, seq, 32)),  # Q
        mb.TensorSpec(shape=(batch, heads, seq, 32)),  # K
    ])
    def matmul_add_softmax_prog(q, k):
        # Q @ K.T
        k_t = mb.transpose(x=k, perm=[0, 1, 3, 2])
        attn = mb.matmul(x=q, y=k_t)
        # Scale
        scale = mb.const(val=np.float32(0.1767767))
        attn_scaled = mb.mul(x=attn, y=scale)
        # Add bias
        bias = mb.const(val=np.random.randn(1, heads, seq, seq).astype(np.float32) * 0.1)
        attn_biased = mb.add(x=attn_scaled, y=bias)
        # Softmax
        result = mb.softmax(x=attn_biased, axis=-1)
        return result

    print("\nTest 3: matmul + scale + add + softmax")
    mlmodel = ct.convert(matmul_add_softmax_prog, compute_precision=ct.precision.FLOAT32)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, 'test.mlpackage')
        mlmodel.save(path)

        model_cpu = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_ONLY)
        model_gpu = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_AND_GPU)

        q_input = np.random.randn(batch, heads, seq, 32).astype(np.float32)
        k_input = np.random.randn(batch, heads, seq, 32).astype(np.float32)

        out_cpu = list(model_cpu.predict({'q': q_input, 'k': k_input}).values())[0]
        out_gpu = list(model_gpu.predict({'q': q_input, 'k': k_input}).values())[0]

        nan_count = np.isnan(out_gpu).sum()
        print(f"  CPU NaN: {np.isnan(out_cpu).sum()}")
        print(f"  GPU NaN: {nan_count}")
        print(f"  Result: {'❌ BUG!' if nan_count > 0 else '✅ OK'}")


if __name__ == "__main__":
    create_and_inspect()
    test_individual_mil_ops()
