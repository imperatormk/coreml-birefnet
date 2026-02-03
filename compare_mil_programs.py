#!/usr/bin/env python3
"""
Compare MIL programs from PyTorch trace vs direct MIL builder.

The bug triggers in PyTorch-traced models but NOT in direct MIL programs.
Let's see what's different in the generated MIL.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import coremltools as ct
from coremltools.converters.mil import Builder as mb
import numpy as np
import tempfile
import os


# ============================================================
# 1. PyTorch model that triggers the bug
# ============================================================
class PyTorchAttentionWithBias(nn.Module):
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


def print_mil_ops(prog, name):
    """Print all ops in a MIL program."""
    print(f"\n{'='*70}")
    print(f"MIL Program: {name}")
    print(f"{'='*70}")

    for fn_name, fn in prog.functions.items():
        print(f"\nFunction: {fn_name}")
        print(f"Operations ({len(fn.operations)}):")

        for i, op in enumerate(fn.operations):
            input_names = []
            for inp_name, inp in op.inputs.items():
                if hasattr(inp, 'name'):
                    input_names.append(f"{inp_name}={inp.name}")
                elif hasattr(inp, 'val'):
                    val = inp.val
                    if isinstance(val, np.ndarray):
                        input_names.append(f"{inp_name}=const{val.shape}")
                    else:
                        input_names.append(f"{inp_name}={val}")
                else:
                    input_names.append(f"{inp_name}=?")

            outputs = [f"{out.name}:{out.dtype}" for out in op.outputs]
            print(f"  {i:3d}. {op.op_type:20s} -> {outputs}")


def test_pytorch_model():
    """Test PyTorch model and print its MIL."""
    batch, seq, dim, heads = 4, 144, 192, 6

    print("="*70)
    print("Testing PyTorch-traced model on GPU")
    print("="*70)

    model = PyTorchAttentionWithBias(dim, heads, seq)
    model.eval()
    x = torch.randn(batch, seq, dim)
    with torch.no_grad():
        traced = torch.jit.trace(model, x)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, 'pytorch.mlpackage')
        mlmodel = ct.convert(
            traced,
            inputs=[ct.TensorType(name='x', shape=(batch, seq, dim))],
            minimum_deployment_target=ct.target.iOS16,
            compute_precision=ct.precision.FLOAT32,
        )

        # Print MIL program BEFORE saving
        print_mil_ops(mlmodel._mil_program, "PyTorch-traced")

        mlmodel.save(path)

        model_cpu = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_ONLY)
        model_gpu = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_AND_GPU)

        test_input = np.random.randn(batch, seq, dim).astype(np.float32)
        out_cpu = list(model_cpu.predict({'x': test_input}).values())[0]
        out_gpu = list(model_gpu.predict({'x': test_input}).values())[0]

        print(f"\n  CPU NaN: {np.isnan(out_cpu).sum()}")
        print(f"  GPU NaN: {np.isnan(out_gpu).sum()}")
        print(f"  Result: {'❌ BUG!' if np.isnan(out_gpu).sum() > 0 else '✅ OK'}")

    return mlmodel._mil_program


def test_direct_mil_simple():
    """Test a simple direct MIL program that matches the attention pattern."""
    batch, heads, seq = 4, 6, 144
    head_dim = 32

    print("\n" + "="*70)
    print("Testing Direct MIL: Simple add + softmax")
    print("="*70)

    # This is the EXACT pattern that should trigger the bug:
    # attn (B, H, N, N) + bias (1, H, N, N) -> softmax
    attn_bias = np.random.randn(1, heads, seq, seq).astype(np.float32) * 0.1

    @mb.program(input_specs=[mb.TensorSpec(shape=(batch, heads, seq, seq))])
    def prog(attn):
        bias = mb.const(val=attn_bias)
        attn_biased = mb.add(x=attn, y=bias)
        attn_sm = mb.softmax(x=attn_biased, axis=-1)
        return attn_sm

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, 'direct_simple.mlpackage')
        mlmodel = ct.convert(prog, compute_precision=ct.precision.FLOAT32)

        print_mil_ops(mlmodel._mil_program, "Direct MIL (add+softmax)")

        mlmodel.save(path)

        model_cpu = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_ONLY)
        model_gpu = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_AND_GPU)

        test_input = np.random.randn(batch, heads, seq, seq).astype(np.float32)
        out_cpu = list(model_cpu.predict({'attn': test_input}).values())[0]
        out_gpu = list(model_gpu.predict({'attn': test_input}).values())[0]

        print(f"\n  CPU NaN: {np.isnan(out_cpu).sum()}")
        print(f"  GPU NaN: {np.isnan(out_gpu).sum()}")
        print(f"  Result: {'❌ BUG!' if np.isnan(out_gpu).sum() > 0 else '✅ OK'}")

    return mlmodel._mil_program


def test_direct_mil_full_attention():
    """Test direct MIL with full Q @ K.T + bias -> softmax -> @ V pattern."""
    batch, heads, seq = 4, 6, 144
    head_dim = 32
    scale = np.float32(head_dim ** -0.5)

    print("\n" + "="*70)
    print("Testing Direct MIL: Full attention pattern")
    print("="*70)

    attn_bias = np.random.randn(1, heads, seq, seq).astype(np.float32) * 0.1

    @mb.program(input_specs=[
        mb.TensorSpec(shape=(batch, heads, seq, head_dim)),  # Q
        mb.TensorSpec(shape=(batch, heads, seq, head_dim)),  # K
        mb.TensorSpec(shape=(batch, heads, seq, head_dim)),  # V
    ])
    def prog(q, k, v):
        # Scale Q
        scale_const = mb.const(val=scale)
        q_scaled = mb.mul(x=q, y=scale_const)

        # K transpose: (B, heads, head_dim, seq)
        k_t = mb.transpose(x=k, perm=[0, 1, 3, 2])

        # Attention scores: Q @ K.T -> (B, heads, seq, seq)
        attn = mb.matmul(x=q_scaled, y=k_t)

        # Add bias
        bias = mb.const(val=attn_bias)
        attn_biased = mb.add(x=attn, y=bias)

        # Softmax
        attn_sm = mb.softmax(x=attn_biased, axis=-1)

        # Output: attn @ V -> (B, heads, seq, head_dim)
        out = mb.matmul(x=attn_sm, y=v)

        return out

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, 'direct_full.mlpackage')
        mlmodel = ct.convert(prog, compute_precision=ct.precision.FLOAT32)

        print_mil_ops(mlmodel._mil_program, "Direct MIL (full attention)")

        mlmodel.save(path)

        model_cpu = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_ONLY)
        model_gpu = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_AND_GPU)

        q_in = np.random.randn(batch, heads, seq, head_dim).astype(np.float32)
        k_in = np.random.randn(batch, heads, seq, head_dim).astype(np.float32)
        v_in = np.random.randn(batch, heads, seq, head_dim).astype(np.float32)

        out_cpu = list(model_cpu.predict({'q': q_in, 'k': k_in, 'v': v_in}).values())[0]
        out_gpu = list(model_gpu.predict({'q': q_in, 'k': k_in, 'v': v_in}).values())[0]

        print(f"\n  CPU NaN: {np.isnan(out_cpu).sum()}")
        print(f"  GPU NaN: {np.isnan(out_gpu).sum()}")
        print(f"  Result: {'❌ BUG!' if np.isnan(out_gpu).sum() > 0 else '✅ OK'}")

    return mlmodel._mil_program


def test_direct_mil_with_linear():
    """Test direct MIL with Linear -> reshape -> attention (closer to PyTorch)."""
    batch, seq, dim, heads = 4, 144, 192, 6
    head_dim = dim // heads
    scale = np.float32(head_dim ** -0.5)

    print("\n" + "="*70)
    print("Testing Direct MIL: Linear + reshape + attention")
    print("="*70)

    # Random weights
    qkv_weight = np.random.randn(dim, 3 * dim).astype(np.float32)  # (in_features, out_features)
    qkv_bias_param = np.random.randn(3 * dim).astype(np.float32)
    attn_bias = np.random.randn(1, heads, seq, seq).astype(np.float32) * 0.1

    @mb.program(input_specs=[mb.TensorSpec(shape=(batch, seq, dim))])
    def prog(x):
        # Linear projection
        w = mb.const(val=qkv_weight)
        b = mb.const(val=qkv_bias_param)
        qkv = mb.linear(x=x, weight=w, bias=b)  # (B, N, 3*dim)

        # Reshape to (B, N, 3, heads, head_dim)
        qkv_r = mb.reshape(x=qkv, shape=[batch, seq, 3, heads, head_dim])

        # Permute to (3, B, heads, N, head_dim)
        qkv_p = mb.transpose(x=qkv_r, perm=[2, 0, 3, 1, 4])

        # Split Q, K, V using slice
        q = mb.slice_by_index(x=qkv_p, begin=[0, 0, 0, 0, 0], end=[1, batch, heads, seq, head_dim])
        k = mb.slice_by_index(x=qkv_p, begin=[1, 0, 0, 0, 0], end=[2, batch, heads, seq, head_dim])
        v = mb.slice_by_index(x=qkv_p, begin=[2, 0, 0, 0, 0], end=[3, batch, heads, seq, head_dim])

        # Squeeze leading dim
        q = mb.squeeze(x=q, axes=[0])
        k = mb.squeeze(x=k, axes=[0])
        v = mb.squeeze(x=v, axes=[0])

        # Scale Q
        scale_const = mb.const(val=scale)
        q_scaled = mb.mul(x=q, y=scale_const)

        # K transpose
        k_t = mb.transpose(x=k, perm=[0, 1, 3, 2])

        # Attention scores
        attn = mb.matmul(x=q_scaled, y=k_t)

        # Add bias
        bias = mb.const(val=attn_bias)
        attn_biased = mb.add(x=attn, y=bias)

        # Softmax
        attn_sm = mb.softmax(x=attn_biased, axis=-1)

        # Output
        out = mb.matmul(x=attn_sm, y=v)

        # Transpose to (B, N, heads, head_dim)
        out_t = mb.transpose(x=out, perm=[0, 2, 1, 3])

        # Reshape to (B, N, dim)
        out_final = mb.reshape(x=out_t, shape=[batch, seq, dim])

        return out_final

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, 'direct_linear.mlpackage')
        mlmodel = ct.convert(prog, compute_precision=ct.precision.FLOAT32)

        print_mil_ops(mlmodel._mil_program, "Direct MIL (linear+attention)")

        mlmodel.save(path)

        model_cpu = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_ONLY)
        model_gpu = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_AND_GPU)

        test_input = np.random.randn(batch, seq, dim).astype(np.float32)
        out_cpu = list(model_cpu.predict({'x': test_input}).values())[0]
        out_gpu = list(model_gpu.predict({'x': test_input}).values())[0]

        print(f"\n  CPU NaN: {np.isnan(out_cpu).sum()}")
        print(f"  GPU NaN: {np.isnan(out_gpu).sum()}")
        print(f"  Result: {'❌ BUG!' if np.isnan(out_gpu).sum() > 0 else '✅ OK'}")

    return mlmodel._mil_program


if __name__ == "__main__":
    print("="*70)
    print("Comparing MIL programs: PyTorch-traced vs Direct MIL")
    print("="*70)

    pytorch_prog = test_pytorch_model()
    direct_simple = test_direct_mil_simple()
    direct_full = test_direct_mil_full_attention()
    direct_linear = test_direct_mil_with_linear()

    print("\n\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print("""
If PyTorch model triggers bug but Direct MIL doesn't, the difference is in:
1. Op fusion/optimization passes during conversion
2. Different op patterns generated by PyTorch frontend
3. Specific parameter shapes or dtypes

Compare the MIL programs above to find the difference.
""")
