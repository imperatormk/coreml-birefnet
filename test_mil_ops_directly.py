#!/usr/bin/env python3
"""
Test CoreML MIL ops directly to find the exact GPU bug.
"""

import coremltools as ct
from coremltools.converters.mil import Builder as mb
import numpy as np
import tempfile
import os


def test_mil_program(name, prog, inputs_dict):
    """Test a MIL program on CPU vs GPU."""
    print(f"\n{'='*60}")
    print(f"Testing: {name}")
    print(f"{'='*60}")

    mlmodel = ct.convert(prog, compute_precision=ct.precision.FLOAT32)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, 'test.mlpackage')
        mlmodel.save(path)

        model_cpu = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_ONLY)
        model_gpu = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_AND_GPU)

        out_cpu = list(model_cpu.predict(inputs_dict).values())[0]
        out_gpu = list(model_gpu.predict(inputs_dict).values())[0]

        cpu_nan = np.isnan(out_cpu).sum()
        gpu_nan = np.isnan(out_gpu).sum()

        print(f"  Shape: {out_gpu.shape}")
        print(f"  CPU NaN: {cpu_nan}")
        print(f"  GPU NaN: {gpu_nan}")

        if gpu_nan > 0:
            print(f"  ❌ GPU BUG! {gpu_nan}/{out_gpu.size} NaN values")
            # Find where NaN occurs
            nan_indices = np.argwhere(np.isnan(out_gpu))
            print(f"  First NaN locations: {nan_indices[:5].tolist()}")
            return True
        else:
            diff = np.abs(out_cpu - out_gpu).max()
            print(f"  ✅ OK (max diff: {diff:.6f})")
            return False


# Test dimensions
B, H, N, D = 4, 6, 144, 32  # batch, heads, seq, head_dim

print("="*70)
print("Testing CoreML MIL ops directly")
print(f"Dimensions: B={B}, H={H}, N={N}, D={D}")
print("="*70)

# ============================================================
# Test 1: Just softmax
# ============================================================
@mb.program(input_specs=[mb.TensorSpec(shape=(B, H, N, N))])
def prog_softmax(x):
    return mb.softmax(x=x, axis=-1)

test_mil_program(
    "1. Softmax only",
    prog_softmax,
    {'x': np.random.randn(B, H, N, N).astype(np.float32)}
)

# ============================================================
# Test 2: Add (broadcast) + softmax
# ============================================================
@mb.program(input_specs=[mb.TensorSpec(shape=(B, H, N, N))])
def prog_add_softmax(x):
    bias = mb.const(val=np.random.randn(1, H, N, N).astype(np.float32) * 0.1)
    y = mb.add(x=x, y=bias)
    return mb.softmax(x=y, axis=-1)

test_mil_program(
    "2. Add (broadcast 1,H,N,N) + softmax",
    prog_add_softmax,
    {'x': np.random.randn(B, H, N, N).astype(np.float32)}
)

# ============================================================
# Test 3: Add with same-shape const + softmax
# ============================================================
@mb.program(input_specs=[mb.TensorSpec(shape=(B, H, N, N))])
def prog_add_same_shape_softmax(x):
    bias = mb.const(val=np.random.randn(B, H, N, N).astype(np.float32) * 0.1)
    y = mb.add(x=x, y=bias)
    return mb.softmax(x=y, axis=-1)

test_mil_program(
    "3. Add (same shape B,H,N,N) + softmax",
    prog_add_same_shape_softmax,
    {'x': np.random.randn(B, H, N, N).astype(np.float32)}
)

# ============================================================
# Test 4: Matmul + add + softmax
# ============================================================
@mb.program(input_specs=[
    mb.TensorSpec(shape=(B, H, N, D)),  # Q
    mb.TensorSpec(shape=(B, H, N, D)),  # K
])
def prog_matmul_add_softmax(q, k):
    k_t = mb.transpose(x=k, perm=[0, 1, 3, 2])
    attn = mb.matmul(x=q, y=k_t)
    bias = mb.const(val=np.random.randn(1, H, N, N).astype(np.float32) * 0.1)
    attn_b = mb.add(x=attn, y=bias)
    return mb.softmax(x=attn_b, axis=-1)

test_mil_program(
    "4. Matmul + add + softmax",
    prog_matmul_add_softmax,
    {
        'q': np.random.randn(B, H, N, D).astype(np.float32),
        'k': np.random.randn(B, H, N, D).astype(np.float32),
    }
)

# ============================================================
# Test 5: Matmul + scale + add + softmax (full attention pattern)
# ============================================================
@mb.program(input_specs=[
    mb.TensorSpec(shape=(B, H, N, D)),
    mb.TensorSpec(shape=(B, H, N, D)),
])
def prog_full_attn_pattern(q, k):
    scale = mb.const(val=np.float32(D ** -0.5))
    q_scaled = mb.mul(x=q, y=scale)
    k_t = mb.transpose(x=k, perm=[0, 1, 3, 2])
    attn = mb.matmul(x=q_scaled, y=k_t)
    bias = mb.const(val=np.random.randn(1, H, N, N).astype(np.float32) * 0.1)
    attn_b = mb.add(x=attn, y=bias)
    return mb.softmax(x=attn_b, axis=-1)

test_mil_program(
    "5. Scale + matmul + add + softmax",
    prog_full_attn_pattern,
    {
        'q': np.random.randn(B, H, N, D).astype(np.float32),
        'k': np.random.randn(B, H, N, D).astype(np.float32),
    }
)

# ============================================================
# Test 6: Full attention with V matmul
# ============================================================
@mb.program(input_specs=[
    mb.TensorSpec(shape=(B, H, N, D)),
    mb.TensorSpec(shape=(B, H, N, D)),
    mb.TensorSpec(shape=(B, H, N, D)),
])
def prog_full_attention(q, k, v):
    scale = mb.const(val=np.float32(D ** -0.5))
    q_scaled = mb.mul(x=q, y=scale)
    k_t = mb.transpose(x=k, perm=[0, 1, 3, 2])
    attn = mb.matmul(x=q_scaled, y=k_t)
    bias = mb.const(val=np.random.randn(1, H, N, N).astype(np.float32) * 0.1)
    attn_b = mb.add(x=attn, y=bias)
    attn_sm = mb.softmax(x=attn_b, axis=-1)
    out = mb.matmul(x=attn_sm, y=v)
    return out

test_mil_program(
    "6. Full attention (Q @ K.T + bias -> softmax -> @ V)",
    prog_full_attention,
    {
        'q': np.random.randn(B, H, N, D).astype(np.float32),
        'k': np.random.randn(B, H, N, D).astype(np.float32),
        'v': np.random.randn(B, H, N, D).astype(np.float32),
    }
)

# ============================================================
# Test 7: Vary batch size with add+softmax
# ============================================================
print("\n" + "="*70)
print("Testing batch size threshold (add + softmax only)")
print("="*70)

for batch in [1, 2, 3, 4, 5, 8, 16, 32]:
    @mb.program(input_specs=[mb.TensorSpec(shape=(batch, H, N, N))])
    def prog_batch_test(x):
        bias = mb.const(val=np.random.randn(1, H, N, N).astype(np.float32) * 0.1)
        y = mb.add(x=x, y=bias)
        return mb.softmax(x=y, axis=-1)

    mlmodel = ct.convert(prog_batch_test, compute_precision=ct.precision.FLOAT32)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, 'test.mlpackage')
        mlmodel.save(path)
        model_gpu = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_AND_GPU)
        out_gpu = list(model_gpu.predict({'x': np.random.randn(batch, H, N, N).astype(np.float32)}).values())[0]
        nan_count = np.isnan(out_gpu).sum()
        status = f"❌ NaN({nan_count})" if nan_count > 0 else "✅ OK"
        print(f"  batch={batch:2d}: {status}")

print("\n" + "="*70)
print("CONCLUSION")
print("="*70)
