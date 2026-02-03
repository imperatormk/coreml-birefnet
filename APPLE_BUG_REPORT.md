# CoreML GPU Bug Report: NaN in Attention Pattern with fuse_transpose_matmul

## Summary

CoreML produces NaN values on GPU when running transformer attention with fused QKV projection on macOS Tahoe (26.x). The bug is triggered by the `common::fuse_transpose_matmul` optimization pass.

## Environment

- **macOS**: Tahoe 26.2
- **Hardware**: Apple Silicon (tested on M1/M3)
- **CoreMLTools**: 8.3.0
- **Xcode**: 16.x

## Minimal Reproduction

```python
#!/usr/bin/env python3
"""
Minimal reproduction of CoreML GPU NaN bug.
Run with: python3 coreml_gpu_bug.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import coremltools as ct
import numpy as np
import tempfile
import os

class MinimalBuggyAttention(nn.Module):
    """Standard transformer attention - triggers GPU bug."""
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(192, 576)  # Fused QKV projection
        self.bias = nn.Parameter(torch.randn(1, 6, 144, 144) * 0.1)
        self.scale = 32 ** -0.5

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, 6, 32)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # Slice from same tensor

        attn = (q * self.scale) @ k.transpose(-2, -1)
        attn = attn + self.bias
        attn = F.softmax(attn, dim=-1)
        out = attn @ v
        return out

# Create and trace model
model = MinimalBuggyAttention()
model.eval()
x = torch.randn(4, 144, 192)

with torch.no_grad():
    traced = torch.jit.trace(model, x)

# Convert to CoreML
mlmodel = ct.convert(
    traced,
    inputs=[ct.TensorType(name='x', shape=(4, 144, 192))],
    compute_precision=ct.precision.FLOAT32,
)

# Test on GPU
with tempfile.TemporaryDirectory() as tmpdir:
    path = os.path.join(tmpdir, 'model.mlpackage')
    mlmodel.save(path)

    model_cpu = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_ONLY)
    model_gpu = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_AND_GPU)

    test_input = np.random.randn(4, 144, 192).astype(np.float32)

    out_cpu = list(model_cpu.predict({'x': test_input}).values())[0]
    out_gpu = list(model_gpu.predict({'x': test_input}).values())[0]

    cpu_nan = np.isnan(out_cpu).sum()
    gpu_nan = np.isnan(out_gpu).sum()

    print(f"CPU NaN count: {cpu_nan}")
    print(f"GPU NaN count: {gpu_nan}")
    print(f"Bug present: {gpu_nan > 0}")
```

## Expected Behavior

GPU output should match CPU output with no NaN values.

## Actual Behavior

GPU produces ~0.3% NaN values while CPU produces correct output.

```
CPU NaN count: 0
GPU NaN count: 352
Bug present: True
```

## Root Cause Analysis

We traced this to the `common::fuse_transpose_matmul` optimization pass. This pass fuses:
```
transpose(K, perm=[0,1,3,2]) → matmul(Q, K_transposed)
```
Into:
```
matmul(Q, K, transpose_y=True)
```

### Trigger Conditions

The bug requires ALL of these:
1. **Fused QKV projection**: Single Linear layer split into Q, K, V via `slice_by_index`
2. **fuse_transpose_matmul pass**: Creates `matmul(..., transpose_y=True)`
3. **Attention pattern**: matmul → add → softmax → matmul
4. **Batch size ≥ 3** (threshold varies with tensor dimensions)

### MIL Op Pattern That Triggers Bug

```
linear → reshape → transpose → slice_by_index (×3)
                                      ↓
                              matmul(transpose_y=True)  ← Fused by pass
                                      ↓
                                add → softmax
                                      ↓
                              matmul (attn @ V) → NaN appears here!
```

### Key Finding

The NaN is produced by the **second matmul** (`attn @ V`), not the first. The softmax output is correct (no NaN), but when multiplied with V, NaN appears.

This suggests a buffer aliasing issue in the Metal kernel - the sliced Q, K, V tensors share underlying memory, and the fused transpose matmul kernel doesn't handle this correctly.

## Workaround

Remove the problematic pass during conversion:

```python
pipeline = ct.PassPipeline.DEFAULT
pipeline.remove_passes(['common::fuse_transpose_matmul'])

mlmodel = ct.convert(
    model,
    inputs=[...],
    pass_pipeline=pipeline,  # Use fixed pipeline
)
```

This keeps GPU acceleration working (~4x faster than CPU) while avoiding the buggy kernel path.

## Affected Models

Any transformer with fused QKV attention:
- Vision Transformers (ViT, Swin, BiRefNet)
- Language models with attention bias
- Any model using `nn.Linear` → split → attention pattern

## Additional Files

Full investigation scripts available at:
https://github.com/imperatormk/coreml-birefnet

- `COREML_GPU_BUG_ROOT_CAUSE.py` - Root cause verification
- `bisect_passes.py` - Pass bisection that found the culprit
- `COREML_GPU_BUG_MINIMAL_REPRO.py` - Minimal reproduction

## Suggested Fix

The Metal kernel for `matmul` with `transpose_y=True` appears to have incorrect memory access when:
1. Input tensors are slices of a shared buffer (`slice_by_index` outputs)
2. Followed by another matmul consuming the softmax output

The kernel likely needs to handle aliased/strided inputs correctly, or the pass should not fuse transposes when inputs come from slice operations.
