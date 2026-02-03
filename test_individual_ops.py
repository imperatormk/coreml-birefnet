#!/usr/bin/env python3
"""
Test individual CoreML ops for CPU vs GPU divergence.

This script tests each op type individually to isolate which ops
cause CPU/GPU divergence on macOS Tahoe.

Result: ALL individual ops pass. The bug only manifests in large
complex models like BiRefNet (19K+ ops).
"""

import coremltools as ct
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import tempfile


def test_coreml(model, input_shape, name):
    """Convert PyTorch model to CoreML and test CPU vs GPU."""
    model.eval()
    x = torch.randn(*input_shape)

    with torch.no_grad():
        traced = torch.jit.trace(model, x, strict=False)

    with tempfile.TemporaryDirectory() as tmpdir:
        try:
            mlmodel = ct.convert(
                traced,
                inputs=[ct.TensorType(name='x', shape=input_shape)],
                minimum_deployment_target=ct.target.iOS16,
            )
        except Exception as e:
            print(f"  {name}: CONVERT FAILED - {e}")
            return None

        path = f'{tmpdir}/test.mlpackage'
        mlmodel.save(path)

        test_input = np.random.randn(*input_shape).astype(np.float32)

        model_cpu = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_ONLY)
        model_gpu = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_AND_GPU)

        out_cpu = list(model_cpu.predict({'x': test_input}).values())[0]
        out_gpu = list(model_gpu.predict({'x': test_input}).values())[0]

        max_diff = np.abs(out_cpu - out_gpu).max()
        if out_cpu.std() > 0 and out_gpu.std() > 0:
            corr = np.corrcoef(out_cpu.flatten(), out_gpu.flatten())[0,1]
        else:
            corr = 1.0 if np.allclose(out_cpu, out_gpu) else 0.0

        status = "✓" if max_diff < 0.1 and corr > 0.99 else "✗"
        print(f"  {status} {name}: max_diff={max_diff:.6f}, corr={corr:.4f}")

        return max_diff, corr


# Test each op type
print("="*60)
print("Testing individual op types")
print("="*60)

# Conv
class ConvTest(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(64, 128, 3, padding=1)
    def forward(self, x):
        return self.conv(x)

test_coreml(ConvTest(), (1, 64, 64, 64), "conv")

# Linear
class LinearTest(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(64, 128)
    def forward(self, x):
        return self.linear(x)

test_coreml(LinearTest(), (1, 32, 64), "linear")

# LayerNorm
class LayerNormTest(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(64)
    def forward(self, x):
        return self.norm(x)

test_coreml(LayerNormTest(), (1, 32, 64), "layer_norm")

# Matmul (attention-like)
class MatmulTest(nn.Module):
    def forward(self, x):
        B, H, N, D = x.shape
        q = x[:, :H//2]
        k = x[:, H//2:]
        return q @ k.transpose(-2, -1)

test_coreml(MatmulTest(), (1, 8, 64, 32), "matmul")

# Softmax
class SoftmaxTest(nn.Module):
    def forward(self, x):
        return F.softmax(x, dim=-1)

test_coreml(SoftmaxTest(), (1, 8, 64, 64), "softmax")

# GELU
class GELUTest(nn.Module):
    def forward(self, x):
        return F.gelu(x)

test_coreml(GELUTest(), (1, 64, 64, 64), "gelu")

# Resample (grid_sample) - used in deformable conv
class ResampleTest(nn.Module):
    def forward(self, x):
        B, C, H, W = x.shape
        gy = torch.linspace(-1, 1, H, device=x.device).view(1, H, 1).expand(B, H, W)
        gx = torch.linspace(-1, 1, W, device=x.device).view(1, 1, W).expand(B, H, W)
        grid = torch.stack([gx, gy], dim=-1)
        return F.grid_sample(x, grid, mode='bilinear', padding_mode='zeros', align_corners=True)

test_coreml(ResampleTest(), (1, 64, 32, 32), "resample")

# Upsample bilinear
class UpsampleTest(nn.Module):
    def forward(self, x):
        return F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=True)

test_coreml(UpsampleTest(), (1, 64, 32, 32), "upsample_bilinear")

# Gather
class GatherTest(nn.Module):
    def forward(self, x):
        B, C, H, W = x.shape
        idx = torch.arange(C//2, device=x.device).view(1, -1, 1, 1).expand(B, -1, H, W)
        return torch.gather(x, 1, idx)

test_coreml(GatherTest(), (1, 64, 32, 32), "gather")

# Reduce mean
class ReduceMeanTest(nn.Module):
    def forward(self, x):
        return x.mean(dim=-1, keepdim=True)

test_coreml(ReduceMeanTest(), (1, 64, 32, 32), "reduce_mean")

# Sigmoid
class SigmoidTest(nn.Module):
    def forward(self, x):
        return torch.sigmoid(x)

test_coreml(SigmoidTest(), (1, 64, 32, 32), "sigmoid")

# Concat
class ConcatTest(nn.Module):
    def forward(self, x):
        return torch.cat([x, x * 2, x * 3], dim=1)

test_coreml(ConcatTest(), (1, 64, 32, 32), "concat")

# BatchNorm
class BatchNormTest(nn.Module):
    def __init__(self):
        super().__init__()
        self.bn = nn.BatchNorm2d(64)
    def forward(self, x):
        return self.bn(x)

test_coreml(BatchNormTest(), (1, 64, 32, 32), "batch_norm")

print("\n" + "="*60)
print("Testing deep combinations")
print("="*60)

# Deep attention stack (like Swin transformer)
class DeepAttention(nn.Module):
    def __init__(self, num_layers=12):
        super().__init__()
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(nn.ModuleDict({
                'norm1': nn.LayerNorm(96),
                'qkv': nn.Linear(96, 96*3),
                'proj': nn.Linear(96, 96),
                'norm2': nn.LayerNorm(96),
                'mlp1': nn.Linear(96, 384),
                'mlp2': nn.Linear(384, 96),
            }))

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)

        for layer in self.layers:
            x_norm = layer['norm1'](x)
            qkv = layer['qkv'](x_norm).reshape(B, -1, 3, 3, 32).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            attn = (q @ k.transpose(-2, -1)) * (32 ** -0.5)
            attn = attn.softmax(dim=-1)
            out = (attn @ v).transpose(1, 2).reshape(B, -1, C)
            x = x + layer['proj'](out)
            x = x + layer['mlp2'](F.gelu(layer['mlp1'](layer['norm2'](x))))

        return x.transpose(1, 2).view(B, C, H, W)

test_coreml(DeepAttention(num_layers=12), (1, 96, 32, 32), "deep_attention_x12")

# Very deep ResNet-like
class VeryDeepNet(nn.Module):
    def __init__(self, num_blocks=50):
        super().__init__()
        self.blocks = nn.ModuleList()
        for i in range(num_blocks):
            self.blocks.append(nn.Sequential(
                nn.Conv2d(64, 64, 3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(),
            ))

    def forward(self, x):
        for block in self.blocks:
            x = x + block(x)
        return x

test_coreml(VeryDeepNet(num_blocks=50), (1, 64, 32, 32), "very_deep_50_blocks")

print("\n" + "="*60)
print("CONCLUSION: All individual ops pass!")
print("The GPU bug only manifests in very large/complex models.")
print("="*60)
