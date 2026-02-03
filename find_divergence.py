#!/usr/bin/env python3
"""Find exactly which op causes CPU/GPU divergence by testing unique op types."""

import coremltools as ct
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import tempfile
import os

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
            print(f"{name}: CONVERT FAILED - {e}")
            return None

        path = os.path.join(tmpdir, 'test.mlpackage')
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
        print(f"{status} {name}: max_diff={max_diff:.6f}, corr={corr:.4f}")

        return max_diff, corr

# Test each op type found in BiRefNet
print("="*60)
print("Testing each op type from BiRefNet")
print("="*60)

# 1. Basic ops
class ConvTest(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(64, 128, 3, padding=1)
    def forward(self, x):
        return self.conv(x)

test_coreml(ConvTest(), (1, 64, 64, 64), "conv")

# 2. Linear
class LinearTest(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(64, 128)
    def forward(self, x):
        return self.linear(x)

test_coreml(LinearTest(), (1, 32, 64), "linear")

# 3. LayerNorm
class LayerNormTest(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(64)
    def forward(self, x):
        return self.norm(x)

test_coreml(LayerNormTest(), (1, 32, 64), "layer_norm")

# 4. Matmul (attention-like)
class MatmulTest(nn.Module):
    def forward(self, x):
        # x: [B, H, N, D] - split into Q, K
        B, H, N, D = x.shape
        q = x[:, :H//2]
        k = x[:, H//2:]
        return q @ k.transpose(-2, -1)

test_coreml(MatmulTest(), (1, 8, 64, 32), "matmul")

# 5. Softmax
class SoftmaxTest(nn.Module):
    def forward(self, x):
        return F.softmax(x, dim=-1)

test_coreml(SoftmaxTest(), (1, 8, 64, 64), "softmax")

# 6. GELU
class GELUTest(nn.Module):
    def forward(self, x):
        return F.gelu(x)

test_coreml(GELUTest(), (1, 64, 64, 64), "gelu")

# 7. Resample (grid_sample)
class ResampleTest(nn.Module):
    def forward(self, x):
        B, C, H, W = x.shape
        gy = torch.linspace(-1, 1, H, device=x.device).view(1, H, 1).expand(B, H, W)
        gx = torch.linspace(-1, 1, W, device=x.device).view(1, 1, W).expand(B, H, W)
        grid = torch.stack([gx, gy], dim=-1)
        return F.grid_sample(x, grid, mode='bilinear', padding_mode='zeros', align_corners=True)

test_coreml(ResampleTest(), (1, 64, 32, 32), "resample")

# 8. Upsample bilinear
class UpsampleTest(nn.Module):
    def forward(self, x):
        return F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=True)

test_coreml(UpsampleTest(), (1, 64, 32, 32), "upsample_bilinear")

# 9. Gather
class GatherTest(nn.Module):
    def forward(self, x):
        B, C, H, W = x.shape
        # Gather along channel dimension
        idx = torch.arange(C//2, device=x.device).view(1, -1, 1, 1).expand(B, -1, H, W)
        return torch.gather(x, 1, idx)

test_coreml(GatherTest(), (1, 64, 32, 32), "gather")

# 10. reduce_mean
class ReduceMeanTest(nn.Module):
    def forward(self, x):
        return x.mean(dim=-1, keepdim=True)

test_coreml(ReduceMeanTest(), (1, 64, 32, 32), "reduce_mean")

# 11. Sigmoid
class SigmoidTest(nn.Module):
    def forward(self, x):
        return torch.sigmoid(x)

test_coreml(SigmoidTest(), (1, 64, 32, 32), "sigmoid")

# 12. Concat
class ConcatTest(nn.Module):
    def forward(self, x):
        return torch.cat([x, x * 2, x * 3], dim=1)

test_coreml(ConcatTest(), (1, 64, 32, 32), "concat")

# 13. Pad
class PadTest(nn.Module):
    def forward(self, x):
        return F.pad(x, [2, 2, 2, 2], mode='constant', value=0)

test_coreml(PadTest(), (1, 64, 32, 32), "pad")

# 14. Select (like indexing)
class SelectTest(nn.Module):
    def forward(self, x):
        return x[:, :32, :, :]  # Select first 32 channels

test_coreml(SelectTest(), (1, 64, 32, 32), "select/slice")

print("\n" + "="*60)
print("Testing COMBINATIONS")
print("="*60)

# Now test combinations that might trigger the bug

# A. Attention + Resample (like BiRefNet decoder)
class AttentionResample(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(64, 64*3)
        self.proj = nn.Linear(64, 64)
        self.norm = nn.LayerNorm(64)
        self.offset = nn.Conv2d(64, 18, 3, padding=1)

    def forward(self, x):
        B, C, H, W = x.shape

        # Attention path
        x_flat = x.flatten(2).transpose(1, 2)
        x_norm = self.norm(x_flat)
        qkv = self.qkv(x_norm).reshape(B, H*W, 3, 4, 16).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * 0.25
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, H*W, C)
        out = self.proj(out).transpose(1, 2).view(B, C, H, W)

        # Resample path
        offsets = self.offset(x) * 0.1
        samples = []
        for i in range(9):
            gy = torch.linspace(-1, 1, H, device=x.device).view(1, H, 1).expand(B, H, W)
            gx = torch.linspace(-1, 1, W, device=x.device).view(1, 1, W).expand(B, H, W)
            grid = torch.stack([gx + offsets[:, 2*i+1], gy + offsets[:, 2*i]], dim=-1)
            samples.append(F.grid_sample(x, grid, mode='bilinear', padding_mode='zeros', align_corners=True))

        return out + sum(samples) / 9

test_coreml(AttentionResample(), (1, 64, 32, 32), "attention + resample")

# B. Deep attention stack (like Swin)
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
        x = x.flatten(2).transpose(1, 2)  # [B, N, C]

        for layer in self.layers:
            # Attention
            x_norm = layer['norm1'](x)
            qkv = layer['qkv'](x_norm).reshape(B, -1, 3, 3, 32).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            attn = (q @ k.transpose(-2, -1)) * (32 ** -0.5)
            attn = attn.softmax(dim=-1)
            out = (attn @ v).transpose(1, 2).reshape(B, -1, C)
            x = x + layer['proj'](out)

            # MLP
            x = x + layer['mlp2'](F.gelu(layer['mlp1'](layer['norm2'](x))))

        return x.transpose(1, 2).view(B, C, H, W)

test_coreml(DeepAttention(num_layers=12), (1, 96, 32, 32), "deep attention x12")

# C. Multi-scale with many resamples
class MultiScaleResample(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(64, 128, 3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(128, 256, 3, stride=2, padding=1)
        self.up1 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        # Multiple offset predictors
        self.offsets = nn.ModuleList([nn.Conv2d(c, 18, 3, padding=1) for c in [64, 128, 256]])

    def forward(self, x):
        # Downsample
        x1 = F.relu(self.conv1(x))
        x2 = F.relu(self.conv2(x1))

        # Apply resamples at each scale
        for i, (feat, off_conv) in enumerate([(x, self.offsets[0]), (x1, self.offsets[1]), (x2, self.offsets[2])]):
            B, C, H, W = feat.shape
            offsets = off_conv(feat) * 0.1
            for j in range(9):
                gy = torch.linspace(-1, 1, H, device=feat.device).view(1, H, 1).expand(B, H, W)
                gx = torch.linspace(-1, 1, W, device=feat.device).view(1, 1, W).expand(B, H, W)
                grid = torch.stack([gx + offsets[:, 2*j+1], gy + offsets[:, 2*j]], dim=-1)
                feat = F.grid_sample(feat, grid, mode='bilinear', padding_mode='zeros', align_corners=True)

        # Upsample
        x2 = F.relu(self.up1(x2)) + x1
        x1 = F.relu(self.up2(x2)) + x

        return x1

test_coreml(MultiScaleResample(), (1, 64, 64, 64), "multi-scale resample")

# D. Very deep network (like BiRefNet's 19K ops)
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

test_coreml(VeryDeepNet(num_blocks=50), (1, 64, 32, 32), "very deep (50 blocks)")

print("\n" + "="*60)
print("Testing at FULL SCALE (512x512)")
print("="*60)

# Test the combo at full 512x512 scale
class FullScaleTest(nn.Module):
    def __init__(self):
        super().__init__()
        # Patch embed
        self.patch = nn.Conv2d(3, 96, 4, stride=4)
        # Attention layers
        self.norm = nn.LayerNorm(96)
        self.qkv = nn.Linear(96, 96*3)
        self.proj = nn.Linear(96, 96)
        # Output
        self.up = nn.ConvTranspose2d(96, 48, 4, stride=4)
        self.final = nn.Conv2d(48, 1, 1)

    def forward(self, x):
        x = self.patch(x)  # [1, 96, 128, 128]
        B, C, H, W = x.shape

        # Attention
        x_flat = x.flatten(2).transpose(1, 2)
        x_norm = self.norm(x_flat)
        qkv = self.qkv(x_norm).reshape(B, H*W, 3, 3, 32).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        # Chunked attention to avoid OOM
        attn = (q @ k.transpose(-2, -1)) * (32 ** -0.5)
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, H*W, C)
        x = x_flat + self.proj(out)
        x = x.transpose(1, 2).view(B, C, H, W)

        # Upsample
        x = F.relu(self.up(x))
        return self.final(x)

test_coreml(FullScaleTest(), (1, 3, 512, 512), "full scale 512x512 attention")
