"""
Tiny BiRefNet-shaped model to test ANE dispatch behavior.

Variants (--variant flag):
  full   : transformer blocks (LayerNorm + nn.MultiheadAttention + MLP)
  conv   : pure conv blocks (no attention) — ANE-friendly baseline
  sdpa   : attention via torch.nn.functional.scaled_dot_product_attention
           (fewer reshapes than nn.MultiheadAttention)
  mhabias: same as full but linear layers without bias
"""

import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import coremltools as ct


class TransformerBlockNoSoftmax(nn.Module):
    """Same shape as Full but softmax replaced by ReLU + post-normalize.
    If ANE's softmax forces fp32 fallback, this variant should be faster."""
    def __init__(self, dim=192, num_heads=4, mlp_ratio=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.norm1 = nn.LayerNorm(dim)
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.GELU(),
            nn.Linear(dim * mlp_ratio, dim),
        )

    def forward(self, x):
        B, N, D = x.shape
        H, Dh = self.num_heads, self.head_dim
        n = self.norm1(x)
        q = self.q(n).reshape(B, N, H, Dh).transpose(1, 2)
        k = self.k(n).reshape(B, N, H, Dh).transpose(1, 2)
        v = self.v(n).reshape(B, N, H, Dh).transpose(1, 2)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        # ReLU instead of softmax — same shape and similar compute, but
        # different op. If softmax was forcing CPU/GPU fallback, this is fast.
        attn = F.relu(attn)
        out = (attn @ v).transpose(1, 2).reshape(B, N, D)
        x = x + self.proj(out)
        x = x + self.mlp(self.norm2(x))
        return x


class TransformerBlockWindowed(nn.Module):
    """Swin's W-MSA pattern. Tokens are partitioned into windows of size W×W
    (e.g., 7×7=49 tokens), softmax runs PER WINDOW, then output is restitched.
    Tests if windowed softmax is ANE-fast in practice (predicted by N² scaling).
    """
    def __init__(self, dim=192, num_heads=4, mlp_ratio=4, window_size=7,
                 grid_h=8, grid_w=8):
        # grid_h × grid_w × window_size² == total tokens (= flatten of patch grid)
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.window_size = window_size
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.norm1 = nn.LayerNorm(dim)
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.GELU(),
            nn.Linear(dim * mlp_ratio, dim),
        )

    def forward(self, x):
        # x: [B, N=Hp*Wp*Ws*Ws, D]  with H = grid_h*window_size, etc.
        B, N, D = x.shape
        H, Dh = self.num_heads, self.head_dim
        W = self.window_size
        Gh, Gw = self.grid_h, self.grid_w
        n = self.norm1(x)
        # Partition into windows: [B, Gh*Gw, Ws*Ws, D]
        n = n.reshape(B, Gh, W, Gw, W, D).transpose(2, 3).reshape(B * Gh * Gw, W * W, D)
        Bw = B * Gh * Gw
        Nw = W * W  # = 49 for window_size=7
        q = self.q(n).reshape(Bw, Nw, H, Dh).transpose(1, 2)
        k = self.k(n).reshape(Bw, Nw, H, Dh).transpose(1, 2)
        v = self.v(n).reshape(Bw, Nw, H, Dh).transpose(1, 2)
        attn = (q @ k.transpose(-2, -1)) * self.scale  # [Bw, H, Nw, Nw]
        attn = F.softmax(attn, dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(Bw, Nw, D)
        # Stitch windows back: reverse the partition.
        out = out.reshape(B, Gh, Gw, W, W, D).transpose(2, 3).reshape(B, N, D)
        x = x + self.proj(out)
        x = x + self.mlp(self.norm2(x))
        return x


class TransformerBlockL2Norm(nn.Module):
    """Like Full but replaces LayerNorm with L2-normalize (per-row reduction
    via reduce_sum on x^2). Tests if reduction-based norms hit the same wall
    as softmax."""
    def __init__(self, dim=192, num_heads=4, mlp_ratio=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.GELU(),
            nn.Linear(dim * mlp_ratio, dim),
        )

    def _l2(self, x):
        # L2 normalize along last dim — replaces LayerNorm
        return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + 1e-6)

    def forward(self, x):
        B, N, D = x.shape
        H, Dh = self.num_heads, self.head_dim
        n = self._l2(x)
        q = self.q(n).reshape(B, N, H, Dh).transpose(1, 2)
        k = self.k(n).reshape(B, N, H, Dh).transpose(1, 2)
        v = self.v(n).reshape(B, N, H, Dh).transpose(1, 2)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, N, D)
        x = x + self.proj(out)
        x = x + self.mlp(self._l2(x))
        return x


class TransformerBlockSigmoidAttn(nn.Module):
    """Replaces softmax with sigmoid: per-element, NO reduction along last axis.
    Tells us whether the bottleneck is softmax specifically or any reduction op."""
    def __init__(self, dim=192, num_heads=4, mlp_ratio=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.norm1 = nn.LayerNorm(dim)
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.GELU(),
            nn.Linear(dim * mlp_ratio, dim),
        )

    def forward(self, x):
        B, N, D = x.shape
        H, Dh = self.num_heads, self.head_dim
        n = self.norm1(x)
        q = self.q(n).reshape(B, N, H, Dh).transpose(1, 2)
        k = self.k(n).reshape(B, N, H, Dh).transpose(1, 2)
        v = self.v(n).reshape(B, N, H, Dh).transpose(1, 2)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = torch.sigmoid(attn)  # per-element, no reduction
        out = (attn @ v).transpose(1, 2).reshape(B, N, D)
        x = x + self.proj(out)
        x = x + self.mlp(self.norm2(x))
        return x


class TransformerBlockSoftmaxClamp(nn.Module):
    """Standard attention but attention scores are pre-divided to a smaller
    magnitude before softmax. Tests whether ANE's softmax slowness is range-
    dependent (fp32 promotion for stability when |x| is large).
    """
    def __init__(self, dim=192, num_heads=4, mlp_ratio=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        # Make scores ~1e-1 instead of ~1e0 by overscaling.
        self.scale = (self.head_dim ** -0.5) * 0.1
        self.norm1 = nn.LayerNorm(dim)
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.GELU(),
            nn.Linear(dim * mlp_ratio, dim),
        )

    def forward(self, x):
        B, N, D = x.shape
        H, Dh = self.num_heads, self.head_dim
        n = self.norm1(x)
        q = self.q(n).reshape(B, N, H, Dh).transpose(1, 2)
        k = self.k(n).reshape(B, N, H, Dh).transpose(1, 2)
        v = self.v(n).reshape(B, N, H, Dh).transpose(1, 2)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, N, D)
        x = x + self.proj(out)
        x = x + self.mlp(self.norm2(x))
        return x


class TransformerBlockSoftmaxStable(nn.Module):
    """Attention with explicit numerical stability: subtract the per-row max
    before softmax. If CoreML adds this internally for ANE softmax, our pre-
    subtraction may let it skip stability and stay fp16."""
    def __init__(self, dim=192, num_heads=4, mlp_ratio=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.norm1 = nn.LayerNorm(dim)
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.GELU(),
            nn.Linear(dim * mlp_ratio, dim),
        )

    def forward(self, x):
        B, N, D = x.shape
        H, Dh = self.num_heads, self.head_dim
        n = self.norm1(x)
        q = self.q(n).reshape(B, N, H, Dh).transpose(1, 2)
        k = self.k(n).reshape(B, N, H, Dh).transpose(1, 2)
        v = self.v(n).reshape(B, N, H, Dh).transpose(1, 2)
        attn = (q @ k.transpose(-2, -1)) * self.scale  # [B, H, N, N]
        # Manual stable softmax: x - max, exp, normalize.
        # Use reshape so reduce_max happens along the last axis explicitly.
        m = attn.amax(dim=-1, keepdim=True)
        attn = (attn - m).exp()
        attn = attn / attn.sum(dim=-1, keepdim=True)
        out = (attn @ v).transpose(1, 2).reshape(B, N, D)
        x = x + self.proj(out)
        x = x + self.mlp(self.norm2(x))
        return x


class TransformerBlockQKNorm(nn.Module):
    """QK-Norm: LayerNorm on Q and K before matmul. Keeps attention scores in
    a tight range so softmax is numerically easy. Used in NormFormer / OSS-LLMs.
    """
    def __init__(self, dim=192, num_heads=4, mlp_ratio=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.norm1 = nn.LayerNorm(dim)
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.q_norm = nn.LayerNorm(self.head_dim)
        self.k_norm = nn.LayerNorm(self.head_dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.GELU(),
            nn.Linear(dim * mlp_ratio, dim),
        )

    def forward(self, x):
        B, N, D = x.shape
        H, Dh = self.num_heads, self.head_dim
        n = self.norm1(x)
        q = self.q(n).reshape(B, N, H, Dh).transpose(1, 2)
        k = self.k(n).reshape(B, N, H, Dh).transpose(1, 2)
        v = self.v(n).reshape(B, N, H, Dh).transpose(1, 2)
        q = self.q_norm(q)
        k = self.k_norm(k)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, N, D)
        x = x + self.proj(out)
        x = x + self.mlp(self.norm2(x))
        return x


class TransformerBlockNoMul(nn.Module):
    """Like TransformerBlockFull but the attention scale is baked into Q's weight
    so we don't emit a `* scale` mul op. This tests whether the per-block GPU-
    dispatched mul ops are what force the ANE↔GPU handoff."""
    def __init__(self, dim=192, num_heads=4, mlp_ratio=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        scale = self.head_dim ** -0.5
        self.norm1 = nn.LayerNorm(dim)
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        # Pre-scale Q so attn = q @ k.T already includes the scale factor.
        with torch.no_grad():
            self.q.weight.mul_(scale)
            self.q.bias.mul_(scale)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.GELU(),
            nn.Linear(dim * mlp_ratio, dim),
        )

    def forward(self, x):
        B, N, D = x.shape
        H, Dh = self.num_heads, self.head_dim
        n = self.norm1(x)
        q = self.q(n).reshape(B, N, H, Dh).transpose(1, 2)
        k = self.k(n).reshape(B, N, H, Dh).transpose(1, 2)
        v = self.v(n).reshape(B, N, H, Dh).transpose(1, 2)
        attn = q @ k.transpose(-2, -1)  # no `* scale`
        attn = F.softmax(attn, dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, N, D)
        x = x + self.proj(out)
        x = x + self.mlp(self.norm2(x))
        return x


class TransformerBlockFull(nn.Module):
    """Standard MHA decomposed manually so JIT trace sees Linear + matmul + softmax
    (no fused _native_multi_head_attention op, which the CoreML converter rejects).
    Heavy on reshapes/transposes — the typical PyTorch tracing pattern."""
    def __init__(self, dim=192, num_heads=4, mlp_ratio=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.norm1 = nn.LayerNorm(dim)
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.GELU(),
            nn.Linear(dim * mlp_ratio, dim),
        )

    def forward(self, x):
        # x: [B, N, D]
        B, N, D = x.shape
        H, Dh = self.num_heads, self.head_dim
        n = self.norm1(x)
        q = self.q(n).reshape(B, N, H, Dh).transpose(1, 2)  # [B, H, N, Dh]
        k = self.k(n).reshape(B, N, H, Dh).transpose(1, 2)
        v = self.v(n).reshape(B, N, H, Dh).transpose(1, 2)
        attn = (q @ k.transpose(-2, -1)) * self.scale  # [B, H, N, N]
        attn = F.softmax(attn, dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, N, D)  # [B, N, D]
        x = x + self.proj(out)
        x = x + self.mlp(self.norm2(x))
        return x


class TransformerBlockSDPA(nn.Module):
    """Hand-written attention using scaled_dot_product_attention.
    Fewer reshapes — should be more ANE-friendly than MHA."""
    def __init__(self, dim=192, num_heads=4, mlp_ratio=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.GELU(),
            nn.Linear(dim * mlp_ratio, dim),
        )

    def forward(self, x):
        # x: [B, N, D]
        B, N, D = x.shape
        n = self.norm1(x)
        qkv = self.qkv(n).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        a = F.scaled_dot_product_attention(q, k, v)  # [B, H, N, D']
        a = a.transpose(1, 2).reshape(B, N, D)
        x = x + self.proj(a)
        x = x + self.mlp(self.norm2(x))
        return x


class TransformerBlockANE(nn.Module):
    """ANE-friendly attention from Apple's ml-ane-transformers approach.
    Tokens stay as 4D [B, D, 1, N] tensors and use Conv2d(1x1) instead of Linear.
    No reshapes between layers means ANE can keep the whole block.
    Reference: https://github.com/apple/ml-ane-transformers
    """
    def __init__(self, dim=192, num_heads=4, mlp_ratio=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        # LayerNorm becomes a per-channel norm; we use GroupNorm(num_groups=1) which
        # is equivalent to LayerNorm over the channel dim and stays in 4D.
        self.norm1 = nn.GroupNorm(1, dim, eps=1e-5)
        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=True)
        self.proj = nn.Conv2d(dim, dim, kernel_size=1)
        self.norm2 = nn.GroupNorm(1, dim, eps=1e-5)
        self.mlp = nn.Sequential(
            nn.Conv2d(dim, dim * mlp_ratio, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(dim * mlp_ratio, dim, kernel_size=1),
        )
        self.scale = self.head_dim ** -0.5

    def forward(self, x):
        # x: [B, D, 1, N]  (treat tokens as a 1xN image)
        B, D, _, N = x.shape
        H = self.num_heads
        Dh = self.head_dim

        # Attention block.
        n = self.norm1(x)
        qkv = self.qkv(n)  # [B, 3D, 1, N]
        # Split per-head: reshape to [B, 3, H, Dh, N] using one reshape only.
        qkv = qkv.view(B, 3, H, Dh, N)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]  # each [B, H, Dh, N]

        # Attention scores: q^T @ k => [B, H, N, N]
        # Use einsum to avoid transposes; ANE handles einsum-derived matmuls fine.
        attn = torch.einsum("bhdn,bhdm->bhnm", q, k) * self.scale
        attn = F.softmax(attn, dim=-1)

        # weighted sum: v @ attn^T => [B, H, Dh, N]
        out = torch.einsum("bhdm,bhnm->bhdn", v, attn)
        out = out.reshape(B, D, 1, N)
        x = x + self.proj(out)

        # MLP block (Conv2d 1x1 only).
        x = x + self.mlp(self.norm2(x))
        return x


class ConvBlock(nn.Module):
    """Pure-conv block (ResNet-style). No attention. Pure ANE-friendly."""
    def __init__(self, dim=192):
        super().__init__()
        # Stay in 4D [B,C,H,W] — best ANE layout.
        self.conv1 = nn.Conv2d(dim, dim, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(dim)
        self.conv2 = nn.Conv2d(dim, dim, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(dim)
        self.act = nn.GELU()

    def forward(self, x):
        h = self.act(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return self.act(x + h)


class ResampleModel(nn.Module):
    """Tiny model with N stacked grid_sample (resample) ops to test ANE handling
    of bilinear sampling at BiRefNet-deform-relevant tensor sizes.

    Each block: build a [B, H, W, 2] grid via affine, sample input, accumulate.
    Mirrors the convert_birefnet.py decomposition: kH*kW grid_samples per
    deformable conv. We stack `depth` blocks of `samples_per_block` resamples.
    """
    def __init__(self, channels=64, spatial=128, samples_per_block=9, depth=3):
        super().__init__()
        self.channels = channels
        self.spatial = spatial
        self.samples_per_block = samples_per_block
        self.depth = depth
        self.head = nn.Conv2d(channels, 1, kernel_size=1)
        # Pre-baked grids (one per sample) — registered as buffers so they're constants
        for d in range(depth):
            for s in range(samples_per_block):
                yy, xx = torch.meshgrid(
                    torch.linspace(-1, 1, spatial),
                    torch.linspace(-1, 1, spatial),
                    indexing="ij",
                )
                # Mild offset per sample so each grid_sample is distinct.
                ang = (d * samples_per_block + s) * 0.1
                grid = torch.stack([
                    xx * torch.cos(torch.tensor(ang)) - yy * torch.sin(torch.tensor(ang)),
                    xx * torch.sin(torch.tensor(ang)) + yy * torch.cos(torch.tensor(ang)),
                ], dim=-1).unsqueeze(0)
                self.register_buffer(f"grid_{d}_{s}", grid)

    def forward(self, x):
        # x: [B, 3, S, S] → expand to channels via 1x1 (cheap), accumulate samples.
        # Use a 1x1 channel projection so we have the right channel count.
        feat = x.repeat(1, self.channels // 3 + 1, 1, 1)[:, :self.channels]
        out = torch.zeros_like(feat)
        for d in range(self.depth):
            for s in range(self.samples_per_block):
                g = getattr(self, f"grid_{d}_{s}")
                out = out + F.grid_sample(feat, g, mode="bilinear",
                                          padding_mode="zeros", align_corners=True)
            feat = out / self.samples_per_block
            out = torch.zeros_like(feat)
        return self.head(feat)


class TinyModel(nn.Module):
    def __init__(self, dim=192, depth=8, image_size=256, variant="full"):
        super().__init__()
        self.variant = variant
        self.patch_embed = nn.Conv2d(3, dim, kernel_size=4, stride=4)
        self.head = nn.Conv2d(dim, 1, kernel_size=1)
        if variant == "conv":
            self.blocks = nn.ModuleList([ConvBlock(dim) for _ in range(depth)])
        elif variant == "sdpa":
            self.blocks = nn.ModuleList([TransformerBlockSDPA(dim) for _ in range(depth)])
        elif variant == "ane":
            self.blocks = nn.ModuleList([TransformerBlockANE(dim) for _ in range(depth)])
        elif variant == "nomul":
            self.blocks = nn.ModuleList([TransformerBlockNoMul(dim) for _ in range(depth)])
        elif variant == "nosoft":
            self.blocks = nn.ModuleList([TransformerBlockNoSoftmax(dim) for _ in range(depth)])
        elif variant == "softclamp":
            self.blocks = nn.ModuleList([TransformerBlockSoftmaxClamp(dim) for _ in range(depth)])
        elif variant == "softstable":
            self.blocks = nn.ModuleList([TransformerBlockSoftmaxStable(dim) for _ in range(depth)])
        elif variant == "qknorm":
            self.blocks = nn.ModuleList([TransformerBlockQKNorm(dim) for _ in range(depth)])
        elif variant == "sigattn":
            self.blocks = nn.ModuleList([TransformerBlockSigmoidAttn(dim) for _ in range(depth)])
        elif variant == "l2norm":
            self.blocks = nn.ModuleList([TransformerBlockL2Norm(dim) for _ in range(depth)])
        elif variant == "windowed":
            # For 256x256 input, patch_embed (kernel=4, stride=4) → 64x64 grid.
            # window_size=8, grid 8x8 → 64 windows × 64 tokens-per-window.
            self.blocks = nn.ModuleList([
                TransformerBlockWindowed(dim, window_size=8, grid_h=8, grid_w=8)
                for _ in range(depth)
            ])
        else:
            self.blocks = nn.ModuleList([TransformerBlockFull(dim) for _ in range(depth)])

    def forward(self, x):
        feat = self.patch_embed(x)
        b, c, h, w = feat.shape
        if self.variant == "conv":
            for blk in self.blocks:
                feat = blk(feat)
        elif self.variant == "ane":
            # Treat tokens as 4D [B, D, 1, N] — never leave this layout.
            tokens = feat.reshape(b, c, 1, h * w)
            for blk in self.blocks:
                tokens = blk(tokens)
            feat = tokens.reshape(b, c, h, w)
        else:
            tokens = feat.flatten(2).transpose(1, 2)
            for blk in self.blocks:
                tokens = blk(tokens)
            feat = tokens.transpose(1, 2).reshape(b, c, h, w)
        return self.head(feat)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="/tmp/tiny_ane.mlpackage")
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--dim", type=int, default=192)
    p.add_argument("--depth", type=int, default=8)
    p.add_argument("--variant", choices=["full", "conv", "sdpa", "ane", "nomul", "nosoft", "softclamp", "softstable", "qknorm", "sigattn", "l2norm", "windowed", "resample"], default="full")
    a = p.parse_args()

    if a.variant == "resample":
        # Use BiRefNet-deform-relevant sizes: 64 channels, 128x128 spatial,
        # 9 samples per "deform conv" (3x3 kernel), 3 blocks.
        model = ResampleModel(channels=64, spatial=128, samples_per_block=9, depth=3)
    else:
        model = TinyModel(dim=a.dim, depth=a.depth, image_size=a.size, variant=a.variant)
    model.eval()
    if a.variant == "resample":
        x = torch.randn(1, 3, 128, 128)
    else:
        x = torch.randn(1, 3, a.size, a.size)
    with torch.no_grad():
        traced = torch.jit.trace(model, x, strict=False)

    print(f"Converting variant={a.variant} dim={a.dim} depth={a.depth} size={a.size}...")
    in_size = 128 if a.variant == "resample" else a.size
    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name="image", shape=(1, 3, in_size, in_size))],
        outputs=[ct.TensorType(name="mask")],
        minimum_deployment_target=ct.target.iOS18,
        compute_units=ct.ComputeUnit.ALL,
        compute_precision=ct.precision.FLOAT16,
    )
    mlmodel.save(a.out)
    print(f"Saved {a.out}")


if __name__ == "__main__":
    main()
