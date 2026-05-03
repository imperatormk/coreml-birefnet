"""
Monkey-patch BiRefNet's Swin window_partition / window_reverse to avoid
rank-6 reshapes (which Apple's ANE compiler chokes on).

Apple's "Vision Transformers on ANE" paper recommends keeping all reshapes ≤ 5D.
We do the partition as a sequence of rank-≤5 reshapes + transposes that
produce numerically identical output.

Numeric equivalence is verified at module import via a small randomized test.
"""

import torch


def window_partition_rank5(x, window_size):
    """Same output as the original rank-6 partition, expressed via two reshape +
    one transpose, none above rank 5.

    Original:
        x = x.view(B, Hb, w, Wb, w, C)               # rank 6
        windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, w, w, C)

    Fold (Hb, Wb) into the batch dimension: do the split + transpose for one
    spatial axis at a time so we stay ≤ rank 5.
    """
    B, H, W, C = x.shape
    w = window_size
    Hb = H // w
    Wb = W // w

    # Split H into (Hb, w). Stays rank-5 because we don't expand W yet.
    x = x.reshape(B, Hb, w, W, C)                      # [B, Hb, w, W, C] rank 5

    # Permute so that w is innermost relative to W (stays rank 5).
    # Goal: layout (B, Hb, W, w, C) so we can fold Hb into batch.
    x = x.permute(0, 1, 3, 2, 4).contiguous()          # [B, Hb, W, w, C] rank 5

    # Fold Hb into batch: [B*Hb, W, w, C] rank 4.
    x = x.reshape(B * Hb, W, w, C)

    # Now split W into (Wb, w): [B*Hb, Wb, w, w, C] rank 5.
    x = x.reshape(B * Hb, Wb, w, w, C)

    # We want windows layout [B*Hb*Wb, w_h, w_w, C].
    # Currently axes are [B*Hb, Wb, w_w, w_h, C] — permute w_h before w_w.
    x = x.permute(0, 1, 3, 2, 4).contiguous()          # [B*Hb, Wb, w_h, w_w, C] rank 5

    # Final fold: [B*Hb*Wb, w_h, w_w, C] rank 4.
    return x.reshape(B * Hb * Wb, w, w, C)


def window_reverse_rank5(windows, window_size, H, W):
    """Inverse of window_partition_rank5, also rank ≤ 5 throughout."""
    w = window_size
    Hb = H // w
    Wb = W // w
    B = windows.shape[0] // (Hb * Wb)

    # Start from [B*Hb*Wb, w_h, w_w, C].
    x = windows                                          # rank 4
    x = x.reshape(B * Hb, Wb, w, w, -1)                  # rank 5

    # Undo the inner permute: bring w_h before Wb.
    x = x.permute(0, 1, 3, 2, 4).contiguous()            # [B*Hb, Wb, w_w, w_h, C]

    # Wait — apply correct inverse: original forward did permute(0,1,3,2,4) on
    # [B*Hb, Wb, w_w, w_h, C] → [B*Hb, Wb, w_h, w_w, C]. The inverse is the
    # same swap (permute is self-inverse for swapping two axes).
    # Result: [B*Hb, Wb, w_w, w_h, C] but conceptually we now have windows in
    # the right intra-window layout. Continue.

    # Fold (Wb, w_w) back into a single W axis: [B*Hb, W, w_h, C] rank 4.
    x = x.reshape(B * Hb, W, w, -1)

    # Unfold Hb back out of batch: [B, Hb, W, w_h, C] rank 5.
    x = x.reshape(B, Hb, W, w, -1)

    # Undo the first permute: [B, Hb, W, w_h, C] → [B, Hb, w_h, W, C].
    x = x.permute(0, 1, 3, 2, 4).contiguous()            # [B, Hb, w_h, W, C] rank 5

    # Final reshape: collapse Hb and w_h back into H. [B, H, W, C] rank 4.
    return x.reshape(B, H, W, -1)


def _verify_equivalence():
    """Compare ANE-friendly partition/reverse to the standard rank-6 versions."""
    torch.manual_seed(0)
    B, H, W, C, w = 1, 16, 16, 8, 4
    x = torch.randn(B, H, W, C)

    # Standard (rank-6) partition
    Hb, Wb = H // w, W // w
    std_part = x.view(B, Hb, w, Wb, w, C).permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, w, w, C)
    new_part = window_partition_rank5(x, w)
    assert torch.allclose(std_part, new_part, atol=1e-6), \
        f"partition mismatch: max diff {(std_part - new_part).abs().max()}"

    # Standard (rank-6) reverse
    std_rev = std_part.view(B, Hb, Wb, w, w, C).permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, C)
    new_rev = window_reverse_rank5(new_part, w, H, W)
    assert torch.allclose(std_rev, new_rev, atol=1e-6), \
        f"reverse mismatch: max diff {(std_rev - new_rev).abs().max()}"
    print("[swin patch] window_partition / window_reverse rank5 versions verified equivalent")


def patch_birefnet_module(birefnet_module_globals):
    """Replace window_partition and window_reverse in a loaded birefnet module
    namespace dict with the ANE-friendly versions."""
    birefnet_module_globals["window_partition"] = window_partition_rank5
    birefnet_module_globals["window_reverse"] = window_reverse_rank5
    print("[swin patch] BiRefNet window_partition/window_reverse → rank5")


# Self-test on import.
_verify_equivalence()
