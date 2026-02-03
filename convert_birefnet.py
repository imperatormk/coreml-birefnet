#!/usr/bin/env python3
"""
Convert BiRefNet to CoreML by decomposing DeformConv2D into standard ops.

DeformConv2D is decomposed into:
1. Generate sampling grid from offsets
2. Use grid_sample to sample input at offset locations
3. Apply regular convolution

Usage:
    python convert_birefnet.py --output birefnet.mlpackage
"""

import argparse
import torch
import torch.nn as nn
import numpy as np
import sys

# Add BiRefNet to path
sys.path.insert(0, '/Users/zimski/projects/oss/BiRefNet')


def register_deform_conv2d_decomposed():
    """Register a decomposed converter for deform_conv2d using grid_sample."""
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.frontend.torch.torch_op_registry import _TORCH_OPS_REGISTRY, register_torch_op
    from coremltools.converters.mil.frontend.torch.ops import _get_inputs

    # Check if already registered
    if "torchvision::deform_conv2d" in _TORCH_OPS_REGISTRY:
        print("deform_conv2d converter already registered")
        return

    @register_torch_op(torch_alias=["torchvision::deform_conv2d"])
    def torchvision_deform_conv2d(context, node):
        """
        Decompose torchvision::deform_conv2d into standard MIL ops using grid_sample.

        Algorithm:
        1. For each kernel position (kh, kw), compute base sampling locations
        2. Add learned offsets to get deformed positions
        3. Use resample (grid_sample) to sample input at deformed positions
        4. Stack samples and apply convolution weights via 1x1 conv
        """
        inputs = _get_inputs(context, node)

        # JIT signature: input, weight, offset, mask, bias, stride_h, stride_w,
        #                pad_h, pad_w, dilation_h, dilation_w, groups, offset_groups, use_mask
        input_tensor = inputs[0]  # [N, C, H, W]
        weight = inputs[1]        # [out_ch, in_ch/groups, kH, kW]
        offset = inputs[2]        # [N, 2*kH*kW*offset_groups, outH, outW]
        mask_tensor = inputs[3] if len(inputs) > 3 else None
        bias = inputs[4] if len(inputs) > 4 and inputs[4] is not None else None

        def get_scalar(inp, default):
            if inp is None:
                return default
            val = inp.val
            if hasattr(val, '__len__') and len(val) > 0:
                return int(val[0]) if val[0] != 0 else default
            return int(val) if val != 0 else default

        stride_h = get_scalar(inputs[5] if len(inputs) > 5 else None, 1)
        stride_w = get_scalar(inputs[6] if len(inputs) > 6 else None, 1)
        pad_h = get_scalar(inputs[7] if len(inputs) > 7 else None, 0)
        pad_w = get_scalar(inputs[8] if len(inputs) > 8 else None, 0)
        dilation_h = get_scalar(inputs[9] if len(inputs) > 9 else None, 1)
        dilation_w = get_scalar(inputs[10] if len(inputs) > 10 else None, 1)
        groups = get_scalar(inputs[11] if len(inputs) > 11 else None, 1)
        offset_groups = get_scalar(inputs[12] if len(inputs) > 12 else None, 1)
        use_mask = inputs[13].val if len(inputs) > 13 and inputs[13] is not None else False

        # Get shapes - these may be symbolic
        in_shape = input_tensor.shape  # [N, C, H, W]
        weight_shape = weight.shape    # [out_ch, in_ch/groups, kH, kW]

        # Extract concrete values where possible
        N = in_shape[0]
        C = in_shape[1]
        H = in_shape[2]
        W = in_shape[3]
        out_channels = weight_shape[0]
        in_ch_per_group = weight_shape[1]
        kH = weight_shape[2]
        kW = weight_shape[3]

        # For symbolic shapes, we need concrete values for kernel size
        if not isinstance(kH, int):
            kH = kH if hasattr(kH, '__int__') else 3
        if not isinstance(kW, int):
            kW = kW if hasattr(kW, '__int__') else 3
        kH = int(kH)
        kW = int(kW)

        # Compute output size (may be symbolic)
        # out_H = (H + 2 * pad_h - dilation_h * (kH - 1) - 1) // stride_h + 1
        # out_W = (W + 2 * pad_w - dilation_w * (kW - 1) - 1) // stride_w + 1

        # Debug: check mask
        has_mask = mask_tensor is not None and mask_tensor.val is None  # mask_tensor.val is None means it's a runtime value
        mask_shape = mask_tensor.shape if mask_tensor is not None else None
        print(f"Decomposing deform_conv2d: C={C}, k={kH}x{kW}, stride={stride_h}, pad={pad_h}, dilation={dilation_h}, offset_groups={offset_groups}, use_mask={use_mask}, has_mask={has_mask}, mask_shape={mask_shape}")

        # ============================================
        # PROPER DEFORMABLE CONV IMPLEMENTATION
        # ============================================
        #
        # For each output position (oh, ow) and kernel position (kh, kw):
        #   base_y = oh * stride_h - pad_h + kh * dilation_h
        #   base_x = ow * stride_w - pad_w + kw * dilation_w
        #   offset_idx = (kh * kW + kw) * 2  (for y,x offsets)
        #   sample_y = base_y + offset[n, offset_idx, oh, ow]
        #   sample_x = base_x + offset[n, offset_idx+1, oh, ow]
        #   sampled = grid_sample(input, (sample_x, sample_y))
        #
        # Then apply conv weights to sampled values

        # Step 1: Pad input for boundary handling
        if pad_h > 0 or pad_w > 0:
            padded = mb.pad(
                x=input_tensor,
                pad=[0, 0, 0, 0, pad_h, pad_h, pad_w, pad_w],
                mode="constant",
                constant_val=0.0,
                name=f"{node.name}_pad"
            )
            padded_H = H + 2 * pad_h if isinstance(H, int) else H
            padded_W = W + 2 * pad_w if isinstance(W, int) else W
        else:
            padded = input_tensor
            padded_H = H
            padded_W = W

        # Step 2: Build base grid for output positions
        # We need to create sampling coordinates for each kernel position
        # The offset tensor has shape [N, 2*kH*kW*offset_groups, outH, outW]
        # where offsets are stored as (dy0, dx0, dy1, dx1, ...) for each kernel pos

        # Get offset shape to determine output size
        offset_shape = offset.shape  # [N, 2*kH*kW*offset_groups, outH, outW]
        out_H = offset_shape[2]
        out_W = offset_shape[3]

        # For each kernel position, we'll:
        # 1. Extract the corresponding offset slice
        # 2. Create base coordinates
        # 3. Add offsets
        # 4. Sample using resample
        # 5. Collect all samples

        sampled_features = []

        for kh in range(kH):
            for kw in range(kW):
                k_idx = kh * kW + kw

                # Extract offsets for this kernel position
                # offset shape: [N, 2*kH*kW*offset_groups, outH, outW]
                # For offset_groups=1: indices 2*k_idx (dy) and 2*k_idx+1 (dx)
                dy_idx = 2 * k_idx
                dx_idx = 2 * k_idx + 1

                # Slice offsets: [N, 1, outH, outW] for dy and dx
                offset_dy = mb.slice_by_index(
                    x=offset,
                    begin=[0, dy_idx, 0, 0],
                    end=[0, dy_idx + 1, 0, 0],
                    begin_mask=[True, False, True, True],
                    end_mask=[True, False, True, True],
                    name=f"{node.name}_dy_{kh}_{kw}"
                )
                offset_dx = mb.slice_by_index(
                    x=offset,
                    begin=[0, dx_idx, 0, 0],
                    end=[0, dx_idx + 1, 0, 0],
                    begin_mask=[True, False, True, True],
                    end_mask=[True, False, True, True],
                    name=f"{node.name}_dx_{kh}_{kw}"
                )

                # Squeeze channel dim: [N, outH, outW]
                offset_dy = mb.squeeze(x=offset_dy, axes=[1], name=f"{node.name}_dy_sq_{kh}_{kw}")
                offset_dx = mb.squeeze(x=offset_dx, axes=[1], name=f"{node.name}_dx_sq_{kh}_{kw}")

                # Create base grid coordinates
                # For output position (oh, ow), base sample position is:
                #   y = oh * stride_h + kh * dilation_h  (in padded coords)
                #   x = ow * stride_w + kw * dilation_w

                # We need to normalize to [-1, 1] for resample
                # Normalized coords: x_norm = 2 * x / (W-1) - 1

                # Create coordinate grids
                # arange for output positions, cast to float for arithmetic
                oh_range = mb.range_1d(start=0, end=out_H, step=1, name=f"{node.name}_oh_range_{kh}_{kw}")
                ow_range = mb.range_1d(start=0, end=out_W, step=1, name=f"{node.name}_ow_range_{kh}_{kw}")
                oh_range = mb.cast(x=oh_range, dtype="fp32", name=f"{node.name}_oh_float_{kh}_{kw}")
                ow_range = mb.cast(x=ow_range, dtype="fp32", name=f"{node.name}_ow_float_{kh}_{kw}")

                # Base y coords: oh * stride_h + kh * dilation_h
                base_y_offset = float(kh * dilation_h)
                base_y = mb.mul(x=oh_range, y=float(stride_h), name=f"{node.name}_base_y_mul_{kh}_{kw}")
                base_y = mb.add(x=base_y, y=base_y_offset, name=f"{node.name}_base_y_{kh}_{kw}")

                # Base x coords: ow * stride_w + kw * dilation_w
                base_x_offset = float(kw * dilation_w)
                base_x = mb.mul(x=ow_range, y=float(stride_w), name=f"{node.name}_base_x_mul_{kh}_{kw}")
                base_x = mb.add(x=base_x, y=base_x_offset, name=f"{node.name}_base_x_{kh}_{kw}")

                # Broadcast to [outH, outW] grid
                # base_y: [outH] -> [outH, 1] -> broadcast
                # base_x: [outW] -> [1, outW] -> broadcast
                base_y = mb.expand_dims(x=base_y, axes=[1], name=f"{node.name}_base_y_exp_{kh}_{kw}")
                base_x = mb.expand_dims(x=base_x, axes=[0], name=f"{node.name}_base_x_exp_{kh}_{kw}")

                # Tile to [outH, outW]
                base_y = mb.tile(x=base_y, reps=[1, out_W], name=f"{node.name}_base_y_tile_{kh}_{kw}")
                base_x = mb.tile(x=base_x, reps=[out_H, 1], name=f"{node.name}_base_x_tile_{kh}_{kw}")

                # Add batch dim: [1, outH, outW] and broadcast to [N, outH, outW]
                base_y = mb.expand_dims(x=base_y, axes=[0], name=f"{node.name}_base_y_batch_{kh}_{kw}")
                base_x = mb.expand_dims(x=base_x, axes=[0], name=f"{node.name}_base_x_batch_{kh}_{kw}")

                # Add offsets: sample_y = base_y + offset_dy, sample_x = base_x + offset_dx
                sample_y = mb.add(x=base_y, y=offset_dy, name=f"{node.name}_sample_y_{kh}_{kw}")
                sample_x = mb.add(x=base_x, y=offset_dx, name=f"{node.name}_sample_x_{kh}_{kw}")

                # Normalize to [-1, 1] for resample
                # x_norm = 2 * x / (padded_W - 1) - 1
                # y_norm = 2 * y / (padded_H - 1) - 1
                padded_H_val = float(padded_H) if isinstance(padded_H, int) else padded_H
                padded_W_val = float(padded_W) if isinstance(padded_W, int) else padded_W

                # For symbolic shapes, we'll use the actual padded dimensions
                if isinstance(padded_H, int):
                    norm_scale_y = 2.0 / (padded_H - 1) if padded_H > 1 else 1.0
                    sample_y_norm = mb.mul(x=sample_y, y=norm_scale_y, name=f"{node.name}_y_scale_{kh}_{kw}")
                    sample_y_norm = mb.sub(x=sample_y_norm, y=1.0, name=f"{node.name}_y_norm_{kh}_{kw}")
                else:
                    # Handle symbolic - use real_div
                    h_minus_1 = mb.sub(x=padded_H, y=1, name=f"{node.name}_h_m1_{kh}_{kw}")
                    sample_y_norm = mb.mul(x=sample_y, y=2.0, name=f"{node.name}_y_2x_{kh}_{kw}")
                    sample_y_norm = mb.real_div(x=sample_y_norm, y=h_minus_1, name=f"{node.name}_y_div_{kh}_{kw}")
                    sample_y_norm = mb.sub(x=sample_y_norm, y=1.0, name=f"{node.name}_y_norm_{kh}_{kw}")

                if isinstance(padded_W, int):
                    norm_scale_x = 2.0 / (padded_W - 1) if padded_W > 1 else 1.0
                    sample_x_norm = mb.mul(x=sample_x, y=norm_scale_x, name=f"{node.name}_x_scale_{kh}_{kw}")
                    sample_x_norm = mb.sub(x=sample_x_norm, y=1.0, name=f"{node.name}_x_norm_{kh}_{kw}")
                else:
                    w_minus_1 = mb.sub(x=padded_W, y=1, name=f"{node.name}_w_m1_{kh}_{kw}")
                    sample_x_norm = mb.mul(x=sample_x, y=2.0, name=f"{node.name}_x_2x_{kh}_{kw}")
                    sample_x_norm = mb.real_div(x=sample_x_norm, y=w_minus_1, name=f"{node.name}_x_div_{kh}_{kw}")
                    sample_x_norm = mb.sub(x=sample_x_norm, y=1.0, name=f"{node.name}_x_norm_{kh}_{kw}")

                # Stack x,y to form grid: [N, outH, outW, 2]
                sample_x_exp = mb.expand_dims(x=sample_x_norm, axes=[-1], name=f"{node.name}_x_exp_{kh}_{kw}")
                sample_y_exp = mb.expand_dims(x=sample_y_norm, axes=[-1], name=f"{node.name}_y_exp_{kh}_{kw}")
                grid = mb.concat(values=[sample_x_exp, sample_y_exp], axis=-1, name=f"{node.name}_grid_{kh}_{kw}")

                # Sample input using resample (grid_sample)
                # Input: [N, C, H, W], Grid: [N, outH, outW, 2]
                # Output: [N, C, outH, outW]
                # Note: CoreML uses "constant" not "zeros" for padding mode
                sampled = mb.resample(
                    x=padded,
                    coordinates=grid,
                    sampling_mode="bilinear",
                    padding_mode="constant",
                    padding_value=0.0,
                    coordinates_mode="normalized_minus_one_to_one",
                    align_corners=True,
                    name=f"{node.name}_sample_{kh}_{kw}"
                )

                # Apply mask if provided
                if use_mask and mask_tensor is not None:
                    # mask shape: [N, kH*kW*offset_groups, outH, outW]
                    mask_slice = mb.slice_by_index(
                        x=mask_tensor,
                        begin=[0, k_idx, 0, 0],
                        end=[0, k_idx + 1, 0, 0],
                        begin_mask=[True, False, True, True],
                        end_mask=[True, False, True, True],
                        name=f"{node.name}_mask_{kh}_{kw}"
                    )
                    # Broadcast mask [N, 1, outH, outW] to [N, C, outH, outW]
                    sampled = mb.mul(x=sampled, y=mask_slice, name=f"{node.name}_masked_{kh}_{kw}")

                sampled_features.append(sampled)

        # Step 3: Stack all samples and apply conv weights
        # We have kH*kW tensors of shape [N, C, outH, outW]
        # After concat: [N, kH*kW*C, outH, outW] - kernel positions vary faster than channels
        # But we need [N, C*kH*kW, outH, outW] to match weight layout

        # Concat along channel dim: [N, kH*kW*C, outH, outW]
        # Order: [samples_k00_allC, samples_k01_allC, ...]
        stacked = mb.concat(values=sampled_features, axis=1, name=f"{node.name}_stacked")

        # Reshape weights from [out_ch, in_ch/groups, kH, kW] to match stacked layout
        # Weight layout: [out, in, kH, kW] - need to transpose to [out, kH, kW, in]
        # then flatten to [out, kH*kW*in, 1, 1]
        weight_transposed = mb.transpose(x=weight, perm=[0, 2, 3, 1], name=f"{node.name}_weight_transpose")
        weight_shape_flat = [out_channels, kH * kW * int(in_ch_per_group), 1, 1]
        weight_reshaped = mb.reshape(x=weight_transposed, shape=weight_shape_flat, name=f"{node.name}_weight_reshape")

        # Apply 1x1 conv (equivalent to the weighted sum over kernel positions)
        result = mb.conv(
            x=stacked,
            weight=weight_reshaped,
            bias=bias,
            strides=[1, 1],
            pad_type="valid",
            dilations=[1, 1],
            groups=groups,
            name=node.name
        )

        context.add(result)

    print("✅ Registered proper deform_conv2d converter (using grid_sample decomposition)")


def convert_birefnet(output_path: str, input_size: int = 512):
    """Convert BiRefNet to CoreML using HuggingFace cached pretrained weights."""
    import coremltools as ct
    from safetensors.torch import load_file
    import os

    # HARDCODED PATHS - BiRefNet from HuggingFace hub cache
    HF_CACHE_DIR = os.path.expanduser("~/.cache/huggingface/hub/models--ZhengPeng7--BiRefNet/snapshots/26e7919b869d089e5096e898c0492898f935604c")
    HF_CACHE_WEIGHTS = os.path.join(HF_CACHE_DIR, "model.safetensors")

    # Add HF cache to path for birefnet module
    sys.path.insert(0, HF_CACHE_DIR)

    # Import BiRefNet - need to patch relative import first
    birefnet_path = os.path.join(HF_CACHE_DIR, "birefnet.py")
    with open(birefnet_path, 'r') as f:
        birefnet_code = f.read()

    # Patch .item() issue and relative import
    import re
    # Fix: [x.item() for x in torch.linspace(a, b, c)] -> torch.linspace(a, b, c).tolist()
    birefnet_code = re.sub(
        r'\[x\.item\(\) for x in (torch\.linspace\([^)]+\))\]',
        r'\1.tolist()',
        birefnet_code
    )
    birefnet_code = birefnet_code.replace(
        'from .BiRefNet_config import BiRefNetConfig',
        'from BiRefNet_config import BiRefNetConfig'
    )

    # Execute patched code
    exec(compile(birefnet_code, birefnet_path, 'exec'), globals())

    # BiRefNet and BiRefNetConfig are now in globals()

    # Register decomposed converter
    register_deform_conv2d_decomposed()

    print(f"\nLoading BiRefNet from HuggingFace cache...")
    print(f"  Dir: {HF_CACHE_DIR}")
    print(f"  Weights: {HF_CACHE_WEIGHTS}")

    # Load config and create model
    config = BiRefNetConfig()
    model = BiRefNet(config)

    # Load pretrained weights
    state_dict = load_file(HF_CACHE_WEIGHTS)
    model.load_state_dict(state_dict)
    model.eval()
    model.cpu()

    print(f"Tracing model with input size {input_size}x{input_size}...")
    x = torch.randn(1, 3, input_size, input_size)

    print("Using torch.jit.trace...")
    with torch.no_grad():
        traced = torch.jit.trace(model, x, strict=False)
    print("✅ torch.jit.trace succeeded")

    print("Converting to CoreML...")
    # WORKAROUND: Remove fuse_transpose_matmul pass to avoid GPU NaN bug on macOS Tahoe
    # See COREML_GPU_BUG_ROOT_CAUSE.py for details
    pipeline = ct.PassPipeline.DEFAULT
    pipeline.remove_passes(['common::fuse_transpose_matmul'])
    print("  Using fixed pass pipeline (removed fuse_transpose_matmul to avoid GPU bug)")

    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name="image", shape=(1, 3, input_size, input_size))],
        outputs=[ct.TensorType(name="mask")],
        minimum_deployment_target=ct.target.iOS18,
        compute_units=ct.ComputeUnit.CPU_AND_GPU,
        compute_precision=ct.precision.FLOAT32,  # Force FP32 for debugging
        pass_pipeline=pipeline,  # Use fixed pipeline
    )

    print(f"Saving to {output_path}...")
    mlmodel.save(output_path)

    print(f"\n✅ Conversion complete!")
    print(f"   Output: {output_path}")
    print(f"   Input: image [1, 3, {input_size}, {input_size}]")
    print(f"   Output: mask [1, 1, {input_size}, {input_size}]")
    print(f"   Note: DeformConv2D approximated with regular conv")

    return mlmodel


def load_weights_and_convert(weights_path: str, output_path: str, input_size: int = 512):
    """Convert BiRefNet with pretrained weights."""
    import coremltools as ct
    from models.birefnet import BiRefNet
    from safetensors.torch import load_file

    register_deform_conv2d_decomposed()

    print(f"\nCreating BiRefNet model...")
    model = BiRefNet(bb_pretrained=False)

    print(f"Loading weights from {weights_path}...")
    if weights_path.endswith('.safetensors'):
        state_dict = load_file(weights_path)
    else:
        state_dict = torch.load(weights_path, map_location='cpu')

    model.load_state_dict(state_dict)
    model.eval()
    model.cpu()

    print(f"Tracing model...")
    x = torch.randn(1, 3, input_size, input_size)
    with torch.no_grad():
        traced = torch.jit.trace(model, x, strict=False)

    print("Converting to CoreML...")
    # WORKAROUND: Remove fuse_transpose_matmul pass to avoid GPU NaN bug on macOS Tahoe
    pipeline = ct.PassPipeline.DEFAULT
    pipeline.remove_passes(['common::fuse_transpose_matmul'])

    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name="image", shape=(1, 3, input_size, input_size))],
        minimum_deployment_target=ct.target.iOS16,
        compute_units=ct.ComputeUnit.CPU_AND_GPU,
        pass_pipeline=pipeline,
    )

    print(f"Saving to {output_path}...")
    mlmodel.save(output_path)
    print("✅ Done!")
    print("Note: DeformConv2D layers approximated with regular conv")

    return mlmodel


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert BiRefNet to CoreML")
    parser.add_argument("--weights", type=str, help="Path to weights (.pth or .safetensors)")
    parser.add_argument("--output", type=str, default="BiRefNet.mlpackage")
    parser.add_argument("--size", type=int, default=512, help="Input size")
    parser.add_argument("--test", action="store_true", help="Test with random weights")

    args = parser.parse_args()

    if args.test or not args.weights:
        print("Converting with random weights (for testing pipeline)...")
        convert_birefnet(args.output, args.size)
    else:
        load_weights_and_convert(args.weights, args.output, args.size)
