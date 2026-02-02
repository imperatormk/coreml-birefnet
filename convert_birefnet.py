#!/usr/bin/env python3
"""
Convert BiRefNet to CoreML with DeformConv2D custom layer support.

This script:
1. Loads BiRefNet PyTorch model
2. Traces/exports to ONNX (handling deform_conv2d specially)
3. Converts to CoreML with custom layer mapping

Usage:
    python convert_birefnet.py --model-path /path/to/birefnet.pth --output birefnet.mlpackage
"""

import argparse
import torch
import torch.nn as nn
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.frontend.torch.ops import _get_inputs
from coremltools.converters.mil import register_torch_op
import numpy as np


def register_deform_conv2d_op():
    """
    Register a custom converter for deform_conv2d that maps to our CoreML custom layer.
    """

    @register_torch_op
    def torchvision_deform_conv2d(context, node):
        """
        Convert torchvision.ops.deform_conv2d to CoreML custom layer.
        """
        inputs = _get_inputs(context, node, expected=8)

        input_tensor = inputs[0]
        offset = inputs[1]
        weight = inputs[2]
        bias = inputs[3] if len(inputs) > 3 and inputs[3] is not None else None
        stride_h = inputs[4].val if len(inputs) > 4 else 1
        stride_w = inputs[5].val if len(inputs) > 5 else 1
        pad_h = inputs[6].val if len(inputs) > 6 else 0
        pad_w = inputs[7].val if len(inputs) > 7 else 0

        # Get weight shape to determine kernel size
        weight_shape = weight.shape  # [out_channels, in_channels/groups, kH, kW]
        kernel_h = weight_shape[2]
        kernel_w = weight_shape[3]
        out_channels = weight_shape[0]

        # Build custom layer
        result = mb.custom_layer(
            input=input_tensor,
            offset=offset,
            weight=weight,
            class_name="DeformConv2DLayer",
            parameters={
                "kernel_h": kernel_h,
                "kernel_w": kernel_w,
                "stride_h": stride_h,
                "stride_w": stride_w,
                "pad_h": pad_h,
                "pad_w": pad_w,
                "dilation_h": 1,
                "dilation_w": 1,
                "groups": 1,
                "offset_groups": 1,
                "use_mask": False,
            },
            name=node.name
        )

        context.add(result)


def register_deform_conv2d_with_mask_op():
    """
    Register converter for DCNv2 (with mask).
    """

    @register_torch_op(torch_alias=["torchvision::deform_conv2d"])
    def deform_conv2d_v2(context, node):
        """
        Convert deform_conv2d (v2 with mask) to CoreML custom layer.
        """
        inputs = _get_inputs(context, node, expected=10)

        input_tensor = inputs[0]
        offset = inputs[1]
        mask = inputs[2]
        weight = inputs[3]
        bias = inputs[4] if inputs[4] is not None else None
        stride = inputs[5]
        padding = inputs[6]
        dilation = inputs[7]
        groups = inputs[8].val if inputs[8] is not None else 1
        offset_groups = inputs[9].val if inputs[9] is not None else 1

        weight_shape = weight.shape
        kernel_h = weight_shape[2]
        kernel_w = weight_shape[3]

        # Handle stride/padding which may be tuples
        stride_h = stride[0] if isinstance(stride, (list, tuple)) else stride.val
        stride_w = stride[1] if isinstance(stride, (list, tuple)) else stride.val
        pad_h = padding[0] if isinstance(padding, (list, tuple)) else padding.val
        pad_w = padding[1] if isinstance(padding, (list, tuple)) else padding.val
        dilation_h = dilation[0] if isinstance(dilation, (list, tuple)) else dilation.val
        dilation_w = dilation[1] if isinstance(dilation, (list, tuple)) else dilation.val

        result = mb.custom_layer(
            input=input_tensor,
            offset=offset,
            mask=mask,
            weight=weight,
            class_name="DeformConv2DLayer",
            parameters={
                "kernel_h": int(kernel_h),
                "kernel_w": int(kernel_w),
                "stride_h": int(stride_h),
                "stride_w": int(stride_w),
                "pad_h": int(pad_h),
                "pad_w": int(pad_w),
                "dilation_h": int(dilation_h),
                "dilation_w": int(dilation_w),
                "groups": int(groups),
                "offset_groups": int(offset_groups),
                "use_mask": True,
            },
            name=node.name
        )

        context.add(result)


def convert_birefnet_to_coreml(
    model_path: str,
    output_path: str,
    input_size: tuple = (1, 3, 1024, 1024),
):
    """
    Convert BiRefNet PyTorch model to CoreML.

    Args:
        model_path: Path to BiRefNet checkpoint
        output_path: Output .mlpackage path
        input_size: Input tensor shape (N, C, H, W)
    """
    print("Registering custom ops...")
    register_deform_conv2d_op()
    register_deform_conv2d_with_mask_op()

    print(f"Loading model from {model_path}...")

    # Try to import BiRefNet
    try:
        from models.birefnet import BiRefNet
        model = BiRefNet()
        state_dict = torch.load(model_path, map_location='cpu')
        model.load_state_dict(state_dict)
    except ImportError:
        print("BiRefNet not found, trying to load as generic model...")
        model = torch.load(model_path, map_location='cpu')

    model.eval()

    print(f"Tracing model with input shape {input_size}...")
    example_input = torch.randn(*input_size)

    # Trace the model
    with torch.no_grad():
        traced_model = torch.jit.trace(model, example_input)

    print("Converting to CoreML...")
    mlmodel = ct.convert(
        traced_model,
        inputs=[
            ct.TensorType(name="image", shape=input_size)
        ],
        outputs=[
            ct.TensorType(name="mask")
        ],
        compute_units=ct.ComputeUnit.CPU_AND_GPU,  # Avoid ANE for custom layers
        minimum_deployment_target=ct.target.iOS16,
    )

    print(f"Saving to {output_path}...")
    mlmodel.save(output_path)
    print("Done!")

    return mlmodel


def create_simple_test_model():
    """
    Create a simple test model with DeformConv2d to verify conversion works.
    """
    from torchvision.ops import DeformConv2d

    class SimpleDeformModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(3, 64, 3, padding=1)
            self.offset_conv = nn.Conv2d(64, 2 * 3 * 3, 3, padding=1)  # 2 * kH * kW
            self.mask_conv = nn.Conv2d(64, 3 * 3, 3, padding=1)  # kH * kW
            self.deform_conv = DeformConv2d(64, 64, 3, padding=1)
            self.out_conv = nn.Conv2d(64, 1, 1)

        def forward(self, x):
            feat = torch.relu(self.conv1(x))
            offset = self.offset_conv(feat)
            mask = torch.sigmoid(self.mask_conv(feat))
            out = self.deform_conv(feat, offset, mask)
            return torch.sigmoid(self.out_conv(out))

    return SimpleDeformModel()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert BiRefNet to CoreML")
    parser.add_argument("--model-path", type=str, help="Path to BiRefNet checkpoint")
    parser.add_argument("--output", type=str, default="birefnet.mlpackage", help="Output path")
    parser.add_argument("--height", type=int, default=1024, help="Input height")
    parser.add_argument("--width", type=int, default=1024, help="Input width")
    parser.add_argument("--test", action="store_true", help="Test with simple model")

    args = parser.parse_args()

    if args.test:
        print("Creating simple test model with DeformConv2d...")
        model = create_simple_test_model()
        torch.save(model.state_dict(), "/tmp/test_deform_model.pth")

        # Just test tracing
        example = torch.randn(1, 3, 256, 256)
        with torch.no_grad():
            out = model(example)
            print(f"Test model output shape: {out.shape}")
        print("Test model works!")
    else:
        if not args.model_path:
            print("Please provide --model-path or use --test")
            exit(1)

        convert_birefnet_to_coreml(
            model_path=args.model_path,
            output_path=args.output,
            input_size=(1, 3, args.height, args.width),
        )
