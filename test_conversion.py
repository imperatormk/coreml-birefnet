#!/usr/bin/env python3
"""
Test the full BiRefNet → CoreML conversion pipeline.
"""

import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import sys
import os

# Add BiRefNet to path
sys.path.insert(0, '/Users/zimski/projects/oss/BiRefNet')


def test_birefnet_loads():
    """Test that BiRefNet loads correctly with HuggingFace."""
    print("=" * 60)
    print("Step 1: Loading BiRefNet from HuggingFace")
    print("=" * 60)

    from transformers import AutoModelForImageSegmentation

    model = AutoModelForImageSegmentation.from_pretrained(
        "ZhengPeng7/BiRefNet",
        trust_remote_code=True
    )
    model.eval()

    print(f"✅ Model loaded successfully")
    print(f"   Type: {type(model)}")

    return model


def test_forward_pass(model):
    """Test forward pass works on MPS."""
    print("\n" + "=" * 60)
    print("Step 2: Testing forward pass")
    print("=" * 60)

    # Use MPS if available
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    print(f"   Device: {device}")

    model = model.to(device)

    # Create dummy input
    x = torch.randn(1, 3, 512, 512).to(device)

    with torch.no_grad():
        output = model(x)

    if isinstance(output, (list, tuple)):
        output = output[0]

    print(f"✅ Forward pass successful")
    print(f"   Input shape: {x.shape}")
    print(f"   Output shape: {output.shape}")

    return output


def test_trace_model(model):
    """Test tracing the model for CoreML conversion."""
    print("\n" + "=" * 60)
    print("Step 3: Tracing model for export")
    print("=" * 60)

    model = model.cpu()
    model.eval()

    # Dummy input
    x = torch.randn(1, 3, 512, 512)

    try:
        with torch.no_grad():
            traced = torch.jit.trace(model, x)
        print("✅ Model traced successfully")
        return traced
    except Exception as e:
        print(f"❌ Tracing failed: {e}")

        # Try to identify which op failed
        print("\nAttempting to find problematic ops...")

        # Check for deform_conv2d
        has_deform = False
        for name, module in model.named_modules():
            if 'deform' in name.lower() or 'dcn' in name.lower():
                has_deform = True
                print(f"   Found deformable conv: {name} ({type(module)})")

        if has_deform:
            print("\n⚠️  Model uses DeformConv2d which needs special handling for CoreML")

        return None


def test_coreml_conversion(traced_model):
    """Test CoreML conversion."""
    print("\n" + "=" * 60)
    print("Step 4: Converting to CoreML")
    print("=" * 60)

    if traced_model is None:
        print("⚠️  Skipping - no traced model available")
        return None

    try:
        import coremltools as ct

        mlmodel = ct.convert(
            traced_model,
            inputs=[ct.TensorType(name="image", shape=(1, 3, 512, 512))],
            minimum_deployment_target=ct.target.iOS16,
        )

        print("✅ CoreML conversion successful")

        # Save it
        output_path = "/tmp/birefnet_test.mlpackage"
        mlmodel.save(output_path)
        print(f"   Saved to: {output_path}")

        return mlmodel

    except Exception as e:
        print(f"❌ CoreML conversion failed: {e}")

        error_str = str(e)
        if "deform_conv2d" in error_str.lower() or "custom" in error_str.lower():
            print("\n⚠️  This is expected! We need to register the custom op converter.")
            print("   The convert_birefnet.py script handles this.")

        return None


def check_deform_conv_ops(model):
    """Analyze the model for DeformConv2d usage."""
    print("\n" + "=" * 60)
    print("Analyzing DeformConv2d usage in model")
    print("=" * 60)

    deform_layers = []

    for name, module in model.named_modules():
        module_type = type(module).__name__
        if 'Deform' in module_type or 'DCN' in module_type:
            deform_layers.append((name, module))
            print(f"   {name}: {module_type}")

            # Get params if available
            if hasattr(module, 'kernel_size'):
                print(f"      kernel_size: {module.kernel_size}")
            if hasattr(module, 'stride'):
                print(f"      stride: {module.stride}")
            if hasattr(module, 'padding'):
                print(f"      padding: {module.padding}")

    if deform_layers:
        print(f"\n   Found {len(deform_layers)} DeformConv layers")
    else:
        print("   No DeformConv layers found (might use functional API)")

    return deform_layers


def main():
    print("BiRefNet → CoreML Conversion Test")
    print("=" * 60)

    # Step 1: Load model
    try:
        model = test_birefnet_loads()
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        return

    # Analyze deform conv usage
    check_deform_conv_ops(model)

    # Step 2: Test forward pass
    try:
        test_forward_pass(model)
    except Exception as e:
        print(f"❌ Forward pass failed: {e}")

    # Step 3: Try tracing
    traced = test_trace_model(model)

    # Step 4: Try CoreML conversion
    if traced:
        test_coreml_conversion(traced)
    else:
        print("\n" + "=" * 60)
        print("SUMMARY")
        print("=" * 60)
        print("""
The model cannot be directly traced/converted because it uses
DeformConv2d which is not a standard ONNX/CoreML op.

To convert BiRefNet to CoreML, you need to:

1. Use our custom CoreML layer (DeformConv2DLayer.swift)
2. Register custom op converters in coremltools
3. Use the convert_birefnet.py script which handles this

OR alternatively:

1. Replace DeformConv2d with standard Conv2d (accuracy loss)
2. Use ONNX Runtime Mobile instead of CoreML
3. Split model: run DeformConv2d on CPU, rest on GPU
""")


if __name__ == "__main__":
    main()
