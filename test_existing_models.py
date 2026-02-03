#!/usr/bin/env python3
"""Test existing converted BiRefNet models to compare CPU vs GPU."""

import coremltools as ct
import numpy as np
from PIL import Image
import os

def test_model(model_path, name):
    """Test a CoreML model on CPU vs GPU."""
    print(f"\n{'='*60}")
    print(f"Testing: {name}")
    print(f"Path: {model_path}")
    print(f"{'='*60}")

    if not os.path.exists(model_path):
        print(f"  NOT FOUND")
        return

    print("Loading CPU model...")
    model_cpu = ct.models.MLModel(model_path, compute_units=ct.ComputeUnit.CPU_ONLY)

    print("Loading GPU model...")
    model_gpu = ct.models.MLModel(model_path, compute_units=ct.ComputeUnit.CPU_AND_GPU)

    # Get input name
    input_name = model_cpu.get_spec().description.input[0].name
    print(f"Input name: {input_name}")

    # Test with different inputs
    inputs = {
        'random': np.random.randn(1, 3, 512, 512).astype(np.float32),
        'blob': np.zeros((1, 3, 512, 512), dtype=np.float32),
        'normalized_blob': np.zeros((1, 3, 512, 512), dtype=np.float32),
    }
    inputs['blob'][:, :, 150:350, 150:350] = 1.0

    # Normalized blob (like real preprocessing)
    mean = np.array([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1)
    std = np.array([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1)
    inputs['normalized_blob'][:, :, 150:350, 150:350] = 1.0
    inputs['normalized_blob'] = (inputs['normalized_blob'] - mean) / std

    # Load real image if available
    cat_path = '/Users/zimski/Downloads/cat.png'
    if os.path.exists(cat_path):
        img = Image.open(cat_path).convert('RGB').resize((512, 512))
        img_np = np.array(img).astype(np.float32) / 255.0
        img_normalized = (img_np - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
        inputs['cat_image'] = img_normalized.transpose(2, 0, 1)[np.newaxis, ...].astype(np.float32)

    print("\nResults:")
    print("-" * 60)

    for input_name_label, test_input in inputs.items():
        out_cpu = list(model_cpu.predict({input_name: test_input}).values())[0]
        out_gpu = list(model_gpu.predict({input_name: test_input}).values())[0]

        diff = np.abs(out_cpu - out_gpu).max()
        if out_cpu.std() > 1e-6 and out_gpu.std() > 1e-6:
            corr = np.corrcoef(out_cpu.flatten(), out_gpu.flatten())[0,1]
        else:
            corr = 1.0 if np.allclose(out_cpu, out_gpu) else 0.0

        status = "PASS" if corr > 0.9 else "FAIL"
        print(f"  {input_name_label:20s}: diff={diff:8.4f}, corr={corr:7.4f}, CPU_std={out_cpu.std():7.4f}, GPU_std={out_gpu.std():7.4f}  [{status}]")


if __name__ == "__main__":
    models = [
        ("BiRefNet_gpu.mlpackage", "iOS16 FP32"),
        ("BiRefNet_ios18.mlpackage", "iOS18 FP32"),
        ("BiRefNet_fp32.mlpackage", "iOS16 FP32 (alt)"),
    ]

    for path, name in models:
        test_model(path, name)

    print("\n" + "="*60)
    print("Summary: All tests with corr > 0.9 are PASS")
    print("="*60)
