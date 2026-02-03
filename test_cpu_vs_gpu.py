#!/usr/bin/env python3
"""
Test CoreML model CPU vs GPU divergence.

This script tests the BiRefNet CoreML model on different compute units
to demonstrate the GPU bug on macOS Tahoe (26.x).

Usage:
    python test_cpu_vs_gpu.py BiRefNet_gpu.mlpackage
"""

import coremltools as ct
import numpy as np
import sys
import os

def test_model(model_path):
    """Test a CoreML model on CPU vs GPU."""
    print(f"{'='*60}")
    print(f"Testing: {model_path}")
    print(f"{'='*60}")

    if not os.path.exists(model_path):
        print(f"ERROR: Model not found at {model_path}")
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
    }
    inputs['blob'][:, :, 150:350, 150:350] = 1.0

    print("\nResults:")
    print("-" * 60)

    all_pass = True
    for input_label, test_input in inputs.items():
        out_cpu = list(model_cpu.predict({input_name: test_input}).values())[0]
        out_gpu = list(model_gpu.predict({input_name: test_input}).values())[0]

        diff = np.abs(out_cpu - out_gpu).max()
        if out_cpu.std() > 1e-6 and out_gpu.std() > 1e-6:
            corr = np.corrcoef(out_cpu.flatten(), out_gpu.flatten())[0,1]
        else:
            corr = 1.0 if np.allclose(out_cpu, out_gpu) else 0.0

        status = "PASS" if corr > 0.9 else "FAIL"
        if status == "FAIL":
            all_pass = False

        print(f"  {input_label:15s}: diff={diff:8.4f}, corr={corr:7.4f}, "
              f"CPU_std={out_cpu.std():7.4f}, GPU_std={out_gpu.std():7.4f}  [{status}]")

    print()
    if all_pass:
        print("✅ All tests PASSED - CPU and GPU outputs match")
    else:
        print("❌ Tests FAILED - GPU output differs from CPU")
        print("   This is a CoreML GPU bug on macOS Tahoe (26.x)")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python test_cpu_vs_gpu.py <model.mlpackage>")
        print("\nExample:")
        print("  python test_cpu_vs_gpu.py BiRefNet_gpu.mlpackage")
        sys.exit(1)

    test_model(sys.argv[1])
