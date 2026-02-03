#!/usr/bin/env python3
"""
Test all CoreML compute units: CPU, GPU, and Neural Engine.

This script compares BiRefNet output across all compute units
to identify which backends are broken on macOS Tahoe.

Results on macOS Tahoe 26.2:
- CPU_ONLY: Works correctly (~1.3s)
- CPU_AND_GPU: BROKEN - wrong output values
- CPU_AND_NE: Correct output but EXTREMELY slow (10+ minutes!)
"""

import coremltools as ct
import numpy as np
import time
import sys
import os


def test_all_compute_units(model_path):
    """Test model on all compute units."""
    print(f"{'='*60}")
    print(f"Testing: {model_path}")
    print(f"{'='*60}")

    if not os.path.exists(model_path):
        print(f"ERROR: Model not found")
        return

    # Get input name
    spec = ct.utils.load_spec(model_path)
    input_name = spec.description.input[0].name
    print(f"Input name: {input_name}")

    # Create test input
    blob = np.zeros((1, 3, 512, 512), dtype=np.float32)
    blob[:, :, 150:350, 150:350] = 1.0

    compute_units = [
        ("CPU_ONLY", ct.ComputeUnit.CPU_ONLY),
        ("CPU_AND_GPU", ct.ComputeUnit.CPU_AND_GPU),
        # ("CPU_AND_NE", ct.ComputeUnit.CPU_AND_NE),  # Uncomment to test (very slow!)
    ]

    results = {}
    for name, unit in compute_units:
        print(f"\nTesting {name}...")
        try:
            model = ct.models.MLModel(model_path, compute_units=unit)

            # Warmup
            model.predict({input_name: blob})

            # Timed run
            start = time.time()
            out = list(model.predict({input_name: blob}).values())[0]
            elapsed = time.time() - start

            results[name] = {
                'output': out,
                'time': elapsed,
                'min': out.min(),
                'max': out.max(),
                'std': out.std(),
            }

            print(f"  Time: {elapsed*1000:.0f}ms")
            print(f"  Range: [{out.min():.4f}, {out.max():.4f}]")
            print(f"  Std: {out.std():.4f}")

        except Exception as e:
            print(f"  ERROR: {e}")

    # Compare results
    print("\n" + "="*60)
    print("Comparison vs CPU_ONLY")
    print("="*60)

    cpu_out = results.get('CPU_ONLY', {}).get('output')
    if cpu_out is not None:
        for name, data in results.items():
            if name == 'CPU_ONLY':
                continue
            out = data['output']
            diff = np.abs(cpu_out - out).max()
            corr = np.corrcoef(cpu_out.flatten(), out.flatten())[0,1]
            status = "✅ PASS" if corr > 0.9 else "❌ FAIL"
            print(f"  {name}: max_diff={diff:.4f}, corr={corr:.4f} {status}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        model_path = "BiRefNet_gpu.mlpackage"
    else:
        model_path = sys.argv[1]

    test_all_compute_units(model_path)
