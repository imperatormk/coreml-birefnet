#!/usr/bin/env python3
import coremltools as ct
import numpy as np

input_data = np.random.randn(1, 3, 512, 512).astype(np.float32)

print('CPU_ONLY...')
model_cpu = ct.models.MLModel('BiRefNet_gpu.mlpackage', compute_units=ct.ComputeUnit.CPU_ONLY)
out_cpu = list(model_cpu.predict({'image': input_data}).values())[0]
print(f'  range=[{out_cpu.min():.2f}, {out_cpu.max():.2f}], std={out_cpu.std():.2f}')

print('CPU_AND_NE...')
model_ne = ct.models.MLModel('BiRefNet_gpu.mlpackage', compute_units=ct.ComputeUnit.CPU_AND_NE)
out_ne = list(model_ne.predict({'image': input_data}).values())[0]
print(f'  range=[{out_ne.min():.2f}, {out_ne.max():.2f}], std={out_ne.std():.2f}')

diff = np.abs(out_cpu - out_ne).max()
corr = np.corrcoef(out_cpu.flatten(), out_ne.flatten())[0,1]
print(f'CPU vs NE: max_diff={diff:.2f}, corr={corr:.4f}')
