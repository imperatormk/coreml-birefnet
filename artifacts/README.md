# Artifacts

These are the working artifacts from the [final ANE investigation](../ANE_DISPATCH_FINDINGS.md). Everything here is gitignored - regenerate with the build scripts in the repo root.

## Files

### `BiRefNet_full_ane_256.mlpackage` / `.mlmodelc` (~447 MB each)
Full BiRefNet at 256² with the rank-5 Swin patch (`swin_ane_friendly_patch.py`) and real grid_sample-based deformable conv (`deform_conv_grid_sample.py`). **The only ANE-compileable variant of BiRefNet we found.**

- ANE compile (first load on M1 Pro): **78 s**
- ANE steady-state inference: **199 ms**
- GPU steady-state inference: **106 ms** (still wins)
- Output range differs noticeably between compute units (fp16 ANE numerics drift)

Regenerate:
```bash
python ../build_full_anefriendly.py --output BiRefNet_full_ane_256.mlpackage --size 256
xcrun coremlc compile BiRefNet_full_ane_256.mlpackage .
```

### `BiRefNet_full_ane_512.mlpackage` / `.mlmodelc` (~452 MB each)
Same recipe at 512². **Compile killed at 30 minutes - never finished.** Kept as the negative-result artifact for the findings doc.

Regenerate:
```bash
python ../build_full_anefriendly.py --output BiRefNet_full_ane_512.mlpackage --size 512
xcrun coremlc compile BiRefNet_full_ane_512.mlpackage .
```

### `ane_compiler_log_512_60s.txt` (~4.1 MB, 30k lines)
Live `ANECompilerService` log captured via `/usr/bin/log stream` while the 512² compile was grinding. Contains the smoking-gun lines:

- `Inserting 526 ctx transfers in total` - the graph-fallback insertion that explains the blowup
- `Fallback segment 262: 9583-9583` - single-op CPU/GPU fallback chunks
- `(0 1)` / `(1 1)` per-layer ANE-eligibility flags for ~9,600 layers
- Espresso pass names (`pass_unpack_layers`, `cpu_context_transfer_algo`, etc.)

This is the diagnostic that revealed the *real* cause of the compile-time blowup - see [Round 7 in the findings doc](../ANE_DISPATCH_FINDINGS.md).

Regenerate (Mac, requires zsh awareness - `log` is a builtin, must use absolute path):
```bash
# Terminal A
swift run --package-path ../AneProbe AneLoadTimer ./BiRefNet_full_ane_512.mlmodelc
# Terminal B
/usr/bin/log stream --predicate 'process == "ANECompilerService"' \
  --style compact --info --debug > ane_compiler_log_512_60s.txt
# Ctrl+C after ~60 seconds
```

### `full_ane_256_bench.log` (~500 B)
Output of `AneBench` on the 256² model - the three-way (cpuOnly / cpuAndGPU / .all) Mac comparison referenced in the README's TL;DR table.

### `full_ane_512_timing.log` (~150 B)
Output of `AneLoadTimer` on the 512² model. Shows the SwiftPM build line and then nothing - `timeout(1)` killed the timer before the compile finished. Kept as evidence that the compile didn't return within the cap.

## Why preserve these

The `.mlpackage` and `.mlmodelc` are the only "ANE-real" BiRefNet artifacts that exist. They take 30+ minutes of single-threaded CPU to regenerate, and the 512² one *can't* be regenerated to a working state. The compiler log captures behavior that no Apple-public API exposes - diagnostics of the closed-source ANECompilerService while it was actively struggling with our graph.
