# BiRefNet → CoreML on Apple Silicon: Journey + Working Recipe

This is the *how we got here* document. Companion to `ANE_DISPATCH_FINDINGS.md`
(which covers the lower-level ANE / attention-shape experiments).

## TL;DR

After ~2 days of debugging, here's what works:

| Target | Path | Inference time | Status |
|---|---|---|---|
| **Mac M1 Pro / Tahoe 26.3** | Decomposed FP16 mlprogram, `cpuAndGPU` | **230 ms @ 1024²** | ✅ ships |
| **iPhone 14 Pro / iOS 26.2** | Same decomposed FP16 mlprogram | **3.1 s @ 1024²**, **1.92 s @ 512²** | ✅ ships |
| Mac, custom-layer NN-format | `convert_birefnet_custom.py`, CPU evaluate | 26 s @ 1024² | ✅ runs, but CPU-only on macOS Tahoe |
| iPhone, custom-layer NN-format | Same model | OOM (3.2 GB peak espresso RSS, killed by jetsamd at per-process-limit) | ❌ infeasible |

The reporter's claimed numbers in the original README ("M1 ~150 ms @ 1024,
iPhone 15 Pro ~200 ms @ 1024") are not reproducible from the published code path.
Closest we measured on a similar configuration is 230 ms on M1 Pro.

## What "deformable conv on CoreML" actually means in this repo

`torchvision::deform_conv2d` isn't a native CoreML op. There are exactly two
paths in this repo:

1. **Decomposition path** (`convert_birefnet.py`). Replaces `deform_conv2d`
   with a sequence of native CoreML ops: per-kernel-position `mb.resample` (a
   bilinear `grid_sample`) into a column tensor, followed by a 1×1 `mb.conv`
   that consumes all kH·kW samples. For a 7×7 deformable conv this emits
   **49 grid_samples + concat + 1×1 conv per layer**. The numerical math is
   right; the cost is op count, not weight count.

2. **Custom-layer path** (`convert_birefnet_custom.py` + `Sources/DeformConv2DLayer.swift`).
   Routes each `deform_conv2d` to a Swift `MLCustomLayer` class with a
   hand-written Metal kernel. Fast in theory; structurally blocked by
   CoreML's runtime on macOS Tahoe (see "Walls" below).

## Walls hit (in order, with answers)

### Wall 1 — `outputShapes(forInputShapes:)` failed at coremlc layout time
The original `DeformConv2DLayer.swift` computed `out_channels` from
`weights.count`, but CoreML calls `outputShapes` *before* `setWeightData`.
Result: division by zero, layout abort, "Error in laying out custom layer
model in memory."

**Fix**: pass `out_channels` as an explicit `parameters["out_channels"]`
integer at conversion time, and use that in `outputShapes`. The Swift change
is at the top of the class:

```swift
let outChannelsParam: Int

public required init(parameters: [String: Any]) throws {
    // CoreML may pass numerics as NSNumber, not Int. Cast through both.
    func intParam(_ key: String, _ defaultValue: Int) -> Int {
        if let v = parameters[key] as? Int { return v }
        if let v = parameters[key] as? NSNumber { return v.intValue }
        return defaultValue
    }
    self.outChannelsParam = intParam("out_channels", 0)
    ...
}

public func outputShapes(forInputShapes inputShapes: [[NSNumber]]) throws -> [[NSNumber]] {
    ...
    let outChannels = outChannelsParam > 0
        ? outChannelsParam
        : weights.count / (inChannels / groups * kernelHeight * kernelWidth)
    return [[NSNumber(value: batch), NSNumber(value: outChannels),
             NSNumber(value: outH), NSNumber(value: outW)]]
}
```

The Python side passes the parameter via `add_custom`'s `parameters` map (see
`convert_birefnet_custom.py`'s `_emit_deform_custom_layer` helper).

### Wall 2 — `coremlc` accepts the model, but `MLModel(contentsOf:)` warns "I/O error"
The Python `MLModel(contentsOf:)` constructor compiles eagerly and gives a
generic warning when custom-layer compilation runs into anything unusual.
**`xcrun coremlc compile` on the same `.mlmodel` succeeded.** The Python
warning is mostly cosmetic for this case — the compiled `.mlmodelc` is fine.

### Wall 3 — At runtime, CoreML never calls `encode(commandBuffer:inputs:outputs:)` on macOS, only `evaluate` (CPU)
Confirmed in two ways:
- `nm` on the binary: `@objc encode(commandBuffer:inputs:outputs:)` was
  exported with the wrong arity — we initially used `[MTLBuffer]` instead
  of `[MTLTexture]`. CoreML probes for the texture-typed selector via
  `respondsToSelector:` and silently falls back to `evaluate` if it isn't
  found.
- Even after fixing the signature to `[MTLTexture]`, on macOS Tahoe 26.3,
  CoreML's NN runtime never dispatches to Metal. Apple effectively retired
  the GPU path for `MLCustomLayer` in NN-format models in macOS 14 / iOS 17;
  everything routes through BNNSGraph (CPU). Investigation summary is in
  the conversation log; the structural conclusion is documented in `ANE_DISPATCH_FINDINGS.md`.

### Wall 4 — Custom-layer model OOMs on iPhone
The patched custom-layer NN-format BiRefNet, even after FP16 weight
quantization (832 MB on disk), allocates ~3.2 GB peak working set during
espresso plan build. iPhone 14 Pro per-process limit is ~3 GB → killed by
`jetsamd`. `JetsamEvent-2026-05-01-162540.ips` confirms
`reason=per-process-limit`.

NN-format `coremltools.models.neural_network.quantization_utils.quantize_weights`
also crashed at higher input sizes (1024) on certain `loadConstantND` shape
constants whose values exceed FP16's 65504 max. Solved by passing
`AdvancedQuantizedLayerSelector(skip_layer_types=["loadConstant", "loadConstantND"])`
so shape constants stay FP32.

The 3.2 GB working set is a property of NN-format espresso: it allocates
output tensors for every layer up-front and doesn't reuse buffers across
custom-layer boundaries. mlprogram does proper liveness analysis and uses
~470 MB for the same content.

## Known-good recipe

### Mac (M1 Pro / Tahoe 26.3)

1. `python convert_birefnet.py --output BiRefNet_1024_fp16.mlpackage --size 1024`
   - Defaults: FP32 → switch to FP16 by editing `compute_precision=ct.precision.FLOAT16`
   - mlprogram, iOS18 target.
2. Load with:
   ```swift
   let cfg = MLModelConfiguration()
   cfg.computeUnits = .cpuAndGPU            // .all hangs ANE compile on this graph
   cfg.allowLowPrecisionAccumulationOnGPU = false  // counterintuitive: false is faster here
   if #available(macOS 14.4, *) {
       cfg.optimizationHints.reshapeFrequency = .infrequent
   }
   ```
3. Predict with `MLDictionaryFeatureProvider(dictionary: ["image": ...])`.

### iPhone (14 Pro / iOS 26.2)

Same model & config. Skip warmup at startup (it allocates the full
activation graph at app launch and risks OOM on a cold start) — defer warmup
to first user prediction:
```swift
#if canImport(UIKit)
log("  (warmup deferred until first prediction)")
#else
// run warmup synchronously on macOS only
#endif
```

### Bundling

Drop the `.mlpackage` into the app target. Xcode pre-compiles it to
`.mlmodelc` during build; load with `MLModel(contentsOf: bundleURL)` —
**no need to call `MLModel.compileModel(at:)`** when the bundled artifact
is already `.mlmodelc` (saves a few seconds on cold start).

## Tracing notes (for future debugging)

### What the per-op dispatch actually is
The Swift CLI in `AneProbe/` calls `MLComputePlan.load(contentsOf:)` and
prints which compute device CoreML *prefers* for each op. Run as:

```
cd AneProbe && swift run AneProbe /path/to/model.mlmodelc
```

Caveat: this is a static "eligibility" report from CoreML's planner, not
what actually runs on iPhone. Real bench measurements (the in-app smoke
test) are ground truth. Discrepancies between the two are the most useful
findings — see `ANE_DISPATCH_FINDINGS.md`.

### Confirming jetsam vs other crash causes
```
brew install libimobiledevice
idevicecrashreport -k /tmp/iphone_crashes
ls -t /tmp/iphone_crashes/JetsamEvent*.ips | head -1 | xargs cat
```
Look for `reason=per-process-limit` and the per-process `rpages` (×16384 for
bytes). Anything ≥3 GB on iPhone 14 Pro is the limit.

### Pulling the device's stdout
`xcrun devicectl device process launch --console --device <UDID> com.demo.BiRefNetDemo`
attaches stdout/stderr. NSLog from the app shows up here. Useful for
collecting smoke-test output without touching the phone.

### Building + installing without Xcode UI
```
xcodebuild -project BiRefNetDemo.xcodeproj -scheme BiRefNetDemo \
  -configuration Debug \
  -destination 'platform=iOS,id=<DEVICE_UDID>' \
  -allowProvisioningUpdates build
xcrun devicectl device install app --device <DEVICE_UDID> path/to/.app
xcrun devicectl device process launch --device <DEVICE_UDID> com.demo.BiRefNetDemo
```
Set `DEVELOPMENT_TEAM = <YOUR_TEAM_ID>` in `project.pbxproj` first.

## Open questions not yet answered

1. **Will `cpuAndNE` work** on this graph if we explicitly skip GPU? We never
   tried; both `.all` and forced-ANE compiles hung.
2. **Does iOS 18+ change the `MLCustomLayer` GPU dispatch story?** Reportedly
   yes for mlprogram (which still doesn't support custom layers), no for NN.
3. **Is there a backbone swap that keeps BiRefNet quality but is pure-conv?**
   ConvNeXt-V2 is the obvious candidate. Untested.
4. **Does coremltools 9.x support `mb.custom`** for mlprogram? At time of
   writing, no — mlprogram has no custom-layer escape hatch. NN format only.

## Files of interest

| Path | Purpose |
|---|---|
| `convert_birefnet.py` | Decomposition path (the working one) |
| `convert_birefnet_optimized.py` | Single-resample decomposition attempt — same speed, no-op |
| `convert_birefnet_custom.py` | Custom-layer NN-format conversion + spec patcher |
| `Sources/DeformConv2DLayer.swift` | The custom layer (with `out_channels` fix and texture-typed encode) |
| `build_ane_test.py` | Toy models for ANE behavior bisection |
| `AneProbe/` | Swift CLI for `MLComputePlan` introspection |
| `BiRefNetDemo/` | macOS+iOS demo app, sideloadable |
| `ANE_DISPATCH_FINDINGS.md` | The lower-level "what makes ANE happy" findings |

Date: 2026-05-01
