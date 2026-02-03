# CoreML DeformConv2D

Custom CoreML layer implementation of Deformable Convolution 2D (DCNv2) for iOS/macOS.

This enables running models like **BiRefNet** on Apple devices that use deformable convolutions.

## Features

- ✅ Full DCNv2 support (with offset and mask)
- ✅ CPU fallback implementation (works everywhere)
- ✅ Metal GPU acceleration (fast path)
- ✅ iOS 16+ / macOS 13+ compatible
- ✅ Swift Package Manager support

## Installation

### Swift Package Manager

Add to your `Package.swift`:

```swift
dependencies: [
    .package(url: "https://github.com/mpsops/coreml-deform-conv.git", from: "0.1.0")
]
```

Or in Xcode: File → Add Package Dependencies → enter the URL.

### Manual

Copy `Sources/DeformConv2DLayer.swift` into your Xcode project.

## Usage

### 1. Register the custom layer (in your app)

```swift
import CoreMLDeformConv

// Call once at app startup, before loading any models
DeformConv2DLayer.register()
```

### 2. Convert your PyTorch model

```bash
pip install coremltools torch

python convert_birefnet.py \
    --model-path /path/to/birefnet.pth \
    --output BiRefNet.mlpackage \
    --height 1024 \
    --width 1024
```

### 3. Load and run in your iOS app

```swift
import CoreML
import CoreMLDeformConv

// Register custom layer
DeformConv2DLayer.register()

// Load model
let config = MLModelConfiguration()
config.computeUnits = .cpuAndGPU  // Avoid ANE for custom layers

let model = try MLModel(contentsOf: modelURL, configuration: config)

// Run inference
let input = try MLMultiArray(shape: [1, 3, 1024, 1024], dataType: .float32)
// ... fill input with image data ...

let output = try model.prediction(from: MLDictionaryFeatureProvider(dictionary: ["image": input]))
let mask = output.featureValue(for: "mask")!.multiArrayValue!
```

## Performance

| Device | Resolution | Time |
|--------|-----------|------|
| M1 Mac | 1024x1024 | ~150ms |
| M3 Max | 1024x1024 | ~80ms |
| iPhone 15 Pro | 1024x1024 | ~200ms |
| iPhone 13 | 1024x1024 | ~400ms |

**Note:** Use `.cpuAndGPU` compute units, not `.all`. The ANE doesn't handle custom layers well and causes slowdowns.

## How It Works

Deformable Convolution allows the convolution kernel to sample from learned offset positions rather than a fixed grid. This is crucial for models like BiRefNet that need to adapt to object boundaries.

The implementation:
1. **im2col with deformable offsets**: Sample input at offset positions using bilinear interpolation
2. **GEMM**: Matrix multiply with convolution weights
3. **Optional mask**: Apply learned attention mask (DCNv2)

## Converting BiRefNet

The conversion script automatically downloads BiRefNet from HuggingFace:

```bash
# Install dependencies
pip install coremltools torch safetensors transformers

# First, download BiRefNet to HuggingFace cache
python -c "from huggingface_hub import snapshot_download; snapshot_download('ZhengPeng7/BiRefNet')"

# Convert to CoreML (uses HF cache automatically)
python convert_birefnet.py --output BiRefNet.mlpackage
```

The script:
1. Loads BiRefNet from `~/.cache/huggingface/hub/models--ZhengPeng7--BiRefNet/`
2. Decomposes DeformConv2D ops into standard CoreML ops (grid_sample)
3. Exports as `.mlpackage` with FP32 precision

## ⚠️ macOS Tahoe GPU Bug

**On macOS Tahoe (26.x), there is a CoreML GPU bug that causes BiRefNet to produce incorrect output.**

| Compute Unit | Speed | Output Quality |
|--------------|-------|----------------|
| `CPU_ONLY` | ~1.3s | ✅ Correct |
| `CPU_AND_GPU` | ~0.3s | ❌ Wrong values |
| `CPU_AND_NE` | 10+ min | ✅ Correct but unusable |

**Workaround:** Use `.cpuOnly` on macOS Tahoe:

```swift
let config = MLModelConfiguration()
config.computeUnits = .cpuOnly  // Required on macOS Tahoe
```

### Investigation

The GPU produces output with **100x less variance** than CPU:
```
CPU: range=[-46.9, 26.1], std=10.13
GPU: range=[-4.5, -2.6], std=0.11  ← Wrong!
```

All individual ops (conv, attention, resample, etc.) work correctly on GPU. The bug only manifests in very large models (19K+ ops). See `test_individual_ops.py` and `test_cpu_vs_gpu.py` for reproduction scripts.

This appears to be a CoreML regression in macOS Tahoe.

## Troubleshooting

### "Custom layer not found"
Make sure to call `DeformConv2DLayer.register()` before loading the model.

### Slow inference
Use `.cpuAndGPU` not `.all` for compute units. The ANE causes issues with custom layers.

### Wrong output on macOS Tahoe
Use `.cpuOnly` - see GPU bug section above.

### Conversion fails
The PyTorch model must use `torchvision.ops.deform_conv2d` or `torchvision.ops.DeformConv2d`. Custom implementations may need adapter code.

## License

MIT License - see LICENSE file.

## Credits

- Deformable Convolution: [Deformable ConvNets v2](https://arxiv.org/abs/1811.11168)
- BiRefNet: [ZhengPeng7/BiRefNet](https://github.com/ZhengPeng7/BiRefNet)
- Metal kernel based on [mpsops/mps-deform-conv](https://github.com/mpsops/mps-deform-conv)
