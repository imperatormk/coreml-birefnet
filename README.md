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

```python
# Install dependencies
pip install coremltools torch torchvision

# Clone BiRefNet
git clone https://github.com/ZhengPeng7/BiRefNet.git
cd BiRefNet

# Convert (after downloading weights)
python /path/to/convert_birefnet.py \
    --model-path weights/BiRefNet-general-epoch_244.pth \
    --output BiRefNet.mlpackage
```

## Troubleshooting

### "Custom layer not found"
Make sure to call `DeformConv2DLayer.register()` before loading the model.

### Slow inference
Use `.cpuAndGPU` not `.all` for compute units. The ANE causes issues with custom layers.

### Conversion fails
The PyTorch model must use `torchvision.ops.deform_conv2d` or `torchvision.ops.DeformConv2d`. Custom implementations may need adapter code.

## License

MIT License - see LICENSE file.

## Credits

- Deformable Convolution: [Deformable ConvNets v2](https://arxiv.org/abs/1811.11168)
- BiRefNet: [ZhengPeng7/BiRefNet](https://github.com/ZhengPeng7/BiRefNet)
- Metal kernel based on [mpsops/mps-deform-conv](https://github.com/mpsops/mps-deform-conv)
