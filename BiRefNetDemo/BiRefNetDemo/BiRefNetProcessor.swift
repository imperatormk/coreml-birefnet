import Foundation
import CoreML
import Vision
import Accelerate
#if canImport(UIKit)
import UIKit
#else
import AppKit
#endif

class BiRefNetProcessor {
    static let shared = BiRefNetProcessor()

    private var model: MLModel?
    // Resolved at load time from the actual model's input shape.
    private(set) var inputSize: Int = 512
    private(set) var loadLog: String = ""

    // ImageNet normalization constants
    private let mean: [Float] = [0.485, 0.456, 0.406]
    private let std: [Float] = [0.229, 0.224, 0.225]

    private init() {
        loadModel()
    }

    private func log(_ message: String) {
        print(message)
        loadLog += message + "\n"
    }

    /// Smoke test for one bundled tiny model: cpuOnly vs cpuAndGPU vs ALL.
    /// Used to compare attention variants for ANE friendliness.
    func runTinyAneSmokeTest(modelName: String = "tiny_ane", inputSize: Int = 256) -> String {
        var out = "=== Smoke test: \(modelName) (size=\(inputSize)) ===\n"
        guard let url = Bundle.main.url(forResource: modelName, withExtension: "mlmodelc")
                       ?? Bundle.main.url(forResource: modelName, withExtension: "mlpackage") else {
            out += "  \(modelName) not bundled\n"
            return out
        }
        for units in [MLComputeUnits.cpuOnly, .cpuAndGPU, .all] {
            let unitName: String
            switch units {
            case .cpuOnly: unitName = "cpuOnly"
            case .cpuAndGPU: unitName = "cpuAndGPU"
            case .all: unitName = "ALL"
            default: unitName = "?"
            }
            let cfg = MLModelConfiguration()
            cfg.computeUnits = units
            do {
                let t0 = Date()
                let m = try MLModel(contentsOf: url, configuration: cfg)
                let loadMs = Date().timeIntervalSince(t0) * 1000
                let arr = try MLMultiArray(
                    shape: [1, 3, NSNumber(value: inputSize), NSNumber(value: inputSize)],
                    dataType: .float32)
                let provider = try MLDictionaryFeatureProvider(
                    dictionary: ["image": MLFeatureValue(multiArray: arr)])
                // 3 warmup runs to fully prime ANE/GPU shader compilation.
                for _ in 0..<3 { _ = try m.prediction(from: provider) }
                var times: [Double] = []
                for _ in 0..<10 {
                    let s = Date()
                    _ = try m.prediction(from: provider)
                    times.append(Date().timeIntervalSince(s) * 1000)
                }
                let sorted = times.sorted()
                let median = sorted[5]
                let p95 = sorted[9]
                let minT = sorted[0]
                let line = "  \(unitName): load=\(String(format: "%.0f", loadMs))ms min=\(String(format: "%.1f", minT)) med=\(String(format: "%.1f", median)) p95=\(String(format: "%.1f", p95))ms"
                NSLog("%@", line)
                out += line + "\n"
            } catch {
                out += "  \(unitName): FAILED \(error.localizedDescription)\n"
            }
        }
        return out
    }

    /// Run smoke tests on all 4 variants and return combined report.
    func runAllAneSmokeTests() -> String {
        var report = "ANE attention-shape comparison\n"
        report += "(8 blocks, dim 192, 256x256 input, fp16)\n\n"
        // tiny_sdpa skipped: F.scaled_dot_product_attention compiles to an MPS
        // kernel whose stack exceeds A16 GPU limits ("sdpa_tile_fwd_8x8x8" abort).
        // tiny_qknorm skipped: CoreML pattern-matches qk-norm + matmul + softmax
        // into the broken sdpa_tile_fwd MPS kernel and crashes on A16.
        for (name, size) in [
            ("tiny_full", 256),
            ("tiny_windowed", 256),         // Swin W-MSA pattern, N=64 per window
            ("tiny_resample", 128),         // Pure grid_sample / deform_conv-style
            ("tiny_sigattn", 256),
            ("tiny_nosoft", 256),
            ("tiny_l2norm", 256),
            ("tiny_full_smallN", 64),       // N=256 (16x16) tokens vs 4096 (64x64)
            ("tiny_sigattn_smallN", 64),
            ("tiny_conv", 256),
        ] {
            report += runTinyAneSmokeTest(modelName: name, inputSize: size) + "\n"
        }
        return report
    }

    private func loadModel() {
        log("=== BiRefNet Model Loading ===")

        // Sources of a BiRefNet model, in order of preference.
        // On iOS we prefer the decomposed .mlmodelc (no custom layers, smaller
        // espresso working set) since the custom-layer NN-format model exceeds
        // the per-process memory limit.
        // On macOS we still try custom-layer first to keep that path tested.
        // Each entry is (url, alreadyCompiled).
        var candidates: [(URL, Bool)] = []
        // Bundled BiRefNet at 1024² (Xcode aliases BiRefNet_1024_fp16 → BiRefNet_deform on bundle).
        // ANE-eligible variants were dropped: ANE compile hangs at 1024² regardless of variant.
        for name in ["BiRefNet_1024_fp16", "BiRefNet_deform"] {
            if let url = Bundle.main.url(forResource: name, withExtension: "mlmodelc") {
                candidates.append((url, true))
            }
        }
        #if !canImport(UIKit)
        let fallback = URL(fileURLWithPath:
            "/Users/zimski/projects/oss/coreml-deform-conv/BiRefNet_GPU_Fixed.mlpackage")
        if FileManager.default.fileExists(atPath: fallback.path) {
            candidates.append((fallback, false))
        }
        #endif

        for (url, alreadyCompiled) in candidates {
            log("Checking: \(url.lastPathComponent)")
            do {
                let config = MLModelConfiguration()
                // .cpuAndGPU is the honest deployable config — .all hangs ANE compile
                // for full BiRefNet at 1024² (>7 min on iPhone, indefinite on Mac) and
                // silently falls back to GPU anyway. See ANE_DISPATCH_FINDINGS.md.
                config.computeUnits = .cpuAndGPU
                config.allowLowPrecisionAccumulationOnGPU = false
                if #available(iOS 17.4, macOS 14.4, *) {
                    config.optimizationHints.reshapeFrequency = .infrequent
                }
                if #available(iOS 18.0, macOS 15.0, *) {
                    config.optimizationHints.specializationStrategy = .fastPrediction
                }
                let compiledURL: URL
                if alreadyCompiled {
                    compiledURL = url
                } else {
                    compiledURL = try MLModel.compileModel(at: url)
                    log("  Compiled to: \(compiledURL.lastPathComponent)")
                }
                model = try MLModel(contentsOf: compiledURL, configuration: config)
                log("✓ Loaded model: \(url.lastPathComponent)")
                // Auto-detect input spatial size from model description.
                if let m = model,
                   let imgDesc = m.modelDescription.inputDescriptionsByName["image"],
                   let constraint = imgDesc.multiArrayConstraint {
                    let shape = constraint.shape.map { $0.intValue }
                    // Expect [1,3,H,W]; H==W in our models.
                    if let last = shape.last, last > 0 {
                        self.inputSize = last
                        log("  Detected inputSize=\(last)")
                    }
                }
                logModelInfo()

                // Warmup is skipped on iOS to keep startup memory low.
                // On macOS we still warm so the first prediction isn't slow.
                #if !canImport(UIKit)
                if let m = model {
                    log("  Running warmup inference...")
                    let warmupArray = try MLMultiArray(shape: [1, 3, NSNumber(value: inputSize),
                                                                NSNumber(value: inputSize)],
                                                       dataType: .float32)
                    let provider = try MLDictionaryFeatureProvider(
                        dictionary: ["image": MLFeatureValue(multiArray: warmupArray)])
                    _ = try m.prediction(from: provider)
                    log("  Warmup complete")
                }
                #else
                log("  (warmup deferred until first prediction)")
                #endif
                return
            } catch {
                log("✗ Failed: \(error)")
            }
        }

        log("⚠️ Warning: Could not load any BiRefNet model!")
    }

    private func logModelInfo() {
        guard let model = model else { return }
        log("Model inputs: \(model.modelDescription.inputDescriptionsByName.keys)")
        log("Model outputs: \(model.modelDescription.outputDescriptionsByName.keys)")
        for (name, desc) in model.modelDescription.inputDescriptionsByName {
            if let constraint = desc.multiArrayConstraint {
                log("  \(name): shape=\(constraint.shape), type=\(constraint.dataType.rawValue)")
            }
        }
        for (name, desc) in model.modelDescription.outputDescriptionsByName {
            if let constraint = desc.multiArrayConstraint {
                log("  \(name): shape=\(constraint.shape), type=\(constraint.dataType.rawValue)")
            }
        }
    }

    func process(image: PlatformImage, log: @escaping (String) -> Void) throws -> PlatformImage {
        log("=== Processing Image ===")

        guard let model = model else {
            log("✗ Model not loaded!")
            throw ProcessorError.modelNotLoaded
        }

        // Convert NSImage to CGImage
        guard let cgImage = image.platformCGImage else {
            log("✗ Failed to get CGImage from NSImage")
            throw ProcessorError.invalidImage
        }
        log("Input image: \(cgImage.width)x\(cgImage.height), bpp=\(cgImage.bitsPerPixel)")

        // Resize to model input size
        guard let resizedImage = resize(cgImage: cgImage, to: CGSize(width: inputSize, height: inputSize)) else {
            log("✗ Failed to resize image")
            throw ProcessorError.resizeFailed
        }
        log("Resized to: \(resizedImage.width)x\(resizedImage.height)")

        // Convert to MLMultiArray with normalization
        let inputArray = try createInputArray(from: resizedImage, log: log)

        // Run inference using a generic feature provider so the same code
        // works for both the .mlpackage and .mlmodel models.
        log("Running inference...")
        let inputFeatures = try MLDictionaryFeatureProvider(
            dictionary: ["image": MLFeatureValue(multiArray: inputArray)])
        let t0 = Date()
        let output = try model.prediction(from: inputFeatures)
        let dt = Date().timeIntervalSince(t0) * 1000
        log("Inference: \(String(format: "%.1f", dt)) ms")

        log("Output features: \(output.featureNames)")

        // Get output array - try both output names (old model uses var_9860, new uses mask)
        let outputArray: MLMultiArray
        if let arr = output.featureValue(for: "mask")?.multiArrayValue {
            outputArray = arr
        } else if let arr = output.featureValue(for: "var_9860")?.multiArrayValue {
            outputArray = arr
        } else {
            log("✗ Could not get output array")
            log("Available outputs: \(output.featureNames)")
            throw ProcessorError.invalidOutput
        }

        log("Output shape: \(outputArray.shape)")

        // Get min/max of output
        var minVal: Float = .infinity
        var maxVal: Float = -.infinity
        for i in 0..<outputArray.count {
            let v = outputArray[i].floatValue
            minVal = min(minVal, v)
            maxVal = max(maxVal, v)
        }
        log("Output range: [\(minVal), \(maxVal)]")

        // Convert output to mask image
        let maskImage = try createMaskImage(from: outputArray)
        log("✓ Created mask image at model resolution")

        // Resize the mask back to the original input image dimensions so the
        // user sees a mask aligned with their source.
        let origW = cgImage.width
        let origH = cgImage.height
        if let maskCG = maskImage.platformCGImage,
           let resized = resize(cgImage: maskCG, to: CGSize(width: origW, height: origH)) {
            log("✓ Resized mask to \(origW)x\(origH)")
            return PlatformImage.from(cgImage: resized, size: CGSize(width: origW, height: origH))
        }
        log("⚠ Could not resize mask; returning model-resolution mask")
        return maskImage
    }

    private func resize(cgImage: CGImage, to size: CGSize) -> CGImage? {
        let width = Int(size.width)
        let height = Int(size.height)

        let colorSpace = CGColorSpaceCreateDeviceRGB()
        guard let context = CGContext(
            data: nil,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width * 4,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else {
            return nil
        }

        context.interpolationQuality = .high
        context.draw(cgImage, in: CGRect(origin: .zero, size: size))

        return context.makeImage()
    }

    private func createInputArray(from cgImage: CGImage, log: @escaping (String) -> Void) throws -> MLMultiArray {
        let width = cgImage.width
        let height = cgImage.height

        log("Creating input array from \(width)x\(height) image")
        log("  bitsPerPixel=\(cgImage.bitsPerPixel), bytesPerRow=\(cgImage.bytesPerRow)")
        log("  colorSpace=\(cgImage.colorSpace?.name ?? "nil" as CFString)")
        log("  alphaInfo=\(cgImage.alphaInfo.rawValue), bitmapInfo=\(cgImage.bitmapInfo.rawValue)")

        // Get pixel data
        guard let dataProvider = cgImage.dataProvider,
              let data = dataProvider.data,
              let bytes = CFDataGetBytePtr(data) else {
            log("✗ Failed to get pixel data")
            throw ProcessorError.invalidImage
        }

        let dataLength = CFDataGetLength(data)
        log("  dataLength=\(dataLength) bytes")

        // Create MLMultiArray [1, 3, H, W]
        let shape: [NSNumber] = [1, 3, NSNumber(value: height), NSNumber(value: width)]
        let array = try MLMultiArray(shape: shape, dataType: .float32)

        let bytesPerPixel = cgImage.bitsPerPixel / 8
        let bytesPerRow = cgImage.bytesPerRow

        // Sample first pixel
        let firstR = bytes[0]
        let firstG = bytes[1]
        let firstB = bytes[2]
        log("  First pixel RGB: (\(firstR), \(firstG), \(firstB))")

        // Fill array with normalized values
        for y in 0..<height {
            for x in 0..<width {
                let pixelOffset = y * bytesPerRow + x * bytesPerPixel

                // RGBA -> RGB, normalize with ImageNet stats
                let r = (Float(bytes[pixelOffset]) / 255.0 - mean[0]) / std[0]
                let g = (Float(bytes[pixelOffset + 1]) / 255.0 - mean[1]) / std[1]
                let b = (Float(bytes[pixelOffset + 2]) / 255.0 - mean[2]) / std[2]

                // Set values in CHW format
                let idx0 = y * width + x                    // channel 0 (R)
                let idx1 = height * width + y * width + x   // channel 1 (G)
                let idx2 = 2 * height * width + y * width + x // channel 2 (B)

                array[idx0] = NSNumber(value: r)
                array[idx1] = NSNumber(value: g)
                array[idx2] = NSNumber(value: b)
            }
        }

        // Log input stats
        var minVal: Float = .infinity
        var maxVal: Float = -.infinity
        for i in 0..<min(1000, array.count) {
            let v = array[i].floatValue
            minVal = min(minVal, v)
            maxVal = max(maxVal, v)
        }
        log("  Input array sample range: [\(minVal), \(maxVal)]")

        return array
    }

    private func createMaskImage(from array: MLMultiArray) throws -> PlatformImage {
        // Output shape may be rank-4 [1, 1, H, W] (mlpackage decomposed model)
        // or rank-5 [1, 1, 1, H, W] (NN-format custom-layer model). Either
        // way the spatial dims are the last two.
        let shapeInts = array.shape.map { $0.intValue }
        let height = shapeInts[shapeInts.count - 2]
        let width = shapeInts[shapeInts.count - 1]

        // Create grayscale image data
        var pixels = [UInt8](repeating: 0, count: width * height)

        for y in 0..<height {
            for x in 0..<width {
                let idx = y * width + x
                let logit = array[idx].floatValue

                // Apply sigmoid
                let sigmoid = 1.0 / (1.0 + exp(-logit))

                // Convert to 0-255
                pixels[idx] = UInt8(min(255, max(0, sigmoid * 255)))
            }
        }

        // Create CGImage
        let colorSpace = CGColorSpaceCreateDeviceGray()
        guard let context = CGContext(
            data: &pixels,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width,
            space: colorSpace,
            bitmapInfo: 0
        ) else {
            throw ProcessorError.imageCreationFailed
        }

        guard let cgImage = context.makeImage() else {
            throw ProcessorError.imageCreationFailed
        }

        return PlatformImage.from(cgImage: cgImage, size: CGSize(width: width, height: height))
    }
}

// MARK: - Input Feature Provider

class BiRefNetInput: MLFeatureProvider {
    let image: MLMultiArray

    var featureNames: Set<String> {
        return ["image"]
    }

    init(image: MLMultiArray) {
        self.image = image
    }

    func featureValue(for featureName: String) -> MLFeatureValue? {
        if featureName == "image" {
            return MLFeatureValue(multiArray: image)
        }
        return nil
    }
}

// MARK: - Errors

enum ProcessorError: LocalizedError {
    case modelNotLoaded
    case invalidImage
    case resizeFailed
    case invalidOutput
    case imageCreationFailed

    var errorDescription: String? {
        switch self {
        case .modelNotLoaded:
            return "BiRefNet model not loaded. Make sure BiRefNet_deform.mlpackage is in the app bundle."
        case .invalidImage:
            return "Could not process the input image."
        case .resizeFailed:
            return "Failed to resize image to model input size."
        case .invalidOutput:
            return "Model output was invalid."
        case .imageCreationFailed:
            return "Failed to create output mask image."
        }
    }
}
