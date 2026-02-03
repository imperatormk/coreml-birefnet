import Foundation
import CoreML
import Vision
import AppKit
import Accelerate

class BiRefNetProcessor {
    static let shared = BiRefNetProcessor()

    private var model: MLModel?
    private let inputSize = 512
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

    private func loadModel() {
        log("=== BiRefNet Model Loading ===")

        // Skip bundle - it has incomplete model. Always compile from mlpackage.
        // Try loading from mlpackage in parent directory
        let paths = [
            "/Users/zimski/projects/oss/coreml-deform-conv/BiRefNet_GPU_Fixed.mlpackage"
        ]

        for path in paths {
            let url = URL(fileURLWithPath: path)
            log("Checking path: \(path)")
            if FileManager.default.fileExists(atPath: url.path) {
                log("  File exists, compiling...")
                do {
                    let config = MLModelConfiguration()
                    config.computeUnits = .cpuAndGPU  // GPU now works! Fixed by removing fuse_transpose_matmul pass
                    let compiledURL = try MLModel.compileModel(at: url)
                    log("  Compiled to: \(compiledURL.path)")
                    model = try MLModel(contentsOf: compiledURL, configuration: config)
                    log("✓ Loaded model from: \(path)")

                    // Warmup run to trigger GPU shader compilation
                    log("  Running warmup inference...")
                    let warmupArray = try MLMultiArray(shape: [1, 3, 512, 512], dataType: .float32)
                    let warmupInput = BiRefNetInput(image: warmupArray)
                    let _ = try model?.prediction(from: warmupInput)
                    log("  Warmup complete")
                    logModelInfo()
                    return
                } catch {
                    log("✗ Failed to load from \(path): \(error)")
                }
            } else {
                log("  File not found")
            }
        }

        log("⚠️ Warning: Could not load BiRefNet model!")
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

    func process(image: NSImage, log: @escaping (String) -> Void) throws -> NSImage {
        log("=== Processing Image ===")

        guard let model = model else {
            log("✗ Model not loaded!")
            throw ProcessorError.modelNotLoaded
        }

        // Convert NSImage to CGImage
        guard let cgImage = image.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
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

        // Run inference
        log("Running inference...")
        let inputFeatures = BiRefNetInput(image: inputArray)
        let output = try model.prediction(from: inputFeatures)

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
        log("✓ Created mask image")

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

    private func createMaskImage(from array: MLMultiArray) throws -> NSImage {
        // Output shape is [1, 1, 512, 512]
        let height = array.shape[2].intValue
        let width = array.shape[3].intValue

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

        return NSImage(cgImage: cgImage, size: NSSize(width: width, height: height))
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
