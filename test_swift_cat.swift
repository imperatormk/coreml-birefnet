#!/usr/bin/env swift

import Foundation
import CoreML
import AppKit

print("Loading model...")

let modelPath = "/Users/zimski/projects/oss/coreml-deform-conv/BiRefNet_deform.mlpackage"
let url = URL(fileURLWithPath: modelPath)

do {
    print("Compiling model...")
    let compiledURL = try MLModel.compileModel(at: url)

    let config = MLModelConfiguration()
    config.computeUnits = .cpuOnly

    print("Loading compiled model...")
    let model = try MLModel(contentsOf: compiledURL, configuration: config)

    // Load cat image
    print("Loading cat image...")
    let imagePath = "/Users/zimski/Downloads/cat.png"
    guard let image = NSImage(contentsOfFile: imagePath) else {
        print("Failed to load image")
        exit(1)
    }

    guard let cgImage = image.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
        print("Failed to get CGImage")
        exit(1)
    }

    print("Original image size: \(cgImage.width)x\(cgImage.height)")

    // Resize to 512x512
    let targetSize = 512
    let colorSpace = CGColorSpaceCreateDeviceRGB()
    guard let context = CGContext(
        data: nil,
        width: targetSize,
        height: targetSize,
        bitsPerComponent: 8,
        bytesPerRow: targetSize * 4,
        space: colorSpace,
        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
    ) else {
        print("Failed to create context")
        exit(1)
    }

    context.interpolationQuality = .high
    context.draw(cgImage, in: CGRect(x: 0, y: 0, width: targetSize, height: targetSize))

    guard let resizedCG = context.makeImage(),
          let dataProvider = resizedCG.dataProvider,
          let data = dataProvider.data,
          let bytes = CFDataGetBytePtr(data) else {
        print("Failed to get pixel data")
        exit(1)
    }

    // Create input array with ImageNet normalization
    let mean: [Float] = [0.485, 0.456, 0.406]
    let std: [Float] = [0.229, 0.224, 0.225]

    let shape: [NSNumber] = [1, 3, 512, 512]
    let inputArray = try MLMultiArray(shape: shape, dataType: .float32)

    let bytesPerPixel = resizedCG.bitsPerPixel / 8
    let bytesPerRow = resizedCG.bytesPerRow

    for y in 0..<targetSize {
        for x in 0..<targetSize {
            let pixelOffset = y * bytesPerRow + x * bytesPerPixel

            let r = (Float(bytes[pixelOffset]) / 255.0 - mean[0]) / std[0]
            let g = (Float(bytes[pixelOffset + 1]) / 255.0 - mean[1]) / std[1]
            let b = (Float(bytes[pixelOffset + 2]) / 255.0 - mean[2]) / std[2]

            let idx0 = y * targetSize + x
            let idx1 = targetSize * targetSize + y * targetSize + x
            let idx2 = 2 * targetSize * targetSize + y * targetSize + x

            inputArray[idx0] = NSNumber(value: r)
            inputArray[idx1] = NSNumber(value: g)
            inputArray[idx2] = NSNumber(value: b)
        }
    }

    print("Input array created, running inference...")
    let inputFeature = try MLDictionaryFeatureProvider(dictionary: ["image": MLFeatureValue(multiArray: inputArray)])
    let output = try model.prediction(from: inputFeature)

    print("Output features: \(output.featureNames)")

    for name in output.featureNames {
        if let arr = output.featureValue(for: name)?.multiArrayValue {
            print("  \(name): shape=\(arr.shape)")

            var minVal: Float = Float.infinity
            var maxVal: Float = -Float.infinity
            for i in 0..<arr.count {
                let v = arr[i].floatValue
                minVal = min(minVal, v)
                maxVal = max(maxVal, v)
            }
            print("    range: [\(minVal), \(maxVal)]")

            // Save as image
            var pixels = [UInt8](repeating: 0, count: targetSize * targetSize)
            for i in 0..<arr.count {
                let logit = arr[i].floatValue
                let sigmoid = 1.0 / (1.0 + exp(-logit))
                pixels[i] = UInt8(min(255, max(0, sigmoid * 255)))
            }

            let graySpace = CGColorSpaceCreateDeviceGray()
            if let outContext = CGContext(
                data: &pixels,
                width: targetSize,
                height: targetSize,
                bitsPerComponent: 8,
                bytesPerRow: targetSize,
                space: graySpace,
                bitmapInfo: 0
            ), let outCG = outContext.makeImage() {
                let outImage = NSImage(cgImage: outCG, size: NSSize(width: targetSize, height: targetSize))
                if let tiffData = outImage.tiffRepresentation,
                   let bitmap = NSBitmapImageRep(data: tiffData),
                   let pngData = bitmap.representation(using: .png, properties: [:]) {
                    try pngData.write(to: URL(fileURLWithPath: "/tmp/swift_cat_output.png"))
                    print("Saved output to /tmp/swift_cat_output.png")
                }
            }
        }
    }

    print("Done!")

} catch {
    print("Error: \(error)")
}
