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

    print("Model description:")
    print("  Inputs: \(model.modelDescription.inputDescriptionsByName.keys)")
    print("  Outputs: \(model.modelDescription.outputDescriptionsByName.keys)")

    // Create input
    let shape: [NSNumber] = [1, 3, 512, 512]
    let inputArray = try MLMultiArray(shape: shape, dataType: .float32)

    // Fill with test values (normalized gray)
    let mean: [Float] = [0.485, 0.456, 0.406]
    let std: [Float] = [0.229, 0.224, 0.225]

    for c in 0..<3 {
        let val = (0.5 - mean[c]) / std[c]
        for i in 0..<(512*512) {
            inputArray[c * 512 * 512 + i] = NSNumber(value: val)
        }
    }

    print("Running inference...")
    let inputFeature = try MLDictionaryFeatureProvider(dictionary: ["image": MLFeatureValue(multiArray: inputArray)])
    let output = try model.prediction(from: inputFeature)

    print("Output features: \(output.featureNames)")

    for name in output.featureNames {
        if let arr = output.featureValue(for: name)?.multiArrayValue {
            print("  \(name): shape=\(arr.shape)")

            // Get min/max
            var minVal: Float = Float.infinity
            var maxVal: Float = -Float.infinity
            for i in 0..<arr.count {
                let v = arr[i].floatValue
                minVal = min(minVal, v)
                maxVal = max(maxVal, v)
            }
            print("    range: [\(minVal), \(maxVal)]")
        }
    }

    print("Done!")

} catch {
    print("Error: \(error)")
}
