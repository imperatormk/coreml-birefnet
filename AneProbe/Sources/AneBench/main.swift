// Bench + sanity check a compiled .mlmodelc.
// Usage: swift run AneBench path/to/model.mlmodelc <inputSize>
import Foundation
import CoreML

func describe(_ d: MLComputeUnits) -> String {
    switch d {
    case .cpuOnly: return "cpuOnly"
    case .cpuAndGPU: return "cpuAndGPU"
    case .all: return "ALL"
    case .cpuAndNeuralEngine: return "cpuAndNE"
    @unknown default: return "?"
    }
}

@available(macOS 14.0, *)
func bench(modelURL: URL, inputSize: Int) {
    print("=== \(modelURL.lastPathComponent) (size=\(inputSize)) ===")
    // For models small/simple enough to ANE-compile (e.g., the 256² ANE-friendly
    // BiRefNet variant), .all is included. For models that hang ANE compile,
    // remove .all from this list.
    for units in [MLComputeUnits.cpuOnly, .cpuAndGPU, .all] {
        let unit = describe(units)
        let cfg = MLModelConfiguration()
        cfg.computeUnits = units
        cfg.allowLowPrecisionAccumulationOnGPU = false
        do {
            let t0 = Date()
            let m = try MLModel(contentsOf: modelURL, configuration: cfg)
            let loadMs = Date().timeIntervalSince(t0) * 1000
            let arr = try MLMultiArray(
                shape: [1, 3, NSNumber(value: inputSize), NSNumber(value: inputSize)],
                dataType: .float32)
            // Fill with a simple pattern so we can verify the model isn't dead.
            let n = arr.count
            for i in 0..<n {
                arr[i] = NSNumber(value: Float((i % 256)) / 255.0 - 0.5)
            }
            let provider = try MLDictionaryFeatureProvider(
                dictionary: ["image": MLFeatureValue(multiArray: arr)])
            for _ in 0..<2 { _ = try m.prediction(from: provider) }
            var times: [Double] = []
            var lastOut: MLMultiArray?
            for _ in 0..<5 {
                let s = Date()
                let res = try m.prediction(from: provider)
                times.append(Date().timeIntervalSince(s) * 1000)
                lastOut = res.featureValue(for: "mask")?.multiArrayValue
            }
            let sorted = times.sorted()
            print(String(format: "  %@: load=%.0fms min=%.1f med=%.1f p95=%.1fms",
                         unit, loadMs, sorted[0], sorted[2], sorted[4]))
            if let out = lastOut {
                var minV: Float = .infinity, maxV: Float = -.infinity, sum: Double = 0
                for i in 0..<out.count {
                    let v = out[i].floatValue
                    minV = min(minV, v)
                    maxV = max(maxV, v)
                    sum += Double(v)
                }
                let mean = sum / Double(out.count)
                print(String(format: "    output shape=%@ min=%.3f max=%.3f mean=%.3f",
                             out.shape.description, minV, maxV, Float(mean)))
            }
        } catch {
            print("  \(unit): FAILED \(error.localizedDescription)")
        }
    }
}

let args = CommandLine.arguments
guard args.count >= 3 else {
    print("Usage: AneBench <model.mlmodelc> <inputSize>")
    exit(1)
}
if #available(macOS 14.0, *) {
    let url = URL(fileURLWithPath: args[1])
    let size = Int(args[2]) ?? 256
    bench(modelURL: url, inputSize: size)
}
