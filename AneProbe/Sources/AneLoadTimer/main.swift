// Time how long MLModel(...,.all) takes to load (= ANE compile time).
// Usage: swift run AneLoadTimer path/to/model.mlmodelc
import Foundation
import CoreML

let args = CommandLine.arguments
guard args.count >= 2 else {
    print("Usage: AneLoadTimer <model.mlmodelc>")
    exit(1)
}

let url = URL(fileURLWithPath: args[1])
print("Loading \(url.lastPathComponent) with .all...")
let cfg = MLModelConfiguration()
cfg.computeUnits = .all

let t0 = Date()

// Spin a heartbeat thread so we know if it's actually progressing.
let alive = DispatchSource.makeTimerSource(queue: .global())
alive.schedule(deadline: .now() + 10, repeating: 10)
alive.setEventHandler {
    let elapsed = Date().timeIntervalSince(t0)
    print(String(format: "  [%.0fs] still loading...", elapsed))
}
alive.resume()

if #available(macOS 14.0, *) {
    do {
        let m = try MLModel(contentsOf: url, configuration: cfg)
        let dt = Date().timeIntervalSince(t0)
        alive.cancel()
        print(String(format: "✓ Loaded in %.1fs", dt))

        // Fast sanity: do a single prediction
        let inputDesc = m.modelDescription.inputDescriptionsByName.first!.value
        if let constraint = inputDesc.multiArrayConstraint {
            let arr = try MLMultiArray(shape: constraint.shape, dataType: .float32)
            let provider = try MLDictionaryFeatureProvider(
                dictionary: [inputDesc.name: MLFeatureValue(multiArray: arr)])
            let p0 = Date()
            _ = try m.prediction(from: provider)
            print(String(format: "✓ First predict: %.1f ms", Date().timeIntervalSince(p0) * 1000))
            // Warmup more, get steady state
            for _ in 0..<2 { _ = try m.prediction(from: provider) }
            var times: [Double] = []
            for _ in 0..<5 {
                let s = Date()
                _ = try m.prediction(from: provider)
                times.append(Date().timeIntervalSince(s) * 1000)
            }
            print(String(format: "  steady: median=%.1f ms", times.sorted()[2]))
        }
    } catch {
        alive.cancel()
        print("FAILED: \(error)")
    }
} else {
    print("Requires macOS 14")
}
