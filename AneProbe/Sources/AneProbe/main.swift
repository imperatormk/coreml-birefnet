// Probe each tiny mlpackage with MLComputePlan to see per-op dispatch.
// Usage: swift run AneProbe path/to/model.mlpackage
import Foundation
import CoreML

@available(macOS 14.4, *)
func describeDevice(_ device: MLComputeDevice) -> String {
    switch device {
    case .cpu: return "CPU"
    case .gpu: return "GPU"
    case .neuralEngine: return "ANE"
    @unknown default: return "?"
    }
}

@available(macOS 14.4, *)
func probe(modelPath: String) async throws {
    let url = URL(fileURLWithPath: modelPath)
    let cfg = MLModelConfiguration()
    cfg.computeUnits = .all

    print("\n=== \(url.lastPathComponent) ===")
    let plan = try await MLComputePlan.load(contentsOf: url, configuration: cfg)
    let program = plan.modelStructure
    guard case .program(let prog) = program else {
        print("Not an mlprogram")
        return
    }
    guard let mainFunc = prog.functions["main"] else {
        print("No main function")
        return
    }
    let block = mainFunc.block

    // Tally op types per device.
    var dispatch: [String: [String: Int]] = [:]
    var totalByDevice: [String: Int] = [:]
    for op in block.operations {
        let opType = op.operatorName
        let usage = plan.deviceUsage(for: op)
        let device: String
        if let preferred = usage?.preferred {
            device = describeDevice(preferred)
        } else {
            device = "?"
        }
        let supported = (usage?.supported ?? []).map { describeDevice($0) }.sorted().joined(separator: ",")
        let key = "\(device)|sup=\(supported)"
        dispatch[opType, default: [:]][key, default: 0] += 1
        totalByDevice[device, default: 0] += 1
    }
    // Print summary.
    print("Total dispatch:")
    for (dev, n) in totalByDevice.sorted(by: { $0.value > $1.value }) {
        print("  \(dev): \(n) ops")
    }
    print("By op type (top 20):")
    let sortedOps = dispatch.sorted { a, b in
        a.value.values.reduce(0, +) > b.value.values.reduce(0, +)
    }
    for (op, devCounts) in sortedOps.prefix(20) {
        let parts = devCounts.sorted { $0.key < $1.key }.map { "\($0.key)=\($0.value)" }.joined(separator: " ")
        let total = devCounts.values.reduce(0, +)
        print("  \(op) (\(total)): \(parts)")
    }
}

@main
struct Probe {
    static func main() async {
        let args = CommandLine.arguments
        guard args.count > 1 else {
            print("Usage: AneProbe <model1.mlpackage> [model2.mlpackage] ...")
            exit(1)
        }
        if #available(macOS 14.4, *) {
            for path in args.dropFirst() {
                do {
                    try await probe(modelPath: path)
                } catch {
                    print("FAILED \(path): \(error)")
                }
            }
        } else {
            print("Requires macOS 14.4+")
        }
    }
}
