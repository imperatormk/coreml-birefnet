// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "AneProbe",
    platforms: [.macOS(.v14)],
    targets: [
        .executableTarget(name: "AneProbe", path: "Sources/AneProbe"),
        .executableTarget(name: "AneBench", path: "Sources/AneBench"),
        .executableTarget(name: "AneLoadTimer", path: "Sources/AneLoadTimer"),
    ]
)
