// swift-tools-version:5.9
import PackageDescription

let package = Package(
    name: "CoreMLDeformConv",
    platforms: [
        .iOS(.v16),
        .macOS(.v13)
    ],
    products: [
        .library(
            name: "CoreMLDeformConv",
            targets: ["CoreMLDeformConv"]
        ),
    ],
    targets: [
        .target(
            name: "CoreMLDeformConv",
            path: "Sources"
        ),
    ]
)
