import SwiftUI
import CoreML
import Vision
import UniformTypeIdentifiers

struct ContentView: View {
    @State private var inputImage: NSImage?
    @State private var outputImage: NSImage?
    @State private var isProcessing = false
    @State private var processingTime: Double?
    @State private var errorMessage: String?
    @State private var isDragOver = false
    @State private var logText: String = ""

    var body: some View {
        VStack(spacing: 20) {
            Text("BiRefNet Background Removal")
                .font(.largeTitle)
                .fontWeight(.bold)

            Text("CoreML Demo - Deformable Conv via Grid Sample")
                .font(.subheadline)
                .foregroundColor(.secondary)

            HStack(spacing: 20) {
                // Input image
                VStack {
                    Text("Input")
                        .font(.headline)

                    ZStack {
                        RoundedRectangle(cornerRadius: 12)
                            .fill(Color.gray.opacity(0.1))
                            .overlay(
                                RoundedRectangle(cornerRadius: 12)
                                    .stroke(isDragOver ? Color.blue : Color.gray.opacity(0.3), lineWidth: 2)
                            )

                        if let image = inputImage {
                            Image(nsImage: image)
                                .resizable()
                                .aspectRatio(contentMode: .fit)
                                .padding(8)
                        } else {
                            VStack {
                                Image(systemName: "photo.badge.plus")
                                    .font(.system(size: 48))
                                    .foregroundColor(.gray)
                                Text("Drop image here\nor click to select")
                                    .foregroundColor(.gray)
                                    .multilineTextAlignment(.center)
                            }
                        }
                    }
                    .frame(width: 400, height: 400)
                    .onDrop(of: [.fileURL, .image, .png, .jpeg], isTargeted: $isDragOver) { providers in
                        handleDrop(providers: providers)
                    }
                    .onTapGesture {
                        selectImage()
                    }
                }

                // Arrow and process button
                VStack {
                    if isProcessing {
                        ProgressView()
                            .scaleEffect(1.5)
                    } else {
                        Button(action: processImage) {
                            Image(systemName: "arrow.right.circle.fill")
                                .font(.system(size: 48))
                        }
                        .buttonStyle(.plain)
                        .disabled(inputImage == nil)
                    }

                    if let time = processingTime {
                        Text(String(format: "%.2f sec", time))
                            .font(.caption)
                            .foregroundColor(.secondary)
                    }
                }

                // Output image
                VStack {
                    Text("Output (Mask)")
                        .font(.headline)

                    ZStack {
                        // Checkerboard background for transparency
                        CheckerboardView()
                            .clipShape(RoundedRectangle(cornerRadius: 12))

                        RoundedRectangle(cornerRadius: 12)
                            .stroke(Color.gray.opacity(0.3), lineWidth: 2)

                        if let image = outputImage {
                            Image(nsImage: image)
                                .resizable()
                                .aspectRatio(contentMode: .fit)
                                .padding(8)
                        } else {
                            VStack {
                                Image(systemName: "wand.and.rays")
                                    .font(.system(size: 48))
                                    .foregroundColor(.gray)
                                Text("Result will\nappear here")
                                    .foregroundColor(.gray)
                                    .multilineTextAlignment(.center)
                            }
                        }
                    }
                    .frame(width: 400, height: 400)
                }
            }

            if let error = errorMessage {
                Text(error)
                    .foregroundColor(.red)
                    .padding()
            }

            HStack {
                Button("Save Mask") {
                    saveMask()
                }
                .disabled(outputImage == nil)

                Button("Save with Transparency") {
                    saveWithTransparency()
                }
                .disabled(outputImage == nil || inputImage == nil)
            }
            .padding()

            // Log text box
            VStack(alignment: .leading) {
                Text("Debug Log")
                    .font(.headline)
                ScrollView {
                    Text(logText)
                        .font(.system(.caption, design: .monospaced))
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .textSelection(.enabled)
                }
                .frame(height: 150)
                .background(Color.black.opacity(0.05))
                .cornerRadius(8)
            }
            .padding(.horizontal)
        }
        .padding(30)
        .frame(minWidth: 900, minHeight: 750)
    }

    private func handleDrop(providers: [NSItemProvider]) -> Bool {
        guard let provider = providers.first else { return false }

        // Try file URL first
        if provider.canLoadObject(ofClass: URL.self) {
            _ = provider.loadObject(ofClass: URL.self) { url, error in
                if let url = url, let image = NSImage(contentsOf: url) {
                    DispatchQueue.main.async {
                        self.inputImage = image
                        self.outputImage = nil
                        self.errorMessage = nil
                        self.logText = "Loaded: \(url.lastPathComponent)\n"
                    }
                }
            }
            return true
        }

        // Try NSImage directly
        if provider.canLoadObject(ofClass: NSImage.self) {
            _ = provider.loadObject(ofClass: NSImage.self) { image, error in
                if let image = image as? NSImage {
                    DispatchQueue.main.async {
                        self.inputImage = image
                        self.outputImage = nil
                        self.errorMessage = nil
                        self.logText = "Loaded image from drop\n"
                    }
                }
            }
            return true
        }

        return false
    }

    private func selectImage() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.image, .png, .jpeg]
        panel.canChooseFiles = true
        panel.canChooseDirectories = false

        if panel.runModal() == .OK, let url = panel.url {
            if let image = NSImage(contentsOf: url) {
                inputImage = image
                outputImage = nil
                errorMessage = nil
            }
        }
    }

    private func processImage() {
        guard let image = inputImage else { return }

        isProcessing = true
        errorMessage = nil
        logText = BiRefNetProcessor.shared.loadLog
        let startTime = Date()

        DispatchQueue.global(qos: .userInitiated).async {
            do {
                let result = try BiRefNetProcessor.shared.process(image: image) { message in
                    DispatchQueue.main.async {
                        self.logText += message + "\n"
                    }
                }
                let elapsed = Date().timeIntervalSince(startTime)

                DispatchQueue.main.async {
                    self.outputImage = result
                    self.processingTime = elapsed
                    self.isProcessing = false
                    self.logText += "✓ Done in \(String(format: "%.2f", elapsed))s\n"
                }
            } catch {
                DispatchQueue.main.async {
                    self.errorMessage = "Error: \(error.localizedDescription)"
                    self.isProcessing = false
                    self.logText += "✗ Error: \(error.localizedDescription)\n"
                }
            }
        }
    }

    private func saveMask() {
        guard let image = outputImage else { return }

        let panel = NSSavePanel()
        panel.allowedContentTypes = [.png]
        panel.nameFieldStringValue = "mask.png"

        if panel.runModal() == .OK, let url = panel.url {
            if let tiffData = image.tiffRepresentation,
               let bitmap = NSBitmapImageRep(data: tiffData),
               let pngData = bitmap.representation(using: .png, properties: [:]) {
                try? pngData.write(to: url)
            }
        }
    }

    private func saveWithTransparency() {
        guard let input = inputImage, let mask = outputImage else { return }

        let panel = NSSavePanel()
        panel.allowedContentTypes = [.png]
        panel.nameFieldStringValue = "result.png"

        if panel.runModal() == .OK, let url = panel.url {
            if let result = applyMask(image: input, mask: mask) {
                if let tiffData = result.tiffRepresentation,
                   let bitmap = NSBitmapImageRep(data: tiffData),
                   let pngData = bitmap.representation(using: .png, properties: [:]) {
                    try? pngData.write(to: url)
                }
            }
        }
    }

    private func applyMask(image: NSImage, mask: NSImage) -> NSImage? {
        let size = image.size

        guard let inputCG = image.cgImage(forProposedRect: nil, context: nil, hints: nil),
              let maskCG = mask.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
            return nil
        }

        // Resize mask to match input size
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        guard let context = CGContext(
            data: nil,
            width: Int(size.width),
            height: Int(size.height),
            bitsPerComponent: 8,
            bytesPerRow: 0,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else {
            return nil
        }

        // Draw original image
        context.draw(inputCG, in: CGRect(origin: .zero, size: size))

        // Create grayscale context for mask
        let grayColorSpace = CGColorSpaceCreateDeviceGray()
        guard let maskContext = CGContext(
            data: nil,
            width: Int(size.width),
            height: Int(size.height),
            bitsPerComponent: 8,
            bytesPerRow: Int(size.width),
            space: grayColorSpace,
            bitmapInfo: 0
        ) else {
            return nil
        }

        maskContext.draw(maskCG, in: CGRect(origin: .zero, size: size))

        guard let resizedMask = maskContext.makeImage() else { return nil }

        // Apply mask
        guard let masked = context.makeImage()?.masking(resizedMask) else {
            return nil
        }

        return NSImage(cgImage: masked, size: size)
    }
}

struct CheckerboardView: View {
    var body: some View {
        Canvas { context, size in
            let tileSize: CGFloat = 10
            let rows = Int(size.height / tileSize) + 1
            let cols = Int(size.width / tileSize) + 1

            for row in 0..<rows {
                for col in 0..<cols {
                    let isLight = (row + col) % 2 == 0
                    let rect = CGRect(
                        x: CGFloat(col) * tileSize,
                        y: CGFloat(row) * tileSize,
                        width: tileSize,
                        height: tileSize
                    )
                    context.fill(
                        Path(rect),
                        with: .color(isLight ? .white : Color(white: 0.9))
                    )
                }
            }
        }
    }
}

#Preview {
    ContentView()
}
