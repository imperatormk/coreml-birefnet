import SwiftUI

#if canImport(UIKit)
import UIKit
public typealias PlatformImage = UIImage
#else
import AppKit
public typealias PlatformImage = NSImage
#endif

extension PlatformImage {
    /// Best-effort cross-platform CGImage extraction.
    var platformCGImage: CGImage? {
        #if canImport(UIKit)
        return self.cgImage
        #else
        return self.cgImage(forProposedRect: nil, context: nil, hints: nil)
        #endif
    }

    /// Initialize from a CGImage on either platform.
    static func from(cgImage: CGImage, size: CGSize) -> PlatformImage {
        #if canImport(UIKit)
        return UIImage(cgImage: cgImage)
        #else
        return NSImage(cgImage: cgImage, size: size)
        #endif
    }

    /// Initialize from a file URL.
    static func from(contentsOf url: URL) -> PlatformImage? {
        #if canImport(UIKit)
        guard let data = try? Data(contentsOf: url) else { return nil }
        return UIImage(data: data)
        #else
        return NSImage(contentsOf: url)
        #endif
    }
}

extension Image {
    /// SwiftUI Image initializer that works on both iOS and macOS.
    init(platformImage: PlatformImage) {
        #if canImport(UIKit)
        self.init(uiImage: platformImage)
        #else
        self.init(nsImage: platformImage)
        #endif
    }
}

/// HStack on regular-width devices, VStack on compact-width (iPhone portrait).
struct AdaptiveStack<Content: View>: View {
    let spacing: CGFloat
    @ViewBuilder let content: () -> Content

    #if canImport(UIKit)
    @Environment(\.horizontalSizeClass) private var hSize
    #endif

    var body: some View {
        #if canImport(UIKit)
        if hSize == .compact {
            VStack(spacing: spacing, content: content)
        } else {
            HStack(spacing: spacing, content: content)
        }
        #else
        HStack(spacing: spacing, content: content)
        #endif
    }
}
