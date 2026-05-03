import SwiftUI

@main
struct BiRefNetDemoApp: App {
    init() {
        // Register the custom CoreML layer used by the custom-layer BiRefNet
        // model. Must be called before any model load.
        DeformConv2DLayer.register()
    }

    var body: some Scene {
        WindowGroup {
            ContentView()
        }
    }
}
