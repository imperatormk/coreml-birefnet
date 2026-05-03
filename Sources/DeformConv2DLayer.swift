/**
 * DeformConv2D Custom Layer for CoreML
 *
 * Implements Deformable Convolution 2D as a CoreML MLCustomLayer.
 * This enables running models like BiRefNet on iOS devices.
 *
 * Usage:
 *   1. Include this Swift file in your iOS project
 *   2. Register the layer before loading the model:
 *      DeformConv2DLayer.register()
 *   3. Convert your model with coremltools using the custom op mapping
 */

import Foundation
import CoreML
import Metal
import MetalPerformanceShaders
import Accelerate

@objc(DeformConv2DLayer)
public class DeformConv2DLayer: NSObject, MLCustomLayer {

    // MARK: - Properties

    let kernelHeight: Int
    let kernelWidth: Int
    let strideH: Int
    let strideW: Int
    let padH: Int
    let padW: Int
    let dilationH: Int
    let dilationW: Int
    let groups: Int
    let offsetGroups: Int
    let useMask: Bool
    // Required so outputShapes(forInputShapes:) is computable BEFORE setWeightData
    // is called by coremlc. Without this, coremlc fails to lay out the model.
    let outChannelsParam: Int

    var weights: [Float] = []
    var bias: [Float]?

    // Per-instance Metal weight/bias buffers, lazily created.
    var weightsBuffer: MTLBuffer?
    var biasBuffer: MTLBuffer?

    // Cached spatial shape from the most recent outputShapes(forInputShapes:)
    // call. Used by encode(commandBuffer:inputs:outputs:) since CoreML doesn't
    // pass shape info to that method.
    var cachedBatch: Int = 0
    var cachedInChannels: Int = 0
    var cachedHeight: Int = 0
    var cachedWidth: Int = 0
    var cachedOutH: Int = 0
    var cachedOutW: Int = 0

    // Metal resources (process-wide).
    static var device: MTLDevice?
    static var commandQueue: MTLCommandQueue?
    static var pipelineState: MTLComputePipelineState?
    static var isMetalInitialized = false

    // MARK: - Initialization

    public required init(parameters: [String: Any]) throws {
        // Log every instantiation so we can verify CoreML actually finds and
        // calls our class.
        let initMsg = "DeformConv2DLayer.init(parameters: \(parameters))"
        NSLog("%@", initMsg)
        if let data = (Date().description + " " + initMsg + "\n").data(using: .utf8),
           let fh = FileHandle(forWritingAtPath: "/tmp/deform_layer.log") {
            fh.seekToEndOfFile()
            fh.write(data)
            fh.closeFile()
        }
        // CoreML may hand us numeric parameters as NSNumber rather than Int,
        // so cast through NSNumber.intValue to be safe.
        func intParam(_ key: String, _ defaultValue: Int) -> Int {
            if let v = parameters[key] as? Int { return v }
            if let v = parameters[key] as? NSNumber { return v.intValue }
            return defaultValue
        }
        func boolParam(_ key: String, _ defaultValue: Bool) -> Bool {
            if let v = parameters[key] as? Bool { return v }
            if let v = parameters[key] as? NSNumber { return v.boolValue }
            return defaultValue
        }
        self.kernelHeight   = intParam("kernel_h", 3)
        self.kernelWidth    = intParam("kernel_w", 3)
        self.strideH        = intParam("stride_h", 1)
        self.strideW        = intParam("stride_w", 1)
        self.padH           = intParam("pad_h", 1)
        self.padW           = intParam("pad_w", 1)
        self.dilationH      = intParam("dilation_h", 1)
        self.dilationW      = intParam("dilation_w", 1)
        self.groups         = intParam("groups", 1)
        self.offsetGroups   = intParam("offset_groups", 1)
        self.useMask        = boolParam("use_mask", true)
        self.outChannelsParam = intParam("out_channels", 0)

        super.init()

        // Initialize Metal if not done yet
        try Self.initializeMetal()
    }

    // MARK: - Metal Initialization

    static func initializeMetal() throws {
        guard !isMetalInitialized else { return }

        guard let device = MTLCreateSystemDefaultDevice() else {
            throw NSError(domain: "DeformConv2D", code: 1,
                         userInfo: [NSLocalizedDescriptionKey: "Metal not available"])
        }

        self.device = device
        self.commandQueue = device.makeCommandQueue()

        // Compile the Metal kernel
        let metalSource = Self.getMetalSource()
        let library = try device.makeLibrary(source: metalSource, options: nil)

        guard let function = library.makeFunction(name: "deform_conv2d_fused_fp16") else {
            throw NSError(domain: "DeformConv2D", code: 2,
                         userInfo: [NSLocalizedDescriptionKey: "Failed to create Metal function"])
        }

        self.pipelineState = try device.makeComputePipelineState(function: function)
        self.isMetalInitialized = true
    }

    // MARK: - Weight Loading

    public func setWeightData(_ weights: [Data]) throws {
        guard weights.count >= 1 else {
            throw NSError(domain: "DeformConv2D", code: 3,
                         userInfo: [NSLocalizedDescriptionKey: "Missing weight data"])
        }

        // First weight is the convolution kernel
        self.weights = weights[0].withUnsafeBytes { ptr in
            Array(ptr.bindMemory(to: Float.self))
        }

        // Optional bias
        if weights.count > 1 {
            self.bias = weights[1].withUnsafeBytes { ptr in
                Array(ptr.bindMemory(to: Float.self))
            }
        }

        // Build the corresponding Metal buffers up-front. The Metal kernel
        // operates in fp16, so quantize weights to UInt16 (IEEE 754 half).
        if let device = Self.device {
            // Convert FP32 weights -> FP16 via vImage (Accelerate provides this).
            // We keep the FP32 array around for the CPU fallback.
            let n = self.weights.count
            let wBytes = n * MemoryLayout<UInt16>.size
            if let buffer = device.makeBuffer(length: wBytes, options: .storageModeShared) {
                let dst = buffer.contents().assumingMemoryBound(to: UInt16.self)
                self.weights.withUnsafeBufferPointer { src in
                    var srcBuf = vImage_Buffer(
                        data: UnsafeMutableRawPointer(mutating: src.baseAddress!),
                        height: 1, width: vImagePixelCount(n),
                        rowBytes: n * MemoryLayout<Float>.size)
                    var dstBuf = vImage_Buffer(
                        data: dst, height: 1, width: vImagePixelCount(n),
                        rowBytes: n * MemoryLayout<UInt16>.size)
                    vImageConvert_PlanarFtoPlanar16F(&srcBuf, &dstBuf, 0)
                }
                self.weightsBuffer = buffer
            }
            if let bias = self.bias {
                let bn = bias.count
                let bBytes = bn * MemoryLayout<UInt16>.size
                if let buffer = device.makeBuffer(length: bBytes, options: .storageModeShared) {
                    let dst = buffer.contents().assumingMemoryBound(to: UInt16.self)
                    bias.withUnsafeBufferPointer { src in
                        var srcBuf = vImage_Buffer(
                            data: UnsafeMutableRawPointer(mutating: src.baseAddress!),
                            height: 1, width: vImagePixelCount(bn),
                            rowBytes: bn * MemoryLayout<Float>.size)
                        var dstBuf = vImage_Buffer(
                            data: dst, height: 1, width: vImagePixelCount(bn),
                            rowBytes: bn * MemoryLayout<UInt16>.size)
                        vImageConvert_PlanarFtoPlanar16F(&srcBuf, &dstBuf, 0)
                    }
                    self.biasBuffer = buffer
                }
            }
        }
    }

    // MARK: - Output Shape Calculation

    public func outputShapes(forInputShapes inputShapes: [[NSNumber]]) throws -> [[NSNumber]] {
        // Trace what CoreML actually hands us so we can debug shape mismatches.
        let entryMsg = "DeformConv2DLayer.outputShapes ENTER inputShapes=\(inputShapes) " +
                       "k=\(kernelHeight)x\(kernelWidth) outChParam=\(outChannelsParam)"
        NSLog("%@", entryMsg)
        if let data = (Date().description + " " + entryMsg + "\n").data(using: .utf8),
           let fh = FileHandle(forWritingAtPath: "/tmp/deform_layer.log") {
            fh.seekToEndOfFile(); fh.write(data); fh.closeFile()
        }

        guard inputShapes.count >= 2 else {
            throw NSError(domain: "DeformConv2D", code: 4,
                         userInfo: [NSLocalizedDescriptionKey: "Need at least input and offset tensors"])
        }

        // CoreML's NN backend often hands shapes in rank-5 form
        // [seq, batch, C, H, W] rather than rank-4 [N, C, H, W]. Accept either.
        let rawInput = inputShapes[0]
        let inputShape: [NSNumber]
        if rawInput.count == 5 {
            // Drop leading seq dimension.
            inputShape = Array(rawInput.dropFirst())
        } else if rawInput.count == 4 {
            inputShape = rawInput
        } else {
            throw NSError(domain: "DeformConv2D", code: 5,
                         userInfo: [NSLocalizedDescriptionKey:
                            "Input must be 4D [N,C,H,W] or 5D [S,N,C,H,W], got rank \(rawInput.count)"])
        }

        let batch = inputShape[0].intValue
        let inChannels = inputShape[1].intValue
        let height = inputShape[2].intValue
        let width = inputShape[3].intValue

        // Cache for encode() since CoreML doesn't pass shapes there.
        cachedBatch = batch
        cachedInChannels = inChannels
        cachedHeight = height
        cachedWidth = width

        // Calculate output dimensions
        let outH = (height + 2 * padH - (dilationH * (kernelHeight - 1) + 1)) / strideH + 1
        let outW = (width + 2 * padW - (dilationW * (kernelWidth - 1) + 1)) / strideW + 1
        cachedOutH = outH
        cachedOutW = outW

        // Output channels MUST come from the parameter dict, not from `weights`,
        // because coremlc calls outputShapes BEFORE setWeightData. Falling back
        // to weights.count would divide by zero and break layout.
        let outChannels: Int
        if outChannelsParam > 0 {
            outChannels = outChannelsParam
        } else if !weights.isEmpty {
            outChannels = weights.count / (inChannels / groups * kernelHeight * kernelWidth)
        } else {
            NSLog("DeformConv2DLayer.outputShapes: outChannelsParam=\(outChannelsParam) weights.count=\(weights.count) inChannels=\(inChannels) groups=\(groups) kH=\(kernelHeight) kW=\(kernelWidth) inputShapes=\(inputShapes)")
            throw NSError(domain: "DeformConv2D", code: 6,
                         userInfo: [NSLocalizedDescriptionKey:
                            "out_channels parameter is required (weights not yet loaded)"])
        }
        // Return rank-4 [N, C, H, W]. CoreML's NN runtime falls back to CPU
        // for custom layers with rank-5 outputs (Apple forum thread 695640),
        // so we collapse to rank 4 even when the input came in as rank 5.
        let result: [[NSNumber]] = [[
            NSNumber(value: batch),
            NSNumber(value: outChannels),
            NSNumber(value: outH),
            NSNumber(value: outW),
        ]]
        NSLog("DeformConv2DLayer.outputShapes OK: input=\(rawInput) -> \(result[0])")
        if let data = (Date().description + " outputShapes OK -> \(result[0])\n").data(using: .utf8),
           let fh = FileHandle(forWritingAtPath: "/tmp/deform_layer.log") {
            fh.seekToEndOfFile(); fh.write(data); fh.closeFile()
        }
        return result
    }

    // MARK: - Metal (GPU) Evaluation

    @objc public func encode(commandBuffer: MTLCommandBuffer,
                             inputs: [MTLTexture],
                             outputs: [MTLTexture]) throws {
        let entryMsg = "DeformConv2DLayer.encode ENTER inputs=\(inputs.count) " +
                       "outputs=\(outputs.count) cached H=\(cachedHeight) W=\(cachedWidth) " +
                       "outH=\(cachedOutH) outW=\(cachedOutW) " +
                       "in0=\(inputs.first.map { "\($0.width)x\($0.height)x\($0.arrayLength)" } ?? "nil")"
        NSLog("%@", entryMsg)
        if let data = (Date().description + " " + entryMsg + "\n").data(using: .utf8),
           let fh = FileHandle(forWritingAtPath: "/tmp/deform_layer.log") {
            fh.seekToEndOfFile(); fh.write(data); fh.closeFile()
        }

        guard let device = Self.device,
              let pipeline = Self.pipelineState else {
            throw NSError(domain: "DeformConv2D", code: 7,
                          userInfo: [NSLocalizedDescriptionKey: "Metal not initialized"])
        }
        guard cachedHeight > 0, cachedWidth > 0, cachedOutH > 0, cachedOutW > 0 else {
            throw NSError(domain: "DeformConv2D", code: 8,
                          userInfo: [NSLocalizedDescriptionKey:
                            "Spatial dims not cached (outputShapes never called?)"])
        }
        guard let weightsBuffer = self.weightsBuffer else {
            throw NSError(domain: "DeformConv2D", code: 9,
                          userInfo: [NSLocalizedDescriptionKey: "Weights MTLBuffer missing"])
        }

        let inChannels = cachedInChannels
        let height = cachedHeight
        let width = cachedWidth
        let outH = cachedOutH
        let outW = cachedOutW
        let outChannels = outChannelsParam
        let kH = kernelHeight
        let kW = kernelWidth

        let inputTex  = inputs[0]
        let offsetTex = inputs[1]
        let maskTex: MTLTexture
        if useMask, inputs.count > 2 {
            maskTex = inputs[2]
        } else {
            // Dummy 1-slice texture so the kernel signature is satisfied.
            // It's never read when useMask=0.
            let desc = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .rgba16Float, width: 1, height: 1, mipmapped: false)
            desc.textureType = .type2DArray
            desc.arrayLength = 1
            desc.usage = [.shaderRead]
            maskTex = device.makeTexture(descriptor: desc)!
        }
        let outputTex = outputs[0]

        guard let enc = commandBuffer.makeComputeCommandEncoder() else {
            throw NSError(domain: "DeformConv2D", code: 11,
                          userInfo: [NSLocalizedDescriptionKey: "compute encoder failed"])
        }
        enc.setComputePipelineState(pipeline)
        enc.setTexture(inputTex,  index: 0)
        enc.setTexture(offsetTex, index: 1)
        enc.setTexture(maskTex,   index: 2)
        enc.setTexture(outputTex, index: 3)
        enc.setBuffer(weightsBuffer, offset: 0, index: 0)

        var heightP = Int32(height); var widthP = Int32(width)
        var kHp = Int32(kH); var kWp = Int32(kW)
        var pHp = Int32(padH); var pWp = Int32(padW)
        var sHp = Int32(strideH); var sWp = Int32(strideW)
        var dHp = Int32(dilationH); var dWp = Int32(dilationW)
        var inChP = Int32(inChannels); var outChP = Int32(outChannels)
        var outHp = Int32(outH); var outWp = Int32(outW)
        var useMaskP = Int32(useMask ? 1 : 0)
        enc.setBytes(&heightP,  length: 4, index: 1)
        enc.setBytes(&widthP,   length: 4, index: 2)
        enc.setBytes(&kHp,      length: 4, index: 3)
        enc.setBytes(&kWp,      length: 4, index: 4)
        enc.setBytes(&pHp,      length: 4, index: 5)
        enc.setBytes(&pWp,      length: 4, index: 6)
        enc.setBytes(&sHp,      length: 4, index: 7)
        enc.setBytes(&sWp,      length: 4, index: 8)
        enc.setBytes(&dHp,      length: 4, index: 9)
        enc.setBytes(&dWp,      length: 4, index: 10)
        enc.setBytes(&inChP,    length: 4, index: 11)
        enc.setBytes(&outChP,   length: 4, index: 12)
        enc.setBytes(&outHp,    length: 4, index: 13)
        enc.setBytes(&outWp,    length: 4, index: 14)
        enc.setBytes(&useMaskP, length: 4, index: 15)

        // Grid: one thread per (out_x, out_y, out_slice)
        let outSlices = (outChannels + 3) / 4
        let tgw = min(pipeline.threadExecutionWidth, 16)
        let tgh = min(max(pipeline.maxTotalThreadsPerThreadgroup / max(tgw, 1), 1), 16)
        let threadsPerTG = MTLSize(width: tgw, height: tgh, depth: 1)
        let groups = MTLSize(
            width: (outW + tgw - 1) / tgw,
            height: (outH + tgh - 1) / tgh,
            depth: outSlices)
        enc.dispatchThreadgroups(groups, threadsPerThreadgroup: threadsPerTG)
        enc.endEncoding()
    }

    // MARK: - CPU Evaluation (Fallback)

    public func evaluate(inputs: [MLMultiArray], outputs: [MLMultiArray]) throws {
        // CPU implementation for compatibility (slow but works everywhere).

        let input = inputs[0]
        let offset = inputs[1]
        let mask: MLMultiArray? = inputs.count > 2 ? inputs[2] : nil
        let output = outputs[0]

        // CoreML's NN runtime hands tensors as rank-5 [seq, N, C, H, W].
        // Older callers may send rank-4 [N, C, H, W]. Trim to the trailing
        // 4 dims so the rest of the kernel works with [N, C, H, W] semantics.
        func tail4(_ shape: [NSNumber]) -> (Int, Int, Int, Int) {
            let s = shape.map { $0.intValue }
            let last4 = s.suffix(4)
            return (last4[last4.startIndex],
                    last4[last4.startIndex + 1],
                    last4[last4.startIndex + 2],
                    last4[last4.startIndex + 3])
        }
        let (batch, inChannels, height, width) = tail4(input.shape)
        let (_, outChannelsFromOut, outH, outW) = tail4(output.shape)
        let outChannels = outChannelsFromOut

        let evalMsg = "DeformConv2DLayer.evaluate ENTER " +
            "input.shape=\(input.shape) offset.shape=\(offset.shape) " +
            "mask.shape=\(mask?.shape ?? []) output.shape=\(output.shape) " +
            "-> N=\(batch) C=\(inChannels) H=\(height) W=\(width) " +
            "outC=\(outChannels) outH=\(outH) outW=\(outW)"
        NSLog("%@", evalMsg)
        if let data = (Date().description + " " + evalMsg + "\n").data(using: .utf8),
           let fh = FileHandle(forWritingAtPath: "/tmp/deform_layer.log") {
            fh.seekToEndOfFile(); fh.write(data); fh.closeFile()
        }

        let inputPtr = input.dataPointer.assumingMemoryBound(to: Float.self)
        let offsetPtr = offset.dataPointer.assumingMemoryBound(to: Float.self)
        let maskPtr = mask?.dataPointer.assumingMemoryBound(to: Float.self)
        let outputPtr = output.dataPointer.assumingMemoryBound(to: Float.self)
        let weightPtr = weights

        // im2col + GEMM approach
        let columnsSize = inChannels * kernelHeight * kernelWidth * outH * outW
        var columns = [Float](repeating: 0, count: columnsSize)

        for b in 0..<batch {
            // Deformable im2col
            deformableIm2col(
                input: inputPtr.advanced(by: b * inChannels * height * width),
                offset: offsetPtr.advanced(by: b * offsetGroups * 2 * kernelHeight * kernelWidth * outH * outW),
                mask: maskPtr?.advanced(by: b * offsetGroups * kernelHeight * kernelWidth * outH * outW),
                columns: &columns,
                inChannels: inChannels,
                height: height,
                width: width,
                outH: outH,
                outW: outW
            )

            // GEMM: output = weight * columns
            let M = outChannels
            let N = outH * outW
            let K = inChannels * kernelHeight * kernelWidth

            cblas_sgemm(
                CblasRowMajor, CblasNoTrans, CblasNoTrans,
                Int32(M), Int32(N), Int32(K),
                1.0,
                weightPtr, Int32(K),
                columns, Int32(N),
                0.0,
                outputPtr.advanced(by: b * outChannels * outH * outW), Int32(N)
            )

            // Add bias if present
            if let bias = self.bias {
                for c in 0..<outChannels {
                    let biasVal = bias[c]
                    for i in 0..<(outH * outW) {
                        outputPtr[b * outChannels * outH * outW + c * outH * outW + i] += biasVal
                    }
                }
            }
        }
    }

    // MARK: - Deformable Im2Col (CPU)

    private func deformableIm2col(
        input: UnsafePointer<Float>,
        offset: UnsafePointer<Float>,
        mask: UnsafePointer<Float>?,
        columns: inout [Float],
        inChannels: Int,
        height: Int,
        width: Int,
        outH: Int,
        outW: Int
    ) {
        let channelsPerGroup = inChannels / offsetGroups

        for c in 0..<inChannels {
            let groupIdx = c / channelsPerGroup

            for kh in 0..<kernelHeight {
                for kw in 0..<kernelWidth {
                    let colIdx = c * kernelHeight * kernelWidth + kh * kernelWidth + kw

                    for oh in 0..<outH {
                        for ow in 0..<outW {
                            // Base position
                            let baseH = oh * strideH - padH
                            let baseW = ow * strideW - padW

                            // Offset index
                            let offsetIdx = groupIdx * 2 * kernelHeight * kernelWidth * outH * outW
                            let offsetHIdx = offsetIdx + (2 * (kh * kernelWidth + kw)) * outH * outW + oh * outW + ow
                            let offsetWIdx = offsetIdx + (2 * (kh * kernelWidth + kw) + 1) * outH * outW + oh * outW + ow

                            let offsetH = offset[offsetHIdx]
                            let offsetW = offset[offsetWIdx]

                            // Deformed position
                            let h = Float(baseH + kh * dilationH) + offsetH
                            let w = Float(baseW + kw * dilationW) + offsetW

                            // Bilinear interpolation
                            var val = bilinearInterpolate(
                                input: input.advanced(by: c * height * width),
                                height: height,
                                width: width,
                                h: h,
                                w: w
                            )

                            // Apply mask if present
                            if let mask = mask {
                                let maskIdx = groupIdx * kernelHeight * kernelWidth * outH * outW +
                                             (kh * kernelWidth + kw) * outH * outW + oh * outW + ow
                                val *= mask[maskIdx]
                            }

                            columns[colIdx * outH * outW + oh * outW + ow] = val
                        }
                    }
                }
            }
        }
    }

    private func bilinearInterpolate(
        input: UnsafePointer<Float>,
        height: Int,
        width: Int,
        h: Float,
        w: Float
    ) -> Float {
        // Guard against NaN/Inf which would trap on Int(floor(...)).
        if !h.isFinite || !w.isFinite {
            return 0
        }
        if h <= -1 || h >= Float(height) || w <= -1 || w >= Float(width) {
            return 0
        }

        let hLow = Int(floor(h))
        let wLow = Int(floor(w))
        let hHigh = hLow + 1
        let wHigh = wLow + 1

        let lh = h - Float(hLow)
        let lw = w - Float(wLow)
        let hh = 1 - lh
        let hw = 1 - lw

        let v1 = (hLow >= 0 && wLow >= 0) ? input[hLow * width + wLow] : 0
        let v2 = (hLow >= 0 && wHigh < width) ? input[hLow * width + wHigh] : 0
        let v3 = (hHigh < height && wLow >= 0) ? input[hHigh * width + wLow] : 0
        let v4 = (hHigh < height && wHigh < width) ? input[hHigh * width + wHigh] : 0

        return hh * hw * v1 + hh * lw * v2 + lh * hw * v3 + lh * lw * v4
    }

    // MARK: - Metal Source

    static func getMetalSource() -> String {
        return """
        #include <metal_stdlib>
        using namespace metal;

        // CoreML packs activations as type2DArray<half, rgba16Float>:
        //   slice = channel / 4, component = channel % 4
        //   sample at (slice, x, y) returns float4 holding 4 channels
        //
        // Texture-based bilinear sample of channel `c` from a 2DArray.
        inline half sample_bilinear(
            texture2d_array<half, access::read> tex,
            int c,
            int height,
            int width,
            float y,
            float x
        ) {
            if (!isfinite(y) || !isfinite(x)) return 0.0h;
            if (y <= -1.0f || y >= float(height)) return 0.0h;
            if (x <= -1.0f || x >= float(width))  return 0.0h;

            int y_low = int(floor(y));
            int x_low = int(floor(x));
            int y_high = y_low + 1;
            int x_high = x_low + 1;

            float ly = y - float(y_low);
            float lx = x - float(x_low);
            float hy = 1.0f - ly;
            float hx = 1.0f - lx;

            int slice = c / 4;
            int comp  = c % 4;

            half v1 = 0.0h, v2 = 0.0h, v3 = 0.0h, v4 = 0.0h;
            if (y_low >= 0 && x_low >= 0) {
                v1 = tex.read(uint2(x_low, y_low), slice)[comp];
            }
            if (y_low >= 0 && x_high <= width - 1) {
                v2 = tex.read(uint2(x_high, y_low), slice)[comp];
            }
            if (y_high <= height - 1 && x_low >= 0) {
                v3 = tex.read(uint2(x_low, y_high), slice)[comp];
            }
            if (y_high <= height - 1 && x_high <= width - 1) {
                v4 = tex.read(uint2(x_high, y_high), slice)[comp];
            }

            half wv1 = half(hy * hx) * v1;
            half wv2 = half(hy * lx) * v2;
            half wv3 = half(ly * hx) * v3;
            half wv4 = half(ly * lx) * v4;
            return wv1 + wv2 + wv3 + wv4;
        }

        // Fused deformable_conv2d kernel.
        //
        // One thread = one (out_channel, out_y, out_x) output element. We
        // accumulate the convolution sum directly: for each (kh, kw) and
        // input channel c, sample the deformed input via bilinear, multiply
        // by weight[oc, c, kh, kw], and accumulate.
        //
        // We process 4 output channels at a time (one slice) so the final
        // store to the output texture writes a full half4. The dispatch grid
        // is sized as (out_w, out_h, out_slices=ceil(outC/4)).
        kernel void deform_conv2d_fused_fp16(
            texture2d_array<half, access::read>  input_tex   [[texture(0)]],
            texture2d_array<half, access::read>  offset_tex  [[texture(1)]],
            texture2d_array<half, access::read>  mask_tex    [[texture(2)]],
            texture2d_array<half, access::write> output_tex  [[texture(3)]],
            device const half* weights                       [[buffer(0)]],
            // weights layout: [out_c][in_c][kh][kw] row-major, fp16
            constant int& height          [[buffer(1)]],
            constant int& width           [[buffer(2)]],
            constant int& kH              [[buffer(3)]],
            constant int& kW              [[buffer(4)]],
            constant int& padH            [[buffer(5)]],
            constant int& padW            [[buffer(6)]],
            constant int& strideH         [[buffer(7)]],
            constant int& strideW         [[buffer(8)]],
            constant int& dilationH       [[buffer(9)]],
            constant int& dilationW       [[buffer(10)]],
            constant int& inC             [[buffer(11)]],
            constant int& outC            [[buffer(12)]],
            constant int& outH            [[buffer(13)]],
            constant int& outW            [[buffer(14)]],
            constant int& useMask         [[buffer(15)]],
            uint3 gid [[thread_position_in_grid]]
        ) {
            int out_x = int(gid.x);
            int out_y = int(gid.y);
            int out_slice = int(gid.z);
            if (out_x >= outW || out_y >= outH) return;

            int oc_base = out_slice * 4;
            if (oc_base >= outC) return;

            // Accumulators for 4 output channels.
            half4 acc = half4(0.0h);

            for (int kh = 0; kh < kH; ++kh) {
                for (int kw = 0; kw < kW; ++kw) {
                    // offset and mask are stored as channels in textures.
                    // offset channel index for (kh, kw): 2*(kh*kW+kw) for dy, +1 for dx.
                    int k_idx = kh * kW + kw;
                    int off_dy_c = 2 * k_idx;
                    int off_dx_c = 2 * k_idx + 1;

                    int dy_slice = off_dy_c / 4;
                    int dy_comp  = off_dy_c % 4;
                    int dx_slice = off_dx_c / 4;
                    int dx_comp  = off_dx_c % 4;

                    half off_dy_h = offset_tex.read(uint2(out_x, out_y), dy_slice)[dy_comp];
                    half off_dx_h = offset_tex.read(uint2(out_x, out_y), dx_slice)[dx_comp];
                    float dy = float(off_dy_h);
                    float dx = float(off_dx_h);

                    half m = 1.0h;
                    if (useMask) {
                        int m_slice = k_idx / 4;
                        int m_comp  = k_idx % 4;
                        m = mask_tex.read(uint2(out_x, out_y), m_slice)[m_comp];
                    }

                    float y = float(out_y * strideH - padH + kh * dilationH) + dy;
                    float x = float(out_x * strideW - padW + kw * dilationW) + dx;

                    // Per input channel, sample and accumulate against weights.
                    for (int c = 0; c < inC; ++c) {
                        half sample = sample_bilinear(input_tex, c, height, width, y, x);
                        half v = sample * m;
                        // Accumulate into 4 output channels.
                        for (int oc_local = 0; oc_local < 4; ++oc_local) {
                            int oc = oc_base + oc_local;
                            if (oc >= outC) break;
                            // weight index: ((oc * inC + c) * kH + kh) * kW + kw
                            int wi = ((oc * inC + c) * kH + kh) * kW + kw;
                            acc[oc_local] += weights[wi] * v;
                        }
                    }
                }
            }

            // Write the slice. If outC isn't a multiple of 4, the trailing
            // channels in the last slice are still written as 0 by `acc`.
            output_tex.write(acc, uint2(out_x, out_y), out_slice);
        }
        """
    }

    // MARK: - Registration Helper

    public static func register() {
        // Force the Swift runtime to load the class and register its @objc name
        // with the Objective-C runtime. Without this, Swift dead-strips classes
        // that aren't otherwise referenced, and CoreML can't find them by name.
        // We instantiate via NSClassFromString to force ObjC realization.
        let cls: AnyClass = DeformConv2DLayer.self
        let name = NSStringFromClass(cls)
        let objcLookup: AnyClass? = NSClassFromString("DeformConv2DLayer")
        // Bridge to the Swift runtime: this forces realization of the metaclass
        // and any required init thunks.
        _ = (cls as? NSObject.Type).map { _ in 1 }
        let msg = "DeformConv2DLayer.register(): Swift class name='\(name)', " +
                  "ObjC NSClassFromString(\"DeformConv2DLayer\") -> \(String(describing: objcLookup)) " +
                  "(both should resolve to the same metaclass for CoreML to find this layer)"
        NSLog("%@", msg)
        print(msg)
        FileHandle.standardError.write((msg + "\n").data(using: .utf8) ?? Data())
        // Also append to a known file so we can verify register() actually ran.
        let logPath = "/tmp/deform_layer.log"
        if let data = (Date().description + " " + msg + "\n").data(using: .utf8) {
            if let fh = FileHandle(forWritingAtPath: logPath) {
                fh.seekToEndOfFile()
                fh.write(data)
                fh.closeFile()
            } else {
                try? data.write(to: URL(fileURLWithPath: logPath))
            }
        }
    }
}
