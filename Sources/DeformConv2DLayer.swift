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

    var weights: [Float] = []
    var bias: [Float]?

    // Metal resources
    static var device: MTLDevice?
    static var commandQueue: MTLCommandQueue?
    static var pipelineState: MTLComputePipelineState?
    static var isMetalInitialized = false

    // MARK: - Initialization

    public required init(parameters: [String: Any]) throws {
        // Parse parameters from the model
        self.kernelHeight = parameters["kernel_h"] as? Int ?? 3
        self.kernelWidth = parameters["kernel_w"] as? Int ?? 3
        self.strideH = parameters["stride_h"] as? Int ?? 1
        self.strideW = parameters["stride_w"] as? Int ?? 1
        self.padH = parameters["pad_h"] as? Int ?? 1
        self.padW = parameters["pad_w"] as? Int ?? 1
        self.dilationH = parameters["dilation_h"] as? Int ?? 1
        self.dilationW = parameters["dilation_w"] as? Int ?? 1
        self.groups = parameters["groups"] as? Int ?? 1
        self.offsetGroups = parameters["offset_groups"] as? Int ?? 1
        self.useMask = parameters["use_mask"] as? Bool ?? true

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

        guard let function = library.makeFunction(name: "deformable_im2col_fp32") else {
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
    }

    // MARK: - Output Shape Calculation

    public func outputShapes(forInputShapes inputShapes: [[NSNumber]]) throws -> [[NSNumber]] {
        // Input shapes:
        //   0: input [N, C_in, H, W]
        //   1: offset [N, 2*offset_groups*kH*kW, H_out, W_out]
        //   2: mask [N, offset_groups*kH*kW, H_out, W_out] (optional)

        guard inputShapes.count >= 2 else {
            throw NSError(domain: "DeformConv2D", code: 4,
                         userInfo: [NSLocalizedDescriptionKey: "Need at least input and offset tensors"])
        }

        let inputShape = inputShapes[0]
        guard inputShape.count == 4 else {
            throw NSError(domain: "DeformConv2D", code: 5,
                         userInfo: [NSLocalizedDescriptionKey: "Input must be 4D [N,C,H,W]"])
        }

        let batch = inputShape[0].intValue
        let inChannels = inputShape[1].intValue
        let height = inputShape[2].intValue
        let width = inputShape[3].intValue

        // Calculate output dimensions
        let outH = (height + 2 * padH - (dilationH * (kernelHeight - 1) + 1)) / strideH + 1
        let outW = (width + 2 * padW - (dilationW * (kernelWidth - 1) + 1)) / strideW + 1

        // Output channels from weight shape
        let outChannels = weights.count / (inChannels / groups * kernelHeight * kernelWidth)

        return [[NSNumber(value: batch),
                 NSNumber(value: outChannels),
                 NSNumber(value: outH),
                 NSNumber(value: outW)]]
    }

    // MARK: - CPU Evaluation (Fallback)

    public func evaluate(inputs: [MLMultiArray], outputs: [MLMultiArray]) throws {
        // CPU implementation for compatibility
        // This is slower but works everywhere

        let input = inputs[0]
        let offset = inputs[1]
        let mask: MLMultiArray? = inputs.count > 2 ? inputs[2] : nil
        let output = outputs[0]

        let batch = input.shape[0].intValue
        let inChannels = input.shape[1].intValue
        let height = input.shape[2].intValue
        let width = input.shape[3].intValue

        let outChannels = output.shape[1].intValue
        let outH = output.shape[2].intValue
        let outW = output.shape[3].intValue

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

        // Bilinear interpolation
        inline float bilinear_interpolate(
            device const float* in,
            int height,
            int width,
            float h,
            float w
        ) {
            if (h <= -1.0f || float(height) <= h || w <= -1.0f || float(width) <= w) {
                return 0.0f;
            }

            int h_low = int(floor(h));
            int w_low = int(floor(w));
            int h_high = h_low + 1;
            int w_high = w_low + 1;

            float lh = h - float(h_low);
            float lw = w - float(w_low);
            float hh = 1.0f - lh;
            float hw = 1.0f - lw;

            float v1 = (h_low >= 0 && w_low >= 0) ? in[h_low * width + w_low] : 0.0f;
            float v2 = (h_low >= 0 && w_high <= width - 1) ? in[h_low * width + w_high] : 0.0f;
            float v3 = (h_high <= height - 1 && w_low >= 0) ? in[h_high * width + w_low] : 0.0f;
            float v4 = (h_high <= height - 1 && w_high <= width - 1) ? in[h_high * width + w_high] : 0.0f;

            return hh * hw * v1 + hh * lw * v2 + lh * hw * v3 + lh * lw * v4;
        }

        kernel void deformable_im2col_fp32(
            device const float* input       [[buffer(0)]],
            device const float* offset      [[buffer(1)]],
            device const float* mask        [[buffer(2)]],
            device float* columns           [[buffer(3)]],
            constant int& height            [[buffer(4)]],
            constant int& width             [[buffer(5)]],
            constant int& weight_h          [[buffer(6)]],
            constant int& weight_w          [[buffer(7)]],
            constant int& pad_h             [[buffer(8)]],
            constant int& pad_w             [[buffer(9)]],
            constant int& stride_h          [[buffer(10)]],
            constant int& stride_w          [[buffer(11)]],
            constant int& dilation_h        [[buffer(12)]],
            constant int& dilation_w        [[buffer(13)]],
            constant int& batch_sz          [[buffer(14)]],
            constant int& n_in_channels     [[buffer(15)]],
            constant int& n_offset_grps     [[buffer(16)]],
            constant int& out_h             [[buffer(17)]],
            constant int& out_w             [[buffer(18)]],
            constant int& use_mask          [[buffer(19)]],
            uint gid [[thread_position_in_grid]]
        ) {
            int n = n_in_channels * out_h * out_w * batch_sz;
            if (int(gid) >= n) return;

            int index = int(gid);
            int out_x = index % out_w;
            int out_y = (index / out_w) % out_h;
            int out_b = (index / (out_w * out_h)) % batch_sz;
            int in_c = index / (out_w * out_h * batch_sz);
            int out_c = in_c * weight_h * weight_w;

            int c_per_offset_grp = n_in_channels / n_offset_grps;
            int grp_idx = in_c / c_per_offset_grp;

            device float* col_ptr = columns +
                (out_c * (batch_sz * out_h * out_w) + out_b * (out_h * out_w) +
                 out_y * out_w + out_x);

            device const float* in_ptr = input +
                (out_b * (n_in_channels * height * width) + in_c * (height * width));

            device const float* offset_ptr = offset +
                (out_b * n_offset_grps + grp_idx) * 2 * weight_h * weight_w * out_h * out_w;

            device const float* mask_ptr = use_mask ? (mask +
                (out_b * n_offset_grps + grp_idx) * weight_h * weight_w * out_h * out_w) : nullptr;

            for (int i = 0; i < weight_h; ++i) {
                for (int j = 0; j < weight_w; ++j) {
                    int mask_idx = (i * weight_w + j) * out_h * out_w + out_y * out_w + out_x;
                    int offset_idx = 2 * mask_idx;

                    float offset_h = offset_ptr[offset_idx];
                    float offset_w = offset_ptr[offset_idx + 1];
                    float m = use_mask ? mask_ptr[mask_idx] : 1.0f;

                    float y = float(out_y * stride_h - pad_h + i * dilation_h) + offset_h;
                    float x = float(out_x * stride_w - pad_w + j * dilation_w) + offset_w;

                    float val = bilinear_interpolate(in_ptr, height, width, y, x);
                    *col_ptr = val * m;
                    col_ptr += batch_sz * out_h * out_w;
                }
            }
        }
        """
    }

    // MARK: - Registration Helper

    public static func register() {
        // This will be called automatically when the class is loaded
        // due to the @objc attribute, but can be called explicitly
        // to ensure the class is registered before model loading.
        _ = DeformConv2DLayer.self
    }
}
