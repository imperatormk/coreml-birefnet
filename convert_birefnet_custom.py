#!/usr/bin/env python3
"""
Convert BiRefNet to a CoreML NeuralNetwork-format .mlmodel that uses the
DeformConv2DLayer custom layer for each deformable convolution.

Pipeline:
  1. Monkey-patch torchvision.ops.deform_conv2d to log each call's params.
  2. Trace BiRefNet, convert to legacy NN format using the existing
     grid_sample decomposition (proven to work end-to-end).
  3. Walk the resulting spec, identify each decomposed cluster by its
     terminal 1x1 conv (kernelChannels = kH*kW*in_channels), trace
     backwards to find the (image, offset, mask) inputs, then insert a
     `customLayer` node fed by those 3 inputs and reroute consumers from
     the cluster's output to the custom layer's output.
  4. Optional FP16 quantization.
  5. Optional `xcrun coremlc compile` smoke test.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from dataclasses import dataclass

import numpy as np
import torch
from huggingface_hub import snapshot_download


# ---------------------------------------------------------------------------
# Phase 1: trace-time deform_conv2d parameter logging
# ---------------------------------------------------------------------------

_DEFORM_CALLS: list["DeformCall"] = []


@dataclass
class DeformCall:
    call_idx: int
    in_channels: int
    out_channels: int
    kernel_h: int
    kernel_w: int
    stride_h: int
    stride_w: int
    pad_h: int
    pad_w: int
    dilation_h: int
    dilation_w: int
    use_mask: bool
    weight_np: np.ndarray
    bias_np: np.ndarray | None


def _make_logged(original):
    def logged(input, offset, weight, bias=None, stride=(1, 1), padding=(0, 0),
               dilation=(1, 1), mask=None):
        def two(x):
            return (x[0], x[1]) if isinstance(x, (list, tuple)) else (x, x)
        sH, sW = two(stride); pH, pW = two(padding); dH, dW = two(dilation)
        _DEFORM_CALLS.append(DeformCall(
            call_idx=len(_DEFORM_CALLS),
            in_channels=int(input.shape[1]),
            out_channels=int(weight.shape[0]),
            kernel_h=int(weight.shape[2]),
            kernel_w=int(weight.shape[3]),
            stride_h=int(sH), stride_w=int(sW),
            pad_h=int(pH), pad_w=int(pW),
            dilation_h=int(dH), dilation_w=int(dW),
            use_mask=mask is not None,
            weight_np=weight.detach().cpu().numpy().astype(np.float32),
            bias_np=bias.detach().cpu().numpy().astype(np.float32) if bias is not None else None,
        ))
        return original(input, offset, weight, bias=bias, stride=stride,
                        padding=padding, dilation=dilation, mask=mask)
    return logged


def install_deform_logger() -> None:
    """Wrap the global torchvision deform_conv2d (catches future imports)."""
    import torchvision.ops as tvops
    if getattr(tvops, "_deform_logged", False):
        return
    tvops.deform_conv2d = _make_logged(tvops.deform_conv2d)
    tvops._deform_logged = True


def install_deform_logger_in(module_globals: dict) -> None:
    """Patch the local `deform_conv2d` binding inside an already-loaded module.

    BiRefNet does `from torchvision.ops import deform_conv2d` at top of file,
    so its module-level binding is fixed to the original. We replace it with
    our logger.
    """
    if "deform_conv2d" in module_globals:
        original = module_globals["deform_conv2d"]
        module_globals["deform_conv2d"] = _make_logged(original)
        print("[trace] patched birefnet's local deform_conv2d binding")


# ---------------------------------------------------------------------------
# Phase 2: convert with the existing grid_sample decomposition
# ---------------------------------------------------------------------------

def _import_birefnet():
    repo_dir = snapshot_download("ZhengPeng7/BiRefNet")
    sys.path.insert(0, repo_dir)
    bp = os.path.join(repo_dir, "birefnet.py")
    code = open(bp).read()
    code = re.sub(r"\[x\.item\(\) for x in (torch\.linspace\([^)]+\))\]",
                  r"\1.tolist()", code)
    code = code.replace("from .BiRefNet_config import BiRefNetConfig",
                        "from BiRefNet_config import BiRefNetConfig")
    g: dict = {}
    exec(compile(code, bp, "exec"), g)
    install_deform_logger_in(g)
    return g["BiRefNet"], g["BiRefNetConfig"], os.path.join(repo_dir, "model.safetensors")


def convert_to_nn(size: int, out_path: str) -> None:
    import coremltools as ct
    from safetensors.torch import load_file

    BiRefNet, BiRefNetConfig, weights_path = _import_birefnet()

    install_deform_logger()

    # Register a *placeholder* converter for torchvision::deform_conv2d that
    # emits a single regular convolution (ignoring offsets/mask). The output
    # SHAPE matches a real deform_conv2d, which is all we need so the rest of
    # the model traces and converts. We replace this conv with a custom layer
    # in the spec post-processing step.
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.frontend.torch.torch_op_registry import (
        _TORCH_OPS_REGISTRY,
        register_torch_op,
    )
    from coremltools.converters.mil.frontend.torch.ops import _get_inputs

    if "torchvision::deform_conv2d" in _TORCH_OPS_REGISTRY:
        del _TORCH_OPS_REGISTRY["torchvision::deform_conv2d"]

    @register_torch_op(torch_alias=["torchvision::deform_conv2d"])
    def _placeholder_deform(context, node):
        inp = _get_inputs(context, node)
        x = inp[0]; w = inp[1]
        offset = inp[2]
        mask = inp[3] if len(inp) > 3 and inp[3] is not None else None
        bias = inp[4] if len(inp) > 4 and inp[4] is not None else None
        sH = int(inp[5].val) if len(inp) > 5 and inp[5] is not None else 1
        sW = int(inp[6].val) if len(inp) > 6 and inp[6] is not None else 1
        pH = int(inp[7].val) if len(inp) > 7 and inp[7] is not None else 0
        pW = int(inp[8].val) if len(inp) > 8 and inp[8] is not None else 0
        dH = int(inp[9].val) if len(inp) > 9 and inp[9] is not None else 1
        dW = int(inp[10].val) if len(inp) > 10 and inp[10] is not None else 1

        # Real conv (correct output shape). Use a temporary name so we can compose.
        conv_out = mb.conv(
            x=x, weight=w, bias=bias,
            strides=[sH or 1, sW or 1],
            pad=[pH, pH, pW, pW], pad_type="custom",
            dilations=[dH or 1, dW or 1],
            groups=1,
            name=node.name + "_conv_inner",
        )
        # Anchor offset and mask in the graph so MIL DCE doesn't prune them.
        # We multiply-by-zero their reduce_mean and add the result back.
        offset_anchor = mb.reduce_mean(x=offset, axes=[1, 2, 3], keep_dims=False,
                                       name=node.name + "_off_anchor")
        zero_off = mb.mul(x=offset_anchor, y=0.0, name=node.name + "_off_zero")
        out = mb.add(x=conv_out, y=zero_off, name=node.name + "_with_off")
        if mask is not None:
            mask_anchor = mb.reduce_mean(x=mask, axes=[1, 2, 3], keep_dims=False,
                                         name=node.name + "_mask_anchor")
            zero_mask = mb.mul(x=mask_anchor, y=0.0, name=node.name + "_mask_zero")
            out = mb.add(x=out, y=zero_mask, name=node.name)
        else:
            out = mb.identity(x=out, name=node.name)
        context.add(out)
    print("[convert] registered placeholder deform_conv2d (regular conv + anchors)")

    print(f"Loading BiRefNet, tracing at {size}x{size}...")
    model = BiRefNet(BiRefNetConfig())
    model.load_state_dict(load_file(weights_path))
    model.eval().cpu()
    x = torch.randn(1, 3, size, size)
    with torch.no_grad():
        traced = torch.jit.trace(model, x, strict=False)

    print(f"[trace] captured {len(_DEFORM_CALLS)} deform_conv2d calls:")
    for d in _DEFORM_CALLS:
        print(f"  #{d.call_idx}: in={d.in_channels} out={d.out_channels} "
              f"k={d.kernel_h}x{d.kernel_w} s={d.stride_h} p={d.pad_h} mask={d.use_mask}")

    pipeline = ct.PassPipeline.DEFAULT
    pipeline.remove_passes(["common::fuse_transpose_matmul"])

    print("[convert] -> NeuralNetwork format")
    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name="image", shape=(1, 3, size, size))],
        outputs=[ct.TensorType(name="mask")],
        convert_to="neuralnetwork",
        compute_units=ct.ComputeUnit.CPU_AND_GPU,
        pass_pipeline=pipeline,
    )
    mlmodel.save(out_path)
    print(f"[convert] saved (pre-patch) {out_path}")


# ---------------------------------------------------------------------------
# Phase 3: spec patching - replace decomposed clusters with custom layers
# ---------------------------------------------------------------------------

def _layer_inputs(layer) -> list[str]:
    return list(layer.input)


def _layer_outputs(layer) -> list[str]:
    return list(layer.output)


def _build_producer_map(layers) -> dict[str, int]:
    """tensor_name -> index of the layer that produces it."""
    out: dict[str, int] = {}
    for i, lyr in enumerate(layers):
        for o in lyr.output:
            out[o] = i
    return out


def _trace_back_to_inputs(layers, producers: dict[str, int], start_layer_idx: int,
                          model_inputs: set[str]) -> set[str]:
    """BFS upstream from a layer; return tensor names that are model inputs
    OR that come from the activations side (not weight constants)."""
    seen_layers: set[int] = set()
    stack = [start_layer_idx]
    upstream_tensors: set[str] = set()
    while stack:
        idx = stack.pop()
        if idx in seen_layers:
            continue
        seen_layers.add(idx)
        for t in _layer_inputs(layers[idx]):
            upstream_tensors.add(t)
            if t in model_inputs:
                continue
            prod = producers.get(t)
            if prod is not None:
                stack.append(prod)
    return upstream_tensors


def _find_three_terminals(layers, producers, start_idx, model_inputs) -> list[str]:
    """Find the three external tensors that feed the decomposed cluster:
    image (the input being sampled, usually a pad output or earlier activation),
    offset (channel count = 2*kH*kW), mask (channel count = kH*kW).

    Approach: walk upstream from start_idx collecting all tensors. From those,
    pick (a) the tensor whose producer is OUTSIDE the cluster and is a generic
    activation tensor — the image. The offset and mask are whatever upstream
    tensors we hit that have channels matching 2*kH*kW or kH*kW.

    For BiRefNet specifically, offset and mask are produced by `offset_conv`
    and `modulator_conv` (regular Conv2d), and `image` is the input to those
    convs. So inside the cluster's upstream graph, the offset and mask
    tensors will be produced by separate convolution layers whose channel
    counts identify them.
    """
    raise NotImplementedError  # unused — replaced by _find_cluster_io below


def _layer_output_channels(layer, ch_lookup: dict[str, int]) -> int | None:
    which = layer.WhichOneof("layer")
    if which == "convolution":
        return int(layer.convolution.outputChannels)
    if which == "innerProduct":
        return int(layer.innerProduct.outputChannels)
    # For other layers, fall back to the input's channel count
    if layer.input:
        return ch_lookup.get(layer.input[0])
    return None


def _build_channel_lookup(spec) -> dict[str, int]:
    """tensor_name -> channel count (best effort)."""
    out: dict[str, int] = {}
    # Model inputs
    for inp in spec.description.input:
        s = list(inp.type.multiArrayType.shape)
        if len(s) == 3:
            out[inp.name] = int(s[0])
        elif len(s) == 4:
            out[inp.name] = int(s[1])
    # Walk layers - propagate channel counts through layers we understand
    for lyr in spec.neuralNetwork.layers:
        which = lyr.WhichOneof("layer")
        if which == "convolution":
            for o in lyr.output:
                out[o] = int(lyr.convolution.outputChannels)
        elif which == "padding" or which == "constantPad":
            # padding preserves channels
            if lyr.input:
                c = out.get(lyr.input[0])
                if c is not None:
                    for o in lyr.output:
                        out[o] = c
        elif which == "concat":
            # concat along axis=1 (channel) sums; otherwise preserve
            try:
                axis = lyr.concat.axis
            except Exception:
                axis = 1
            if axis == 1 and len(lyr.input) > 1:
                total = 0
                ok = True
                for ti in lyr.input:
                    c = out.get(ti)
                    if c is None:
                        ok = False
                        break
                    total += c
                if ok:
                    for o in lyr.output:
                        out[o] = total
            else:
                if lyr.input:
                    c = out.get(lyr.input[0])
                    if c is not None:
                        for o in lyr.output:
                            out[o] = c
        else:
            # default: pass through input[0] channels
            if lyr.input:
                c = out.get(lyr.input[0])
                if c is not None:
                    for o in lyr.output:
                        out[o] = c
    return out


def _find_cluster_io(layers, producers, terminal_idx: int, call: DeformCall,
                     ch_lookup: dict[str, int], model_inputs: set[str]) -> tuple[str, str, str] | None:
    """Walk upstream from the terminal 1x1 conv and find:
       - image:  upstream activation with channels = call.in_channels
                 (this is the tensor that gets resampled)
       - offset: upstream activation with channels = 2*kH*kW*call.in_channels//? ...
                 actually channels = 2*kH*kW (offset_groups assumed = 1)
       - mask:   upstream activation with channels = kH*kW

    Strategy: collect all tensor names reachable upstream from terminal_idx.
    Then for each, look up the channel count via ch_lookup. Pick the first
    tensor matching each expected channel count.
    """
    seen: set[int] = set()
    stack = [terminal_idx]
    candidates: list[str] = []
    while stack:
        idx = stack.pop()
        if idx in seen:
            continue
        seen.add(idx)
        for t in layers[idx].input:
            candidates.append(t)
            if t in model_inputs:
                continue
            p = producers.get(t)
            if p is not None:
                stack.append(p)

    want_offset_ch = 2 * call.kernel_h * call.kernel_w  # offset_groups = 1
    want_mask_ch = call.kernel_h * call.kernel_w
    want_image_ch = call.in_channels

    image = offset = mask = None
    for t in candidates:
        c = ch_lookup.get(t)
        if c is None:
            continue
        if image is None and c == want_image_ch:
            # The "image" tensor for the deform op is the one fed into the
            # offset_conv / modulator_conv too. We pick the most-shared one.
            image = t
        if offset is None and c == want_offset_ch:
            offset = t
        if mask is None and c == want_mask_ch:
            mask = t
        if image and offset and mask:
            break

    if not (image and offset and mask):
        print(f"  [io] FAIL call#{call.call_idx}: image={image} offset={offset} mask={mask}")
        return None
    return image, offset, mask


def patch_with_custom_layers(in_path: str, out_path: str) -> int:
    """Returns number of clusters successfully patched."""
    import coremltools as ct
    print(f"\n[patch] loading {in_path}")
    m = ct.models.MLModel(in_path, skip_model_load=True)
    spec = m.get_spec()
    nn = spec.neuralNetwork
    layers = nn.layers
    print(f"[patch] {len(layers)} layers in spec")

    model_inputs = {i.name for i in spec.description.input}
    producers = _build_producer_map(layers)
    ch_lookup = _build_channel_lookup(spec)

    # Find candidate terminal 1x1 convs whose (kernelChannels, outputChannels)
    # match a captured deform call.
    candidates: list[tuple[int, DeformCall]] = []
    used_layer_idx: set[int] = set()
    used_call_idx: set[int] = set()

    # Match by name suffix: `_placeholder_deform` emits the conv with
    # name = node.name + "_conv_inner". Each MIL node has a unique name,
    # so this gives a one-to-one match without channel ambiguity.
    inner_convs = [(i, l) for i, l in enumerate(layers)
                   if l.WhichOneof("layer") == "convolution"
                   and l.name.endswith("_conv_inner")]
    print(f"[patch] {len(inner_convs)} placeholder convs (name ends with _conv_inner)")

    # Build a map: matching by the conv's signature uniquely picks the right
    # call. Multiple captures can correspond to one inner conv (JIT phantom
    # captures), so we just use the FIRST captured call matching each inner
    # conv's signature.
    for li, lyr in inner_convs:
        c = lyr.convolution
        ks = list(c.kernelSize)
        for ci, call in enumerate(_DEFORM_CALLS):
            if ci in used_call_idx:
                continue
            if (ks == [call.kernel_h, call.kernel_w]
                and c.kernelChannels == call.in_channels
                and c.outputChannels == call.out_channels):
                candidates.append((li, call))
                used_layer_idx.add(li)
                used_call_idx.add(ci)
                break

    print(f"[patch] matched {len(candidates)}/{len(_DEFORM_CALLS)} clusters")
    if len(candidates) != len(_DEFORM_CALLS):
        unmatched = [c.call_idx for c in _DEFORM_CALLS if c.call_idx not in used_call_idx]
        print(f"[patch] unmatched call indices: {unmatched}")

    # For each match, find image/offset/mask, build a custom layer, reroute.
    # Process in reverse order of layer index so that inserting custom layers
    # for earlier matches doesn't shift the indices of later matches.
    candidates.sort(key=lambda x: x[0], reverse=True)
    patched = 0
    # Names of layers that are part of a successfully-replaced placeholder
    # cluster. After all rerouting is done, we delete these from the spec so
    # CoreML's espresso engine doesn't try to execute the dead branches.
    dead_layer_names: set[str] = set()
    for li, call in candidates:
        terminal = layers[li]
        terminal_name = terminal.name  # e.g. "input.1123_conv_inner"
        if not terminal_name.endswith("_conv_inner"):
            print(f"  [skip] layer index {li} no longer points to placeholder conv "
                  f"(name='{terminal_name}'); index drift")
            continue
        node_name = terminal_name[:-len("_conv_inner")]  # "input.1123"

        # The placeholder cluster for this deform call has these layers,
        # named deterministically by the converter:
        #   {node}_conv_inner   conv (this is `terminal`)
        #   {node}_off_anchor   reduce_mean (input = offset tensor)
        #   {node}_off_zero     multiply  (input = off_anchor)
        #   {node}_with_off     add       (= conv_inner + off_zero)
        #   {node}_mask_anchor  reduce_mean (input = mask tensor)  [if use_mask]
        #   {node}_mask_zero    multiply  (input = mask_anchor)    [if use_mask]
        #   {node}              add       (= with_off + mask_zero) [final]
        # Pull offset/mask tensors from the anchors.
        image = terminal.input[0]
        offset = None
        mask = None
        cluster_layer_names = {
            f"{node_name}_conv_inner",
            f"{node_name}_off_anchor",
            f"{node_name}_off_zero",
            f"{node_name}_with_off",
            f"{node_name}_mask_anchor",
            f"{node_name}_mask_zero",
            node_name,
        }
        cluster_last_idx = li
        for j, l in enumerate(layers):
            if l.name == f"{node_name}_off_anchor" and l.input:
                offset = l.input[0]
            elif l.name == f"{node_name}_mask_anchor" and l.input:
                mask = l.input[0]
            if l.name in cluster_layer_names and j > cluster_last_idx:
                cluster_last_idx = j
        # The cluster's final output tensor name is `node_name`.
        terminal_out = node_name

        if offset is None or (call.use_mask and mask is None):
            print(f"  [io] FAIL call#{call.call_idx} ({node_name}): "
                  f"image={image} offset={offset} mask={mask}")
            continue
        print(f"[patch] cluster terminal layer[{li}] '{terminal.name}' "
              f"-> image={image} offset={offset} mask={mask}")

        # Build a new custom layer node and insert it AFTER the placeholder
        # cluster's last op so producer-before-consumer order is preserved.
        # We can't insert into a protobuf RepeatedField directly, so build a
        # fresh layer message and use Insert().
        from coremltools.proto import NeuralNetwork_pb2 as nn_pb
        new_lyr = nn_pb.NeuralNetworkLayer()
        new_lyr.name = f"deform_custom_{call.call_idx}"
        new_lyr.input.extend([image, offset, mask])
        custom_out = f"deform_custom_{call.call_idx}_out"
        new_lyr.output.append(custom_out)
        cust = new_lyr.custom
        cust.className = "DeformConv2DLayer"
        cust.parameters["out_channels"].intValue = call.out_channels
        cust.parameters["kernel_h"].intValue = call.kernel_h
        cust.parameters["kernel_w"].intValue = call.kernel_w
        cust.parameters["stride_h"].intValue = call.stride_h
        cust.parameters["stride_w"].intValue = call.stride_w
        cust.parameters["pad_h"].intValue = call.pad_h
        cust.parameters["pad_w"].intValue = call.pad_w
        cust.parameters["dilation_h"].intValue = call.dilation_h
        cust.parameters["dilation_w"].intValue = call.dilation_w
        cust.parameters["groups"].intValue = 1
        cust.parameters["offset_groups"].intValue = 1
        cust.parameters["use_mask"].boolValue = call.use_mask
        # weight blob
        wb = cust.weights.add()
        wb.floatValue.extend(call.weight_np.flatten().tolist())
        if call.bias_np is not None:
            bb = cust.weights.add()
            bb.floatValue.extend(call.bias_np.flatten().tolist())

        # Insert the custom layer immediately after the cluster's final op,
        # so producer order is correct.
        layers.insert(cluster_last_idx + 1, new_lyr)

        # Reroute downstream consumers: any layer reading terminal_out
        # should read custom_out instead.
        for downstream in layers:
            if downstream is new_lyr:
                continue
            for k, name in enumerate(list(downstream.input)):
                if name == terminal_out:
                    downstream.input[k] = custom_out
        # Also handle if terminal_out is a model output
        for outd in spec.description.output:
            if outd.name == terminal_out:
                outd.name = custom_out
        # Mark all layers belonging to this cluster for deletion. They were
        # rerouted around, so they're now dead branches.
        dead_layer_names.update(cluster_layer_names)
        patched += 1

    print(f"[patch] inserted {patched} custom layers")

    # Delete the dead placeholder/anchor layers. CoreML's espresso engine
    # schedules every layer in the spec, so leaving them in causes execution
    # errors even though they're disconnected from the output.
    if dead_layer_names:
        kept_layers = [l for l in layers if l.name not in dead_layer_names]
        deleted = len(layers) - len(kept_layers)
        del nn.layers[:]
        nn.layers.extend(kept_layers)
        print(f"[patch] deleted {deleted} dead placeholder layers")

    # Save patched spec
    new_model = ct.models.MLModel(spec, skip_model_load=True)
    new_model.save(out_path)
    print(f"[patch] saved {out_path}")
    return patched


# ---------------------------------------------------------------------------
# Phase 4: optional FP16 quantization
# ---------------------------------------------------------------------------

def quantize_fp16(in_path: str, out_path: str) -> None:
    import coremltools as ct
    from coremltools.models.neural_network import quantization_utils

    print(f"\n[quant] FP16 quantizing {in_path}")
    m = ct.models.MLModel(in_path, skip_model_load=True)

    # At higher input resolutions, BiRefNet emits some loadConstantND
    # tensors (shape constants for reshape ops) whose values exceed
    # FP16's max (~65504) just because they encode large sizes. Those
    # aren't model weights — they're shape parameters and shouldn't be
    # quantized. Skip them via the selector.
    selector = quantization_utils.AdvancedQuantizedLayerSelector(
        skip_layer_types=["loadConstant", "loadConstantND"],
    )
    try:
        q = quantization_utils.quantize_weights(
            m, nbits=16, selector=selector,
        )
        q.save(out_path)
        print(f"[quant] OK -> {out_path}")
    except Exception as e:
        print(f"[quant] FAILED: {e}")
        m.save(out_path)


# ---------------------------------------------------------------------------
# Phase 5: compile via xcrun coremlc
# ---------------------------------------------------------------------------

def compile_test(mlmodel_path: str) -> bool:
    out_dir = mlmodel_path + ".compiled"
    os.makedirs(out_dir, exist_ok=True)
    print(f"\n[coremlc] xcrun coremlc compile {mlmodel_path} {out_dir}")
    r = subprocess.run(
        ["xcrun", "coremlc", "compile", mlmodel_path, out_dir],
        capture_output=True, text=True,
    )
    sys.stdout.write(r.stdout)
    if r.returncode != 0:
        sys.stderr.write(r.stderr)
        print(f"[coremlc] FAILED")
        return False
    print(f"[coremlc] OK -> {out_dir}")
    return True


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="/tmp/BiRefNet_custom.mlmodel")
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--quantize-fp16", action="store_true")
    p.add_argument("--compile-test", action="store_true")
    a = p.parse_args()

    base, ext = os.path.splitext(a.output)
    pre_path = base + "_pre" + ext
    convert_to_nn(a.size, pre_path)

    n = patch_with_custom_layers(pre_path, a.output)
    if n == 0:
        print("\n[main] no clusters patched; exiting")
        return

    final_path = a.output
    if a.quantize_fp16:
        q_path = final_path.replace(".mlmodel", "_fp16.mlmodel")
        quantize_fp16(final_path, q_path)
        final_path = q_path

    if a.compile_test:
        compile_test(final_path)


if __name__ == "__main__":
    main()
