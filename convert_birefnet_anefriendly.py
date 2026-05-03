#!/usr/bin/env python3
"""
Convert BiRefNet to a CoreML mlpackage that REPLACES every deform_conv2d call
with a plain Conv2d (same weights, ignoring the learned offsets and mask).

Hypothesis: the grid_sample-based decomposition is what blocks ANE; replacing
it with regular conv should let CoreML's `.all` compute unit dispatch the
whole model to ANE.

Quality will degrade vs the original BiRefNet (we're discarding the
deformability), but this is a perf upper-bound experiment. If the speedup
materializes, the next step is to retrain / fine-tune to recover quality
without grid_sample (e.g., dilated conv, conditional conv, or a small
correction network).

Usage:
    python convert_birefnet_anefriendly.py --output BiRefNet_ane_1024.mlpackage --size 1024
"""

import argparse
import os
import re
import sys

import torch
import coremltools as ct
from huggingface_hub import snapshot_download
from safetensors.torch import load_file


def register_deform_conv2d_as_plain_conv():
    """Override torchvision::deform_conv2d to emit a plain mb.conv with the
    real weights. Inputs offset/mask are consumed via a 0*reduce_mean trick so
    MIL DCE doesn't crash."""
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.frontend.torch.torch_op_registry import (
        _TORCH_OPS_REGISTRY,
        register_torch_op,
    )
    from coremltools.converters.mil.frontend.torch.ops import _get_inputs

    if "torchvision::deform_conv2d" in _TORCH_OPS_REGISTRY:
        del _TORCH_OPS_REGISTRY["torchvision::deform_conv2d"]

    @register_torch_op(torch_alias=["torchvision::deform_conv2d"])
    def torchvision_deform_conv2d_as_plain(context, node):
        inputs = _get_inputs(context, node)
        # JIT signature: input, weight, offset, mask, bias, sH, sW, pH, pW, dH, dW, groups, offset_groups, use_mask
        x      = inputs[0]
        weight = inputs[1]
        offset = inputs[2]
        mask   = inputs[3] if len(inputs) > 3 else None
        bias   = inputs[4] if len(inputs) > 4 and inputs[4] is not None else None

        def s(idx, default):
            inp = inputs[idx] if len(inputs) > idx else None
            if inp is None:
                return default
            v = inp.val
            if hasattr(v, "__len__") and len(v) > 0:
                return int(v[0]) if v[0] != 0 else default
            return int(v) if v != 0 else default

        sH = s(5, 1); sW = s(6, 1)
        pH = s(7, 0); pW = s(8, 0)
        dH = s(9, 1); dW = s(10, 1)
        groups = s(11, 1)

        # Plain conv with the real weights, ignoring offset/mask values.
        out = mb.conv(
            x=x,
            weight=weight,
            bias=bias,
            strides=[sH, sW],
            pad=[pH, pH, pW, pW],
            pad_type="custom",
            dilations=[dH, dW],
            groups=groups,
            name=node.name + "_plain",
        )

        # Anchor offset/mask via reduce_mean × 0 + identity, so MIL doesn't
        # constant-fold them away (they need to remain in the graph because the
        # rest of BiRefNet computes them).
        off_anchor = mb.reduce_mean(x=offset, axes=[1, 2, 3], keep_dims=False,
                                    name=node.name + "_off_a")
        zero_off = mb.mul(x=off_anchor, y=0.0, name=node.name + "_off_z")
        out = mb.add(x=out, y=zero_off, name=node.name + "_with_off")
        if mask is not None:
            m_anchor = mb.reduce_mean(x=mask, axes=[1, 2, 3], keep_dims=False,
                                      name=node.name + "_m_a")
            zero_m = mb.mul(x=m_anchor, y=0.0, name=node.name + "_m_z")
            out = mb.add(x=out, y=zero_m, name=node.name)
        else:
            out = mb.identity(x=out, name=node.name)
        context.add(out)

    print("[convert] registered ANE-friendly deform_conv2d → plain conv")


def import_birefnet():
    repo = snapshot_download("ZhengPeng7/BiRefNet")
    sys.path.insert(0, repo)
    bp = os.path.join(repo, "birefnet.py")
    code = open(bp).read()
    code = re.sub(r"\[x\.item\(\) for x in (torch\.linspace\([^)]+\))\]",
                  r"\1.tolist()", code)
    code = code.replace("from .BiRefNet_config import BiRefNetConfig",
                        "from BiRefNet_config import BiRefNetConfig")
    g: dict = {}
    exec(compile(code, bp, "exec"), g)
    return g["BiRefNet"], g["BiRefNetConfig"], os.path.join(repo, "model.safetensors")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="BiRefNet_ane_1024.mlpackage")
    p.add_argument("--size", type=int, default=1024)
    a = p.parse_args()

    BiRefNet, BiRefNetConfig, weights_path = import_birefnet()

    register_deform_conv2d_as_plain_conv()

    print(f"Loading BiRefNet, tracing at {a.size}x{a.size}...")
    model = BiRefNet(BiRefNetConfig())
    model.load_state_dict(load_file(weights_path))
    model.eval().cpu()
    x = torch.randn(1, 3, a.size, a.size)
    with torch.no_grad():
        traced = torch.jit.trace(model, x, strict=False)

    pipeline = ct.PassPipeline.DEFAULT
    pipeline.remove_passes(["common::fuse_transpose_matmul"])

    print("[convert] -> mlprogram fp16, iOS18, skip_model_load=True")
    # skip_model_load=True avoids the 60+ minute ANE compile that ct.convert
    # does on Mac when compute_units=ALL. We just want the saved mlpackage to
    # ship to iPhone; the iPhone will compile lazily on first load.
    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name="image", shape=(1, 3, a.size, a.size))],
        outputs=[ct.TensorType(name="mask")],
        minimum_deployment_target=ct.target.iOS18,
        compute_units=ct.ComputeUnit.CPU_AND_GPU,  # cheap eligibility check only
        compute_precision=ct.precision.FLOAT16,
        pass_pipeline=pipeline,
        skip_model_load=True,
    )
    mlmodel.save(a.output)
    print(f"Saved {a.output}")


if __name__ == "__main__":
    main()
