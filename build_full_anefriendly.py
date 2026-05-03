"""
Full BiRefNet with:
  - rank-5 Swin window_partition/reverse patch (ANE-friendly)
  - REAL deform_conv2d preserved (default coremltools grid_sample decomposition)

Goal: see if full model ANE-compiles at 256² with real deform.
"""
import argparse
import os
import re
import sys
import torch
import coremltools as ct
from huggingface_hub import snapshot_download
from safetensors.torch import load_file


def import_birefnet(patch_swin: bool = True):
    repo = snapshot_download("ZhengPeng7/BiRefNet")
    sys.path.insert(0, repo)
    bp = os.path.join(repo, "birefnet.py")
    code = open(bp).read()
    code = re.sub(r"\[x\.item\(\) for x in (torch\.linspace\([^)]+\))\]", r"\1.tolist()", code)
    code = code.replace("from .BiRefNet_config import BiRefNetConfig",
                        "from BiRefNet_config import BiRefNetConfig")
    g: dict = {}
    exec(compile(code, bp, "exec"), g)
    if patch_swin:
        sys.path.insert(0, os.path.dirname(__file__))
        from swin_ane_friendly_patch import patch_birefnet_module
        patch_birefnet_module(g)
    return g["BiRefNet"], g["BiRefNetConfig"], os.path.join(repo, "model.safetensors")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="/tmp/BiRefNet_full_ane_256.mlpackage")
    p.add_argument("--size", type=int, default=256)
    a = p.parse_args()

    BiRefNet, BiRefNetConfig, weights_path = import_birefnet(patch_swin=True)

    sys.path.insert(0, os.path.dirname(__file__))
    from deform_conv_grid_sample import register_deform_conv2d_real
    register_deform_conv2d_real()

    print(f"Loading BiRefNet (full, real deform), tracing at {a.size}x{a.size}...")
    model = BiRefNet(BiRefNetConfig())
    model.load_state_dict(load_file(weights_path))
    model.eval().cpu()
    x = torch.randn(1, 3, a.size, a.size)
    with torch.no_grad():
        traced = torch.jit.trace(model, x, strict=False)

    print("[convert] -> mlprogram fp16, iOS18, skip_model_load=True")
    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name="image", shape=(1, 3, a.size, a.size))],
        outputs=[ct.TensorType(name="mask")],
        minimum_deployment_target=ct.target.iOS18,
        compute_units=ct.ComputeUnit.CPU_AND_GPU,
        compute_precision=ct.precision.FLOAT16,
        skip_model_load=True,
    )
    mlmodel.save(a.output)
    print(f"Saved {a.output}")


if __name__ == "__main__":
    main()
