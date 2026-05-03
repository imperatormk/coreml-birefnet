"""
Convert ONLY the Swin encoder backbone of BiRefNet to mlprogram.
Used to test whether ANE compile hangs are caused by Swin's 6D reshapes,
or by some downstream BiRefNet pattern (decoder, ASPP, deform_conv).

Outputs an mlpackage of just the encoder -> we can time MLModel(...,configuration=ALL)
load and see if ANE compile hangs on the Swin backbone alone.
"""
import argparse
import os
import re
import sys
import torch
import coremltools as ct
from huggingface_hub import snapshot_download
from safetensors.torch import load_file


def import_birefnet(patch_swin: bool = False):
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


class SwinOnly(torch.nn.Module):
    """Wrapper that runs only BiRefNet's Swin encoder, returns the deepest feature."""
    def __init__(self, full_model):
        super().__init__()
        # BiRefNet's encoder is .bb (the Swin backbone). It returns a list of
        # multi-scale features [c1, c2, c3, c4]. We return the deepest one.
        self.bb = full_model.bb

    def forward(self, x):
        feats = self.bb(x)
        # Return all 4 scales as a single concat of the deepest one for simplicity.
        # Actually just return the deepest feature — tests Swin in isolation.
        return feats[-1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="BiRefNet_swin_only.mlpackage")
    p.add_argument("--size", type=int, default=1024)
    p.add_argument("--patch-swin", action="store_true",
                   help="Use ANE-friendly rank-5 window_partition/reverse")
    a = p.parse_args()

    BiRefNet, BiRefNetConfig, weights_path = import_birefnet(patch_swin=a.patch_swin)

    print(f"Loading BiRefNet, extracting Swin encoder...")
    full = BiRefNet(BiRefNetConfig())
    full.load_state_dict(load_file(weights_path))
    full.eval().cpu()

    swin = SwinOnly(full)
    swin.eval()

    x = torch.randn(1, 3, a.size, a.size)
    with torch.no_grad():
        traced = torch.jit.trace(swin, x, strict=False)

    print("[convert] -> mlprogram fp16, iOS18, skip_model_load=True")
    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name="image", shape=(1, 3, a.size, a.size))],
        outputs=[ct.TensorType(name="feat")],
        minimum_deployment_target=ct.target.iOS18,
        compute_units=ct.ComputeUnit.CPU_AND_GPU,
        compute_precision=ct.precision.FLOAT16,
        skip_model_load=True,
    )
    mlmodel.save(a.output)
    print(f"Saved {a.output}")


if __name__ == "__main__":
    main()
