#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Convert FairScan's document segmentation model to ONNX for OpenCV.

The model is by Pierre-Yves Nicolas, GPL-3.0:
https://github.com/pynicolas/fairscan-segmentation-model

Usage:
    pip install torch segmentation-models-pytorch==0.5.0 onnx
    curl -LO https://github.com/pynicolas/fairscan-segmentation-model/releases/download/v1.2.0/fairscan-segmentation-model.pt
    python3 tools/convert_fairscan_model.py fairscan-segmentation-model.pt data/models/fairscan-segmentation.onnx

Input: 1x3x256x256 float32 RGB, ImageNet-normalised (as in training).
Output: 1x1x256x256 logits (apply a sigmoid for probabilities).
"""

import sys

import segmentation_models_pytorch as smp
import torch


def main(src, dst):
    model = smp.DeepLabV3Plus(encoder_name="mobilenet_v2", encoder_weights=None, in_channels=3, classes=1)
    model.load_state_dict(torch.load(src, map_location="cpu"))
    model.eval()
    dummy = torch.randn(1, 3, 256, 256)
    torch.onnx.export(model, dummy, dst, input_names=["image"], output_names=["logits"],
                      opset_version=13, dynamo=False, do_constant_folding=True)
    print(f"Wrote {dst}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
