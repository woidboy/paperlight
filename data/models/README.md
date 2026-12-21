# Document detection model

`fairscan-segmentation.onnx` is FairScan's document segmentation model,
converted to ONNX so that OpenCV can run it.

- **Author:** Pierre-Yves Nicolas
- **Source:** https://github.com/pynicolas/fairscan-segmentation-model, release v1.2.0
  (`fairscan-segmentation-model.pt`, sha256 `9d6a0407aafe23b4a0194464f6de0bf94b31f57b4b9b2a5532e605bc02e05f9f`)
- **License:** GPL-3.0, the same as Paperlight. Training code and dataset
  references are in the source repository.
- **Architecture:** DeepLabV3+ with a MobileNet v2 encoder (segmentation-models-pytorch 0.5.0)
- **Input:** 1×3×256×256 float32 RGB, ImageNet-normalised. **Output:** 1×1×256×256 logits.

To regenerate it (sha256 of this file: `78f2bf1a52c95b8210d7c28143bd02f0a08f951152fd212d80224d6c2a31d271`):

```sh
pip install torch segmentation-models-pytorch==0.5.0 onnx
curl -LO https://github.com/pynicolas/fairscan-segmentation-model/releases/download/v1.2.0/fairscan-segmentation-model.pt
python3 tools/convert_fairscan_model.py fairscan-segmentation-model.pt data/models/fairscan-segmentation.onnx
```

The output can differ byte for byte between PyTorch versions, but the model
computes the same result.
