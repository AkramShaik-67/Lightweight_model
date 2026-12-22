Lightweight HSViT with Model Compression

## Overview

This project detects real and deepfake face images using a hybrid SwinV2 and Vision Transformer (ViT) model, called HSViT. Bidirectional cross-attention combines features from both branches. Occlusion sensitivity provides visual explanations of model predictions.

The extension applies dynamic INT8 quantization to compatible fusion and classifier layers and compares the saved model size, CPU latency and detection metrics with the original FP32 model. Both transformer backbones remain FP32 in the recorded experiment.

## Dataset

The notebook uses the [Deepfake Kaggle dataset](https://www.kaggle.com/datasets/shaikakram67/deepfake). It expects:

```text
Dataset/
├── Train/{Fake,Real}/
├── Validation/{Fake,Real}/
└── Test/{Fake,Real}/
```

The notebook can download it with `kagglehub.dataset_download("shaikakram67/deepfake")`. For a local copy, set `train_dir`, `val_dir` and `test_dir` to the corresponding folders. Keep class ordering consistent across splits. The notebook includes a cross-split duplicate audit; identity overlap may still exist.

## Method

1. Resize images to 256 × 256, apply bilateral filtering and normalize using ImageNet statistics. Training also uses random augmentation.
2. Extract features with `swinv2_tiny_window16_256` and `vit_base_patch16_224` configured for 256-pixel input.
3. Fuse token features with bidirectional cross-attention, pool them and classify each image as Fake or Real.
4. Train with AdamW, label smoothing, learning-rate scheduling and EMA validation. Select the checkpoint using validation results.
5. Evaluate the held-out test set and generate occlusion maps.
6. Copy the trained model to CPU, dynamically quantize compatible fusion and classifier linear layers, and compare both versions.

## Recorded results

The saved run reports the following on the full test set of 1,184 images:

| Metric | Result |
| --- | ---: |
| Accuracy | 93.16% |
| Weighted precision | 93.51% |
| Weighted recall | 93.16% |
| Weighted F1 | 93.15% |
| Fake-class AUC | 0.9653 |
| Test loss | 0.3513 |
| 95% Wilson accuracy interval | 91.58–94.46% |

The selected checkpoint was epoch 48, with 97.56% validation accuracy. Results may differ across runs.

### Compression comparison

The recorded CPU comparison used batch size 16 and excluded two warm-up batches from both metrics and timing, leaving 1,152 evaluated images.

| Metric | Original FP32 | Partial dynamic INT8 |
| --- | ---: | ---: |
| Saved state size (MB as reported by notebook) | 441.35 | 438.36 |
| Mean batch latency (ms) | 8789.75 | 8822.44 |
| Accuracy | 0.9323 | 0.9323 |
| Weighted precision | 0.9355 | 0.9355 |
| Weighted recall | 0.9323 | 0.9323 |
| Weighted F1 | 0.9321 | 0.9321 |
| Fake-class AUC | 0.9642 | 0.9697 |

The saved state was about 0.68% smaller. Mean CPU latency was slightly higher. The notebook divides bytes by 1024², so its displayed MB values are technically MiB. These measurements are specific to this run and hardware. The compression subset differs from the full test set above.

## Requirements

Use a Python environment supported by your PyTorch build. Install the main dependencies:

```bash
pip install torch torchvision timm kagglehub numpy matplotlib opencv-python scikit-learn pillow scipy jupyter
```

For GPU training, choose the PyTorch build appropriate for your CUDA environment using the [PyTorch installation guide](https://pytorch.org/get-started/locally/). CPU inference is used for the compression comparison.

## How to run

1. Open `do-it-bro.ipynb` in Jupyter, Kaggle or Colab.
2. Install dependencies and enable a GPU for training if available.
3. Run the dataset setup and verify the split paths and class names.
4. Run preprocessing, model construction and training cells in order, or restore a compatible best checkpoint.
5. Run the test evaluation, training curves, ROC and confusion matrix cells.
6. Run the XAI cells to inspect predictions.
7. Run the compression cell after restoring the selected model. It creates CPU copies and saves the comparison in `compression_results/`.

The first download and pretrained weight initialization require internet access. Training the two backbones can require substantial GPU memory and time. Quantization support depends on the installed PyTorch and CPU backend.

## Outputs

The notebook can produce:

```text
best_hybrid_model.pth
results/
  test_metrics.json
  test_predictions.csv
  robustness.csv
  model_cost.json
compression_results/
  hsvit_original_state.pth
  hsvit_dynamic_int8_state.pth
  compression_comparison.json
  compression_comparison.csv
```

It also displays training and validation curves, a confusion matrix, ROC curves and XAI heatmaps. Files are created only when the corresponding cells complete. Restore the same architecture and quantization configuration before loading a quantized state dictionary.

## Explainability and limitations

Occlusion sensitivity masks image regions and measures changes in the selected class probability. A heatmap shows which regions influence the model. It does not establish the location of a forgery or prove image authenticity.

Partial quantization leaves most weights in the two FP32 backbones. Quantizing every linear layer with the same eager method can fail because the installed SwinV2 implementation accesses `qkv.weight` directly. Larger reductions may require a compatible deployment runtime or training a smaller student model. Evaluate any replacement on the same held-out split.

Keep training and test data separate and consider identity or source-video overlap when interpreting results. Cross-dataset performance can vary. Review dataset usage terms before redistributing images.

## References

- [Primary dataset](https://www.kaggle.com/datasets/shaikakram67/deepfake)
- [External dataset: Deepfake and Real Images](https://www.kaggle.com/datasets/manjilkarki/deepfake-and-real-images)
- [External dataset: Real and Fake Images for Image Forensics](https://www.kaggle.com/datasets/shivamardeshna/real-and-fake-images-dataset-for-image-forensics)
- [External dataset: FaceForensics++ C23 Extracted Faces]( https://www.kaggle.com/datasets/gradientvoyager/faceforensics-c23-extracted-faces-100k)
- [External dataset: Real and Fake Images for Image Forensics](https://www.kaggle.com/datasets/shivamardeshna/real-and-fake-images-dataset-for-image-forensics)
- [External dataset: FaceForensics++ C23 Extracted Faces](https://www.kaggle.com/datasets/gradientvoyager/faceforensics-c23-extracted-faces-100k)
