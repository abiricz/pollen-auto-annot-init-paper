# Efficient and scalable training set generation for automated pollen monitoring with Hirst-type samplers

[![DOI](https://img.shields.io/badge/DOI-10.1038%2Fs41598--025--31646--2-blue)](https://www.nature.com/articles/s41598-025-31646-2)
[![Dataset](https://img.shields.io/badge/Dataset-Zenodo-orange)](https://doi.org/10.5281/zenodo.15085274)

## Summary

This repository accompanies our study on scalable and automated pollen detection using Hirst-type samplers. We present a minimally supervised pipeline that leverages OWL-ViT for one-shot annotation initialization and a custom refinement process to generate high-quality training datasets with minimal human intervention. The models, based on ViT-enhanced Faster R-CNN architectures, were trained and validated across multi-regional datasets (Hungary, Sweden, France) and tested on real-world airborne pollen samples. Our approach demonstrates robust performance and highlights the potential of transformer-based models and automated dataset generation in pollen monitoring.

---

## Dataset

The accompanying dataset is available on Zenodo:

> **Biricz, A., Magyar, D., Gedda, B., Spanu, A., Fillinger, J., Pesti, A., Csabai, I., & Pollner, P.** (2025). *Dataset for Efficient and scalable training set generation for automated pollen monitoring with Hirst-type samplers* [Data set]. Zenodo. [https://doi.org/10.5281/zenodo.15085274](https://doi.org/10.5281/zenodo.15085274)

The dataset contains:
- **High-resolution pollen scan images** collected from multiple geographic regions (France, Hungary, Sweden)
- **Expert-annotated bounding boxes** in COCO format, suitable for training and benchmarking object detection models
- Annotations produced using Label Studio

**Files:**
| File | Size | Description |
|------|------|-------------|
| `annotations.zip` | 1.2 GB | COCO-format annotations |
| `raw.zip` | 21.7 GB | Raw pollen scan images |

---

## Repository Structure

| Folder | Description |
|--------|-------------|
| `preprocessing/` | Scripts for image preprocessing, annotation initialization via OWL-ViT one-shot detection, COCO format conversion, outlier filtering, and cross-validation split generation |
| `training/` | Training scripts for ViT-enhanced Faster R-CNN object detectors and linear probing classifiers, including Macenko normalization |
| `inference/` | Evaluation and inference scripts for both classifiers and object detectors, including confusion matrix generation |
| `coco_eval_004/` | COCO evaluation utilities for model performance assessment |
| `review_update/` | Additional notebooks added during the peer review process (May–June 2025) containing filtering refinement plots, domain shift analysis, and test dataset cleanliness checks |

---

## Technical Guide and Reproducibility

This section describes the workflow for reproducing our results. All paths in the scripts use placeholders that should be replaced with your local storage paths.

### 1. Preprocessing

#### 1.1 Image Quality Enhancement

Improve multi-focal-plane z-stacked image quality and compress to one extended depth-of-field (EDF) layer:

| File | Description |
|------|-------------|
| `preprocessing/calculate_edf_from_layers_cwt.py` | Computes EDF images using wavelet transform |

#### 1.2 TIFF File Preparation

Create and process generic TIFF files for the pipeline:

| File | Description |
|------|-------------|
| `preprocessing/create_generic_tif_input.ipynb` | Creates standardized TIFF input files |
| `preprocessing/patching_generic_tif_input_with_test.sh` | Patches TIFF data and separates test regions |

#### 1.3 Annotation Initialization (OWL-ViT One-Shot Detection)

Generate initial bounding box annotations using OWL-ViT zero-shot object detection:

| File | Description |
|------|-------------|
| `preprocessing/generate_train_data_and_bboxes_one_shot_on_jpg_tiles.py` | One-shot annotation using OWL-ViT |
| `preprocessing/generate_train_data_and_bboxes_one_shot_on_jpg_tiles.sh` | Batch processing shell script |

#### 1.4 COCO Format Conversion

Convert annotation data to COCO JSON format:

| File | Description |
|------|-------------|
| `preprocessing/convert_annotation_data_to_coco_format.py` | Main conversion script |
| `preprocessing/convert_annotation_data_to_coco_format_owlvitoneshot.sh` | For OWL-ViT annotations |
| `preprocessing/convert_annotation_data_to_coco_format_yolos_correction.sh` | For YOLOS-corrected annotations |
| `preprocessing/convert_annotation_data_to_coco_format_cv_splits.sh` | For cross-validation splits |

#### 1.5 Outlier Filtering

Clean annotations by filtering outliers based on annotation images:

| File | Description |
|------|-------------|
| `preprocessing/annot_init_correction_filtering.py` | Outlier filtering algorithm |
| `preprocessing/annot_init_correction_filtering.sh` | Batch processing shell script |

#### 1.6 YOLOS-Based Annotation Refinement

Train YOLOS model for annotation correction and apply predictions:

| File | Description |
|------|-------------|
| `preprocessing/annot_init_correction_yolos_training.py` | YOLOS training script |
| `preprocessing/annot_init_correction_yolos_training_cleaned.sh` | Training shell script |
| `preprocessing/annot_init_correction_yolos_prediction.py` | YOLOS prediction script |
| `preprocessing/annot_init_correction_yolos_prediction.sh` | Prediction shell script |

#### 1.7 Hand-Annotated Test Set Creation

Create hand-annotated test sets using Label Studio:

```bash
export LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true
export LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT=*specify_root_folder*
label-studio start --port XXXX
```

#### 1.8 Cross-Validation Split Generation

Create training/validation splits and exclude test sets:

| File | Description |
|------|-------------|
| `preprocessing/create_cv_splits.py` | Creates patch splits |
| `preprocessing/create_cv_splits.sh` | Batch processing shell script |

---

### 2. Training

#### 2.1 Macenko Normalization

Pre-calculate Macenko stain normalization factors (saved as `.npy` files, included in the repository):

| File | Description |
|------|-------------|
| `training/macenko_and_checks_hungary.ipynb` | Normalization for Hungary dataset |
| `training/macenko_and_checks_sweden.ipynb` | Normalization for Sweden dataset |

#### 2.2 Linear Probing (Classifier)

| File | Description |
|------|-------------|
| `training/Training_classifier.py` | Linear probing classifier training |
| `training/Training_classifier.sh` | Training shell script |

#### 2.3 Object Detection (Faster R-CNN)

| File | Description |
|------|-------------|
| `training/Training_fasterRCNN_without_FPN.py` | ViT-enhanced Faster R-CNN training |
| `training/Training_fasterRCNN_without_FPN_curated.py` | Training with curated datasets |
| `training/Training_fasterRCNN.sh` | Training shell script |
| `training/Training_fasterRCNN_curated.sh` | Curated training shell script |

---

### 3. Evaluation and Inference

#### 3.1 Linear Probing Evaluation

| File | Description |
|------|-------------|
| `inference/Evaluation_classifier.py` | Classifier evaluation script |
| `inference/Evaluation_classifier.sh` | Evaluation shell script |

#### 3.2 Object Detection Evaluation

| File | Description |
|------|-------------|
| `inference/Tif_inference.py` | Main inference script for TIFF images |
| `inference/Evaluation_fasterRCNN_hyperparam_search.ipynb` | Hyperparameter search evaluation |
| `inference/Evaluation_fasterRCNN_without_FPN_hyperparam_search.sh` | Evaluation shell script |

#### 3.3 Inference Variants

| File | Description |
|------|-------------|
| `inference/Tif_inference_internal.sh` | Internal dataset inference |
| `inference/Tif_inference_external.sh` | External dataset inference |
| `inference/Tif_inference_external_curated.sh` | Curated external inference |
| `inference/Tif_inference_external_aerial_hungary.sh` | Hungary aerial samples |
| `inference/Tif_inference_external_aerial_hungary_curated.sh` | Curated Hungary aerial samples |

#### 3.4 Results Analysis

| File | Description |
|------|-------------|
| `inference/Confusion_matrices.ipynb` | Confusion matrix generation and visualization |

---

## Peer Review Update (May–June 2025)

The `review_update/` folder contains additional notebooks that were developed during the peer review process to address reviewer comments and provide supplementary analyses:

- **`annot_init_filtering_refinement_plots.ipynb`** — Visualization and analysis of the filtering refinement process for annotation initialization
- **`domain_shift_plots.ipynb`** — UMAP visualizations and analysis of domain shift across different pollen datasets
- **`annot_init_correction_yolos_summary_test_cleanliness.ipynb`** — Summary and cleanliness checks for the YOLOS-based annotation correction test dataset

> **Note:** Data paths in these notebooks use placeholders (`*specify_ssd_path*`, `*specify_hdd_path*`) that should be replaced with your local storage paths.

---

## Citation

If you use this code or find our work helpful, please cite:

```
Biricz, A., et al. (2025). Efficient and scalable training set generation for automated pollen monitoring with Hirst-type samplers. Scientific Reports. https://doi.org/10.1038/s41598-025-31646-2
```

---

## Acknowledgments

This project builds upon the following open-source projects and pretrained models:

- **[OWL-ViT](https://huggingface.co/google/owlvit-base-patch32)** — Google's open-world vision transformer for one-shot object detection (Apache 2.0 License)
- **[DINOv2](https://github.com/facebookresearch/dinov2)** — Meta AI's self-supervised vision transformer backbone (Apache 2.0 License)
- **[UNI](https://huggingface.co/MahmoodLab/UNI)** — Universal self-supervised representation learning for pathology, from Mahmood Lab (Non-commercial use)
- **[timm](https://github.com/huggingface/pytorch-image-models)** — PyTorch Image Models library (Apache 2.0 License)
- **[Hugging Face Transformers](https://github.com/huggingface/transformers)** — State-of-the-art machine learning library (Apache 2.0 License)
- **[PyTorch](https://pytorch.org/)** and **[torchvision](https://github.com/pytorch/vision)** — Deep learning framework (BSD License)

We thank all the developers and contributors of these projects.

---

## License

This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.
