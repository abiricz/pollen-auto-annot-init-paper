# Efficient and scalable training set generation for automated pollen monitoring with Hirst-type samplers

This repository accompanies our study on scalable and automated pollen detection using Hirst-type samplers. We present a minimally supervised pipeline that leverages OWL-ViT for one-shot annotation initialization and a custom refinement process to generate high-quality training datasets with minimal human intervention. The models, based on ViT-enhanced Faster R-CNN architectures, were trained and validated across multi-regional datasets (Hungary, Sweden, France) and tested on real-world airborne pollen samples. Our approach demonstrates robust performance and highlights the potential of transformer-based models and automated dataset generation in ecological monitoring.


## Preprocessing


### Improving multi focal plane z-stacked image quality and compress to one extended layer:

`calculate_edf_from_layers_cwt.py`

### Create generic tif files:

`create_generic_tif_input.ipynb`

### Patching generic tif data and separate test regions:

`patching_generic_tif_input_test_sets.ipynb`

`patching_generic_tif_input.py`

`patching_generic_tif_input_with_test.sh`


### Annotation initialization through one-shot open-world object detector

`generate_train_data_and_bboxes_one_shot_on_jpg_tiles.py`

`generate_train_data_and_bboxes_one_shot_on_jpg_tiles.sh`


### Processing format into one coco json file

`convert_annotation_data_to_coco_format.py`

`convert_annotation_data_to_coco_format_owlvitoneshot.sh`

### Cleaning based on annotation images - outlier filtering

`annot_init_correction_filtering.py`

`annot_init_correction_filtering.sh`

### Training 

`annot_init_correction_yolos_training.ipynb`

`annot_init_correction_yolos_training.py`

`annot_init_correction_yolos_training_cleaned.sh`

### Prediction

`annot_init_correction_yolos_prediction.ipynb`

`annot_init_correction_yolos_prediction.py`

`annot_init_correction_yolos_prediction.sh`

### Processing format into one coco json file (number of generated annotations can be checked)

`convert_annotation_data_to_coco_format.py`

`convert_annotation_data_to_coco_format_yolos_correction.sh`


### Creation of hand-annotated test sets (using Label Studio)

`export LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true`
`export LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT=*specify_root_folder*`

`label-studio start --port XXXX`

### Splitting training examples into folds and exclude annotated test sets

Creating splits of patches:

`create_cv_splits.ipynb`

`create_cv_splits.py`

`create_cv_splits.sh`

Packing splitted patches json files into coco formatted concatenated files

`convert_annotation_data_to_coco_format_cv_splits.sh`


## Training of object detectors

Pre-calculate Macenko normalization factors based on training set and save as `.npy` files. These are added to the repository.

`macenko_and_checks_hungary.ipynb`

`macenko_and_checks_sweden.ipynb`

### Linear probing

`Training_classifier.py`

`Training_classifier.sh`

### Object detection

`Training_fasterRCNN_without_FPN.py`

`Training_fasterRCNN_without_FPN_curated.py`

`Training_fasterRCNN.sh`


## Evaluations

### Linear probing

`Evaluation_classifier.py`

`Evaluation_classifier.sh`

### Object detection

Evaluate hyperparameter search trainings:

`Evaluation_fasterRCNN_hyperparam_search.ipynb`

`Evaluation_fasterRCNN_without_FPN_hyperparam_search.sh`

Main inference script:

`Tif_inference.py`

All variants: 

`Tif_inference_internal.sh`

`Tif_inference_external.sh`

`Tif_inference_external_curated.sh`

`Tif_inference_external_aerial_hungary.sh`

`Tif_inference_external_aerial_hungary_curated.sh`

Confusion matrix generator: 

`Confusion_matrices.ipynb`


