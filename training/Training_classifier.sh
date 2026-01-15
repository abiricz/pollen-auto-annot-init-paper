#!/bin/bash
# Copyright 2025 András Biricz. Licensed under the Apache License, Version 2.0.

# Define the path prefix
PATH_PREFIX=*SPECIFY_PATH* # ssd project home path actually

# Define the cross-validation fold numbers
cv_nums_hungary=(0 1 2 3 4)
cv_nums_sweden=(0 1 2 3 4)

# Define the list of GPUs
gpus=(0 1)  # Adjust based on the available GPUs

# Define the model numbers and their corresponding parameters
declare -A model_params
model_params["0"]="50"  # ViT large uni (model_num=0, num_epochs=25)
#model_params["1"]="50"  # ViT small lvd (model_num=1, num_epochs=50)
#model_params["2"]="50"  # ViT base lvd (model_num=2, num_epochs=35)
#model_params["3"]="50"  # ViT large lvd (model_num=3, num_epochs=25)
#model_params["4"]="50"  # resnet50 dino (model_num=4, num_epochs=100)
#model_params["5"]="50"  # resnet50 coco (model_num=5, num_epochs=100)

# Number of GPUs
num_gpus=${#gpus[@]}

# Iterate over model numbers and cross-validation folds
for model_num in "${!model_params[@]}"; do
  # Extract number of epochs for the current model
  num_epochs=${model_params[${model_num}]}

  # Sweden dataset configuration
  for i in "${cv_nums_sweden[@]}"; do
    # Select GPU in a round-robin fashion
    gpu_index=$((i % num_gpus))
    gpu=${gpus[$gpu_index]}

    # Print the current setup
    echo "Running Sweden dataset | Fold: ${i} | Model: ${model_num} | GPU: ${gpu} | Epochs: ${num_epochs}"

    # Start the process and wait for it to complete before starting the next one on the same GPU
    (
      python Training_classifier.py \
        --project_root_dir "${PATH_PREFIX}pollen/" \
        --dataset_name "sweden" \
        --img_x_size 896 \
        --img_y_size 896 \
        --cuda_num ${gpu} \
        --cv ${i} \
        --stainnorm_ref_img_path "median_image_sweden_x-896_y-896.npy" \
        --model_num ${model_num} \
        --num_epochs ${num_epochs} \
        --save_intermediate_ckps 5 \
        --test_json_path "${PATH_PREFIX}pollen/test_unified_pollen_auto_annot_init_paper/all_annotations.json" \
        --adjust_scale 2 \
        --lr 5e-5 \
        --selected_img_ext_test 1 \
        --minority_class_ratio 1 \
        --num_classes 5
    ) &

    # Wait for the current GPU process to complete before moving to the next
    if (( (i + 1) % num_gpus == 0 )); then
      wait
    fi
  done

  # Hungary dataset configuration
  for i in "${cv_nums_hungary[@]}"; do
    # Select GPU in a round-robin fashion
    gpu_index=$((i % num_gpus))
    gpu=${gpus[$gpu_index]}

    # Print the current setup
    echo "Running Hungary dataset | Fold: ${i} | Model: ${model_num} | GPU: ${gpu} | Epochs: ${num_epochs}"

    # Start the process and wait for it to complete before starting the next one on the same GPU
    (
      python Training_classifier.py \
        --project_root_dir "${PATH_PREFIX}pollen/" \
        --dataset_name "hungary" \
        --img_x_size 896 \
        --img_y_size 896 \
        --cuda_num ${gpu} \
        --cv ${i} \
        --stainnorm_ref_img_path "median_image_hungary_x-896_y-896.npy" \
        --model_num ${model_num} \
        --num_epochs ${num_epochs} \
        --save_intermediate_ckps 5 \
        --test_json_path "${PATH_PREFIX}pollen/test_unified_pollen_auto_annot_init_paper/all_annotations.json" \
        --adjust_scale 2 \
        --lr 5e-5 \
        --selected_img_ext_test 16 \
        --minority_class_ratio 0.25 \
        --num_classes 2
    ) &

    # Wait for the current GPU process to complete before moving to the next
    if (( (i + 1) % num_gpus == 0 )); then
      wait
    fi
  done

  # Final wait to ensure all processes are completed
  wait
done