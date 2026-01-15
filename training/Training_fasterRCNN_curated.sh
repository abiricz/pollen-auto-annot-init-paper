#!/bin/bash
# Copyright 2025 András Biricz. Licensed under the Apache License, Version 2.0.

# Define the path prefix
PATH_PREFIX=*SPECIFY_PATH* # ssd project home path actually

# Define the cross-validation fold numbers
cv_nums=(0 1 2 3 4)

# Define the GPUs available
gpus=(0 1)  # Adjust this list to your available GPUs

# Define the datasets
dataset1="sweden"
dataset2="hungary"

# General parameters
num_epochs=50  # 50 epochs for all models
save_intermediate_ckps=10  # Save checkpoint frequency

# Define the models with their specific parameters
declare -A models
#models["vit_large_uni"]="0 1024 896"  # vit large uni (img_size = 896)
#models["vit_small"]="1 384 518"  # vit small lvd (comment out to skip)
#models["vit_base"]="2 768 518"  # vit base lvd
#models["vit_large"]="3 1024 518"  # vit large lvd
models["pytorch_FasterRCNN_coco_pretrained"]="4 256 896"  # pytorch_FasterRCNN_coco_pretrained (img_size = 896)

# Number of GPUs
num_gpus=${#gpus[@]}

# Function to run training for a specific dataset
run_training() {
  local dataset=$1
  local stainnorm_ref_img_path="median_image_${dataset}_x-896_y-896.npy"
  local factor=$2

  for model_name in "${!models[@]}"; do
    read -r model_num output_channels img_size <<< "${models[$model_name]}"
    
    echo "Running ${model_name} on dataset ${dataset} with model_num=${model_num}, output_channels=${output_channels}, img_size=${img_size}"

    for i in "${cv_nums[@]}"; do
      gpu_index=$((i % num_gpus))
      gpu=${gpus[$gpu_index]}

      echo "Starting CV Fold ${i} for ${model_name} on GPU ${gpu}"
      echo "python Training_fasterRCNN_without_FPN_curated.py \
        --project_root_dir ${PATH_PREFIX} \
        --dataset_name ${dataset} \
        --img_x_size ${img_size} \
        --img_y_size ${img_size} \
        --cuda_num ${gpu} \
        --cv ${i} \
        --stainnorm_ref_img_path ${stainnorm_ref_img_path} \
        --factor ${factor} \
        --model_num ${model_num} \
        --output_channels ${output_channels} \
        --num_epochs ${num_epochs} \
        --save_intermediate_ckps ${save_intermediate_ckps}"

      python Training_fasterRCNN_without_FPN_curated.py \
        --project_root_dir ${PATH_PREFIX} \
        --dataset_name ${dataset} \
        --img_x_size ${img_size} \
        --img_y_size ${img_size} \
        --cuda_num ${gpu} \
        --cv ${i} \
        --stainnorm_ref_img_path ${stainnorm_ref_img_path} \
        --factor ${factor} \
        --model_num ${model_num} \
        --output_channels ${output_channels} \
        --num_epochs ${num_epochs} \
        --save_intermediate_ckps ${save_intermediate_ckps} &
      
      if (( (i + 1) % num_gpus == 0 )); then
        wait
      fi
    done

    wait
    echo "Completed training for ${model_name} on dataset ${dataset}"
  done
}

# Run training for the first dataset
run_training "${dataset1}" 0.7

# Run training for the second dataset
run_training "${dataset2}" 0.15
