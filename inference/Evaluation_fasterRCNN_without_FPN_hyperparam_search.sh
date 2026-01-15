#!/bin/bash
# Copyright 2025 András Biricz. Licensed under the Apache License, Version 2.0.

# Define the path prefix
PATH_PREFIX=*SPECIFY_PATH* # ssd project home path actually

# Define the list of GPUs
gpus=(0 1)  # Adjust based on available GPUs
num_gpus=${#gpus[@]}
gpu_index=0  # Initialize GPU index for round-robin selection

# Define hyperparameter settings
settings=("lr1e-4_anchor128" "lr1e-4_anchor192" "lr1e-4_anchor256"
          "lr2e-4_anchor128" "lr2e-4_anchor192" "lr2e-4_anchor256"
          "lr5e-4_anchor128" "lr5e-4_anchor192" "lr5e-4_anchor256"
          "lr5e-5_anchor128" "lr5e-5_anchor192" "lr5e-5_anchor256")

# Dataset-specific configurations
datasets=("sweden" "hungary")
declare -A stainnorm_ref_paths
stainnorm_ref_paths["sweden"]="../training/median_image_sweden_x-896_y-896.npy"
stainnorm_ref_paths["hungary"]="../training/median_image_hungary_x-896_y-896.npy"

declare -A num_classes
num_classes["sweden"]=6
num_classes["hungary"]=3

# General parameters
img_size=518
output_channels=384
model_num=1
score_threshold=0.9

# Log directory
LOG_DIR="${PATH_PREFIX}pollen/evaluate_fasterrcnn_hyperparam_search_logs"
mkdir -p "${LOG_DIR}"  # Ensure log directory exists

# Iterate over datasets
for dataset in "${datasets[@]}"; do
  stainnorm_ref_path=${stainnorm_ref_paths[${dataset}]}
  num_class=${num_classes[${dataset}]}

  # Iterate over hyperparameter settings
  for setting in "${settings[@]}"; do
    # Assign GPU in a **round-robin** fashion
    gpu=${gpus[$gpu_index]}
    gpu_index=$(( (gpu_index + 1) % num_gpus ))  # Move to next GPU in round-robin

    # Define the log file name
    log_file="${LOG_DIR}/${dataset}_setting_${setting}.log"

    # Print the current configuration
    echo "Evaluating ${dataset} dataset | Setting: ${setting} | GPU: ${gpu} | Log: ${log_file}"

    # Run the evaluation script and log output
    python Evaluation_fasterRCNN_without_FPN.py \
      --project_root_dir "${PATH_PREFIX}pollen/" \
      --dataset_name ${dataset} \
      --img_x_size ${img_size} \
      --img_y_size ${img_size} \
      --cuda_num ${gpu} \
      --stainnorm_ref_img_path "${stainnorm_ref_path}" \
      --model_num ${model_num} \
      --output_channels ${output_channels} \
      --current_settings "${setting}" \
      > "${log_file}" 2>&1 &

    # Ensure only num_gpus jobs run in parallel
    if (( $(jobs -r | wc -l) >= num_gpus )); then
      wait
    fi
  done
done

# Final wait to ensure all processes are complete
wait

echo "FasterRCNN Hyperparameter Evaluation completed. Logs are stored in: ${LOG_DIR}"
