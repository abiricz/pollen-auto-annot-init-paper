#!/bin/bash
# Copyright 2025 András Biricz. Licensed under the Apache License, Version 2.0.

# Define the path prefix
PATH_PREFIX=*SPECIFY_PATH* # ssd project home path actually

# Define the list of GPUs
gpus=(0 1)  # Adjust based on the available GPUs

# Define the model numbers to iterate
model_nums=(0 1 2 3 4 5)  # Add or modify the model numbers as needed

# Number of GPUs
num_gpus=${#gpus[@]}

# Dataset-specific configurations
datasets=("sweden" "hungary")
declare -A stainnorm_ref_paths
stainnorm_ref_paths["sweden"]="../training/median_image_sweden_x-896_y-896.npy"
stainnorm_ref_paths["hungary"]="../training/median_image_hungary_x-896_y-896.npy"
declare -A test_json_paths
test_json_paths["sweden"]="${PATH_PREFIX}pollen/test_unified_pollen_auto_annot_init_paper/all_annotations.json"
test_json_paths["hungary"]="${PATH_PREFIX}pollen/test_unified_pollen_auto_annot_init_paper/all_annotations.json"
declare -A selected_img_ext_tests
selected_img_ext_tests["sweden"]='[1, 17, 18, 19, 20]' # betula-alnus mix, betula, corylus, quercus, ulmus ref samples
selected_img_ext_tests["hungary"]='[3, 6, 16]' # ambrosia-iva mix, ambrosia, ambrosia ref samples
declare -A num_classes
num_classes["sweden"]=5
num_classes["hungary"]=2

# General parameters
img_size=896
adjust_scale=2

# Log directory
LOG_DIR="${PATH_PREFIX}pollen/evaluate_backbone_classifier_evaluation_logs"
mkdir -p "${LOG_DIR}"  # Create the log directory if it doesn't exist

# Iterate over datasets
for dataset in "${datasets[@]}"; do
  # Get dataset-specific parameters
  stainnorm_ref_path=${stainnorm_ref_paths[${dataset}]}
  selected_img_ext_test=${selected_img_ext_tests[${dataset}]}
  num_class=${num_classes[${dataset}]}
  test_json_path=${test_json_paths[${dataset}]}

  # Iterate over model numbers
  for model_num in "${model_nums[@]}"; do
    # Select GPU in a round-robin fashion
    gpu_index=$((model_num % num_gpus))
    gpu=${gpus[$gpu_index]}

    # Define the log file name
    log_file="${LOG_DIR}/${dataset}_model_${model_num}.log"

    # Print the current configuration
    echo "Evaluating ${dataset} dataset | Model: ${model_num} | GPU: ${gpu} | Log: ${log_file}"

    # Run the evaluation script and log output
    python Evaluation_classifier.py \
      --project_root_dir "${PATH_PREFIX}pollen/" \
      --dataset_name ${dataset} \
      --img_x_size ${img_size} \
      --img_y_size ${img_size} \
      --cuda_num ${gpu} \
      --stainnorm_ref_img_path "${stainnorm_ref_path}" \
      --model_num ${model_num} \
      --adjust_scale ${adjust_scale} \
      --selected_img_ext_test "${selected_img_ext_test}" \
      --num_classes ${num_class} \
      --test_json_path "${test_json_path}" \
      > "${log_file}" 2>&1 &

    # Wait for GPU processes to complete if needed
    if (( (model_num + 1) % num_gpus == 0 )); then
      wait
    fi
  done
done

# Final wait to ensure all processes are complete
wait

echo "Evaluation completed. Logs are stored in: ${LOG_DIR}"