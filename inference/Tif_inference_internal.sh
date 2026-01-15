#!/bin/bash
# Copyright 2025 András Biricz. Licensed under the Apache License, Version 2.0.

# Define the path prefix
PATH_PREFIX=*SPECIFY_PATH* # ssd project home path actually
WSI_DATA_ROOT=*SPECIFY_PATH* # hdd project home path actually

# Define the list of GPUs
gpus=(1)  # Adjust based on available GPUs
num_gpus=${#gpus[@]}

# Define the model numbers with corresponding input image size and output dimensions
declare -A model_dims  
# Format: "input_image_size output_dim"   # choose which to process
#model_dims["0"]="896 1024"  # ViT Large UNI
#model_dims["1"]="518 384"   # ViT Small LVD
#model_dims["2"]="518 768"   # ViT Base LVD
#model_dims["3"]="518 1024"  # ViT Large LVD
model_dims["4"]="896 256"   # FasterRCNN with ResNet50

# Dataset-specific configurations
datasets=("sweden") # choose which to process
#datasets=("hungary")

declare -A stainnorm_ref_paths
stainnorm_ref_paths["sweden"]="../training/median_image_sweden_x-896_y-896.npy"
stainnorm_ref_paths["hungary"]="../training/median_image_hungary_x-896_y-896.npy"

declare -A num_classes
num_classes["sweden"]=6
num_classes["hungary"]=3

declare -A test_json_paths
test_json_paths["sweden"]="${PATH_PREFIX}pollen/test_unified_pollen_auto_annot_init_paper/all_annotations.json"
test_json_paths["hungary"]="${PATH_PREFIX}pollen/test_unified_pollen_auto_annot_init_paper/all_annotations.json"

# Define the test WSI paths, selected image extensions, region bounds, and scale adjustments
declare -A test_wsi_paths
test_wsi_paths["hungary"]="['data_hungary/v1/tif_input/Ambrosia-Iva_reference_10l_1m_Ambrosia_edf.tif',\
                            'data_hungary/v1/tif_input/Ambrosia-Iva_reference_10l_1m_Iva_edf.tif']"

test_wsi_paths["sweden"]="['data_sweden/v2/tif_input/Alnus_glutinosa_01a_26_layers_40x_ZS028_Al_real40x.tif',\
                           'data_sweden/v2/tif_input/Betula_sp_01_40x_ZS013_Be_real40x.tif',\
                           'data_sweden/v2/tif_input/Corylus_sp_01_40x_ZS013_Co_real40x.tif',\
                           'data_sweden/v2/tif_input/Quercus_robur_Fagaceae_14_layers_40x_check_quality_ZS017_5_mm_circle_real40x.tif',\
                           'data_sweden/v2/tif_input/Ulmus_glabra_12_layers_01_40x_ZS014_Ulmus_01_real40x.tif']"

declare -A selected_img_ext_tests
declare -A region_bounds
declare -A adjust_scale_list


# Hungary dataset configuration
selected_img_ext_tests["hungary"]="[4, 5]"
region_bounds["hungary"]="[(0, 0, 7500, 7500), (0, 0, 7500, 7500)]"
adjust_scale_list["hungary"]="[1, 1]"

# Sweden dataset configuration (adjust as needed)
selected_img_ext_tests["sweden"]="[2, 7, 8, 9, 10]"
region_bounds["sweden"]="[(0, 0, 7500, 7500), (0, 0, 7500, 7500), (0, 0, 7500, 7500), (0, 0, 15000, 15000), (0, 0, 15000, 15000)]"
adjust_scale_list["sweden"]="[1, 1, 1, 2, 2]"

# General parameters
score_threshold=0.5 # was 0.9 !! -> nms actually does the filtering and post processing considering scores as well !

# Log directory
LOG_DIR="${PATH_PREFIX}pollen/evaluate_object_detection_logs"
mkdir -p "${LOG_DIR}"  # Ensure log directory exists

# Iterate over datasets
for dataset in "${datasets[@]}"; do
  stainnorm_ref_path=${stainnorm_ref_paths[${dataset}]}
  num_class=${num_classes[${dataset}]}
  test_json_path=${test_json_paths[${dataset}]}
  test_wsi_path="${test_wsi_paths[${dataset}]}"
  selected_img_ext_test="${selected_img_ext_tests[${dataset}]}"
  region_bounds_list="${region_bounds[${dataset}]}"
  adjust_scale="${adjust_scale_list[${dataset}]}"

  # Iterate over model numbers
  for model_num in "${!model_dims[@]}"; do
    # Extract input image size and output channels
    IFS=' ' read -r img_size output_channels <<< "${model_dims[${model_num}]}"

    # Select GPU in a round-robin fashion
    gpu_index=$((model_num % num_gpus))
    gpu=${gpus[$gpu_index]}

    # Define the log file name
    log_file="${LOG_DIR}/${dataset}_model_${model_num}.log"

    # Print the current configuration
    echo "Evaluating ${dataset} dataset | Model: ${model_num} | GPU: ${gpu} | Input Size: ${img_size} | Output Dim: ${output_channels} | Log: ${log_file}"

    # Run the inference script and log output
    python Tif_inference.py \
      --project_root_dir "${PATH_PREFIX}pollen/"  \
      --wsi_data_root_dir "${WSI_DATA_ROOT}" \
      --test_json_path "${test_json_path}" \
      --test_wsi_path_list "${test_wsi_path}" \
      --selected_img_ext_test_list "${selected_img_ext_test}" \
      --region_bounds_list "${region_bounds_list}" \
      --adjust_scale_list "${adjust_scale}" \
      --dataset_name ${dataset} \
      --img_x_size ${img_size} \
      --img_y_size ${img_size} \
      --output_channels ${output_channels} \
      --stainnorm_ref_img_path "${stainnorm_ref_path}" \
      --score_threshold ${score_threshold} \
      --cuda_num ${gpu} \
      --num_classes ${num_class} \
      --model_num ${model_num} 
      #\
      #> "${log_file}" 2>&1 &

    # Wait for GPU processes to complete if needed
    #if (( (model_num + 1) % num_gpus == 0 )); then
    #  wait
    #fi
  done
done

echo "Object Detection Evaluation completed. Logs are stored in: ${LOG_DIR}"