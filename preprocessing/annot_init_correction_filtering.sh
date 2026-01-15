#!/bin/bash
# Copyright 2025 András Biricz. Licensed under the Apache License, Version 2.0.

# Global settings

## Define the array of sizes to inspect
sizes=(518 672 896 1036 1120 1344 1554)

ssd_project_home=*SPECIFY_VARIABLE*

# Process

## Hungarian data
for i in "${sizes[@]}"
do
python annot_init_correction_filtering.py  \
    --input_coco_json_path  ${ssd_project_home}/one_shot_annotations_coco/Ambrosia-Iva_reference_10l_1m_Ambrosia_edf_x-${i}_y-${i}.json  \
    --output_coco_json_path   ${ssd_project_home}/one_shot_annotations_coco_cleaned/Ambrosia-Iva_reference_10l_1m_Ambrosia_edf_x-${i}_y-${i}.json  \
    --query_image_path   query_images/Ambrosia-Iva_reference_10l_1m_Ambrosia_edf.png   \
    --patching_dir  ${ssd_project_home}/patching_hungary/ &

python annot_init_correction_filtering.py  \
    --input_coco_json_path  ${ssd_project_home}/one_shot_annotations_coco/Ambrosia-Iva_reference_10l_1m_Iva_edf_x-${i}_y-${i}.json \
    --output_coco_json_path   ${ssd_project_home}/one_shot_annotations_coco_cleaned/Ambrosia-Iva_reference_10l_1m_Iva_edf_x-${i}_y-${i}.json  \
    --query_image_path   query_images/Ambrosia-Iva_reference_10l_1m_Iva_edf.png   \
    --patching_dir  ${ssd_project_home}/patching_hungary/ &

## ADD processing for test region to evaluate and give an estimate to dataset cleanliness
python annot_init_correction_filtering.py  \
    --input_coco_json_path  ${ssd_project_home}/one_shot_annotations_test_dataset_cleanliness_coco/Ambrosia-Iva_reference_10l_1m_Ambrosia_edf_x-${i}_y-${i}.json  \
    --output_coco_json_path   ${ssd_project_home}/one_shot_annotations_test_dataset_cleanliness_coco_cleaned/Ambrosia-Iva_reference_10l_1m_Ambrosia_edf_x-${i}_y-${i}.json  \
    --query_image_path   query_images/Ambrosia-Iva_reference_10l_1m_Ambrosia_edf.png   \
    --patching_dir  ${ssd_project_home}/patching_hungary_test_dataset_cleanliness/ &

python annot_init_correction_filtering.py  \
    --input_coco_json_path  ${ssd_project_home}/one_shot_annotations_test_dataset_cleanliness_coco/Ambrosia-Iva_reference_10l_1m_Iva_edf_x-${i}_y-${i}.json \
    --output_coco_json_path   ${ssd_project_home}/one_shot_annotations_test_dataset_cleanliness_coco_cleaned/Ambrosia-Iva_reference_10l_1m_Iva_edf_x-${i}_y-${i}.json  \
    --query_image_path   query_images/Ambrosia-Iva_reference_10l_1m_Iva_edf.png   \
    --patching_dir  ${ssd_project_home}/patching_hungary_test_dataset_cleanliness/ &
done

wait

## Swedish data
for i in "${sizes[@]}"
do
python annot_init_correction_filtering.py  \
    --patching_dir  ${ssd_project_home}/patching_sweden/  \
    --input_coco_json_path ${ssd_project_home}/one_shot_annotations_coco/Alnus_glutinosa_01a_26_layers_40x_ZS028_Al_real40x_x-${i}_y-${i}.json \
    --output_coco_json_path ${ssd_project_home}/one_shot_annotations_coco_cleaned/Alnus_glutinosa_01a_26_layers_40x_ZS028_Al_real40x_x-${i}_y-${i}.json \
    --query_image_path  query_images/Alnus_glutinosa_01a_26_layers_40x_ZS028_Al_real40x.png &

python annot_init_correction_filtering.py  \
    --patching_dir  ${ssd_project_home}/patching_sweden/  \
    --input_coco_json_path ${ssd_project_home}/one_shot_annotations_coco/Betula_sp_01_40x_ZS013_Be_real40x_x-${i}_y-${i}.json \
    --output_coco_json_path ${ssd_project_home}/one_shot_annotations_coco_cleaned/Betula_sp_01_40x_ZS013_Be_real40x_x-${i}_y-${i}.json \
    --query_image_path  query_images/Betula_sp_01_40x_ZS013_Be_real40x.png &

python annot_init_correction_filtering.py  \
    --patching_dir  ${ssd_project_home}/patching_sweden/  \
    --input_coco_json_path ${ssd_project_home}/one_shot_annotations_coco/Corylus_sp_01_40x_ZS013_Co_real40x_x-${i}_y-${i}.json \
    --output_coco_json_path ${ssd_project_home}/one_shot_annotations_coco_cleaned/Corylus_sp_01_40x_ZS013_Co_real40x_x-${i}_y-${i}.json \
    --query_image_path  query_images/Corylus_sp_01_40x_ZS013_Co_real40x.png &

python annot_init_correction_filtering.py  \
    --patching_dir  ${ssd_project_home}/patching_sweden/  \
    --input_coco_json_path ${ssd_project_home}/one_shot_annotations_coco/Quercus_robur_Fagaceae_14_layers_40x_check_quality_ZS017_5_mm_circle_real40x_x-${i}_y-${i}.json \
    --output_coco_json_path ${ssd_project_home}/one_shot_annotations_coco_cleaned/Quercus_robur_Fagaceae_14_layers_40x_check_quality_ZS017_5_mm_circle_real40x_x-${i}_y-${i}.json \
    --query_image_path  query_images/Quercus_robur_Fagaceae_14_layers_40x_check_quality_ZS017_5_mm_circle_real40x.png &

python annot_init_correction_filtering.py  \
    --patching_dir  ${ssd_project_home}/patching_sweden/  \
    --input_coco_json_path ${ssd_project_home}/one_shot_annotations_coco/Ulmus_glabra_12_layers_01_40x_ZS014_Ulmus_01_real40x_x-${i}_y-${i}.json \
    --output_coco_json_path ${ssd_project_home}/one_shot_annotations_coco_cleaned/Ulmus_glabra_12_layers_01_40x_ZS014_Ulmus_01_real40x_x-${i}_y-${i}.json \
    --query_image_path  query_images/Ulmus_glabra_12_layers_01_40x_ZS014_Ulmus_01_real40x.png &


## ADD processing for test region to evaluate and give an estimate to dataset cleanliness
python annot_init_correction_filtering.py  \
    --patching_dir  ${ssd_project_home}/patching_sweden_test_dataset_cleanliness/  \
    --input_coco_json_path ${ssd_project_home}/one_shot_annotations_test_dataset_cleanliness_coco/Alnus_glutinosa_01a_26_layers_40x_ZS028_Al_real40x_x-${i}_y-${i}.json \
    --output_coco_json_path ${ssd_project_home}/one_shot_annotations_test_dataset_cleanliness_coco_cleaned/Alnus_glutinosa_01a_26_layers_40x_ZS028_Al_real40x_x-${i}_y-${i}.json \
    --query_image_path  query_images/Alnus_glutinosa_01a_26_layers_40x_ZS028_Al_real40x.png &

python annot_init_correction_filtering.py  \
    --patching_dir  ${ssd_project_home}/patching_sweden_test_dataset_cleanliness/  \
    --input_coco_json_path ${ssd_project_home}/one_shot_annotations_test_dataset_cleanliness_coco/Betula_sp_01_40x_ZS013_Be_real40x_x-${i}_y-${i}.json \
    --output_coco_json_path ${ssd_project_home}/one_shot_annotations_test_dataset_cleanliness_coco_cleaned/Betula_sp_01_40x_ZS013_Be_real40x_x-${i}_y-${i}.json \
    --query_image_path  query_images/Betula_sp_01_40x_ZS013_Be_real40x.png &

python annot_init_correction_filtering.py  \
    --patching_dir  ${ssd_project_home}/patching_sweden_test_dataset_cleanliness/  \
    --input_coco_json_path ${ssd_project_home}/one_shot_annotations_test_dataset_cleanliness_coco/Corylus_sp_01_40x_ZS013_Co_real40x_x-${i}_y-${i}.json \
    --output_coco_json_path ${ssd_project_home}/one_shot_annotations_test_dataset_cleanliness_coco_cleaned/Corylus_sp_01_40x_ZS013_Co_real40x_x-${i}_y-${i}.json \
    --query_image_path  query_images/Corylus_sp_01_40x_ZS013_Co_real40x.png &

python annot_init_correction_filtering.py  \
    --patching_dir  ${ssd_project_home}/patching_sweden_test_dataset_cleanliness/  \
    --input_coco_json_path ${ssd_project_home}/one_shot_annotations_test_dataset_cleanliness_coco/Quercus_robur_Fagaceae_14_layers_40x_check_quality_ZS017_5_mm_circle_real40x_x-${i}_y-${i}.json \
    --output_coco_json_path ${ssd_project_home}/one_shot_annotations_test_dataset_cleanliness_coco_cleaned/Quercus_robur_Fagaceae_14_layers_40x_check_quality_ZS017_5_mm_circle_real40x_x-${i}_y-${i}.json \
    --query_image_path  query_images/Quercus_robur_Fagaceae_14_layers_40x_check_quality_ZS017_5_mm_circle_real40x.png &

python annot_init_correction_filtering.py  \
    --patching_dir  ${ssd_project_home}/patching_sweden_test_dataset_cleanliness/  \
    --input_coco_json_path ${ssd_project_home}/one_shot_annotations_test_dataset_cleanliness_coco/Ulmus_glabra_12_layers_01_40x_ZS014_Ulmus_01_real40x_x-${i}_y-${i}.json \
    --output_coco_json_path ${ssd_project_home}/one_shot_annotations_test_dataset_cleanliness_coco_cleaned/Ulmus_glabra_12_layers_01_40x_ZS014_Ulmus_01_real40x_x-${i}_y-${i}.json \
    --query_image_path  query_images/Ulmus_glabra_12_layers_01_40x_ZS014_Ulmus_01_real40x.png &

# REST
python annot_init_correction_filtering.py  \
    --patching_dir  ${ssd_project_home}/patching_sweden/  \
    --input_coco_json_path ${ssd_project_home}/one_shot_annotations_coco/Alnus_cf_incana_40x_11_steps_merged_reference_x-${i}_y-${i}.json \
    --output_coco_json_path ${ssd_project_home}/one_shot_annotations_coco_cleaned/Alnus_cf_incana_40x_11_steps_merged_reference_x-${i}_y-${i}.json \
    --query_image_path  query_images/Alnus_incana_reference.png &

python annot_init_correction_filtering.py  \
    --patching_dir  ${ssd_project_home}/patching_sweden/  \
    --input_coco_json_path ${ssd_project_home}/one_shot_annotations_coco/Betula_cf_pendula_11_layers_40x_merged_reference_x-${i}_y-${i}.json \
    --output_coco_json_path ${ssd_project_home}/one_shot_annotations_coco_cleaned/Betula_cf_pendula_11_layers_40x_merged_reference_x-${i}_y-${i}.json \
    --query_image_path  query_images/Betula_pendula_reference.png &

python annot_init_correction_filtering.py  \
    --patching_dir  ${ssd_project_home}/patching_sweden/  \
    --input_coco_json_path ${ssd_project_home}/one_shot_annotations_coco/Betula_cf_pendula_40x_11_steps_merged_reference_x-${i}_y-${i}.json \
    --output_coco_json_path ${ssd_project_home}/one_shot_annotations_coco_cleaned/Betula_cf_pendula_40x_11_steps_merged_reference_x-${i}_y-${i}.json \
    --query_image_path  query_images/Betula_pendula_reference.png &

python annot_init_correction_filtering.py  \
    --patching_dir  ${ssd_project_home}/patching_sweden/  \
    --input_coco_json_path ${ssd_project_home}/one_shot_annotations_coco/Corylus_avellana_40x_11_steps_merged_reference_x-${i}_y-${i}.json \
    --output_coco_json_path ${ssd_project_home}/one_shot_annotations_coco_cleaned/Corylus_avellana_40x_11_steps_merged_reference_x-${i}_y-${i}.json \
    --query_image_path  query_images/Corylus_avellana_reference.png &
done


wait

## Mediterranean data
for i in "${sizes[@]}"
do
python annot_init_correction_filtering.py  \
    --patching_dir  ${ssd_project_home}/patching_mediterranean/  \
    --input_coco_json_path ${ssd_project_home}/one_shot_annotations_coco/mediterranean_pollen_causarina_reference_x-${i}_y-${i}.json  \
    --output_coco_json_path ${ssd_project_home}/one_shot_annotations_coco_cleaned/mediterranean_pollen_causarina_reference_x-${i}_y-${i}.json \
    --query_image_path  query_images/mediterranean_pollen_causarina_reference.png &  

python annot_init_correction_filtering.py  \
    --patching_dir  ${ssd_project_home}/patching_mediterranean/  \
    --input_coco_json_path ${ssd_project_home}/one_shot_annotations_coco/mediterranean_pollen_cheno_reference_x-${i}_y-${i}.json      \
    --output_coco_json_path ${ssd_project_home}/one_shot_annotations_coco_cleaned/mediterranean_pollen_cheno_reference_x-${i}_y-${i}.json \
    --query_image_path  query_images/mediterranean_pollen_cheno_reference.png &

python annot_init_correction_filtering.py  \
    --patching_dir  ${ssd_project_home}/patching_mediterranean/  \
    --input_coco_json_path ${ssd_project_home}/one_shot_annotations_coco/mediterranean_pollen_olea_reference_x-${i}_y-${i}.json       \
    --output_coco_json_path ${ssd_project_home}/one_shot_annotations_coco_cleaned/mediterranean_pollen_olea_reference_x-${i}_y-${i}.json \
    --query_image_path  query_images/mediterranean_pollen_olea_reference.png & 

python annot_init_correction_filtering.py  \
    --patching_dir  ${ssd_project_home}/patching_mediterranean/  \
    --input_coco_json_path ${ssd_project_home}/one_shot_annotations_coco/mediterranean_pollen_palmaceae_reference_x-${i}_y-${i}.json  \
    --output_coco_json_path ${ssd_project_home}/one_shot_annotations_coco_cleaned/mediterranean_pollen_palmaceae_reference_x-${i}_y-${i}.json \
    --query_image_path  query_images/mediterranean_pollen_palmaceae_reference.png & 

python annot_init_correction_filtering.py  \
    --patching_dir  ${ssd_project_home}/patching_mediterranean/  \
    --input_coco_json_path ${ssd_project_home}/one_shot_annotations_coco/mediterranean_pollen_rumex_reference_x-${i}_y-${i}.json      \
    --output_coco_json_path ${ssd_project_home}/one_shot_annotations_coco_cleaned/mediterranean_pollen_rumex_reference_x-${i}_y-${i}.json \
    --query_image_path  query_images/mediterranean_pollen_rumex_reference.png & 


## ADD processing for test region to evaluate and give an estimate to dataset cleanliness
python annot_init_correction_filtering.py  \
    --patching_dir  ${ssd_project_home}/patching_mediterranean_test_dataset_cleanliness/  \
    --input_coco_json_path ${ssd_project_home}/one_shot_annotations_test_dataset_cleanliness_coco/mediterranean_pollen_causarina_reference_x-${i}_y-${i}.json  \
    --output_coco_json_path ${ssd_project_home}/one_shot_annotations_test_dataset_cleanliness_coco_cleaned/mediterranean_pollen_causarina_reference_x-${i}_y-${i}.json \
    --query_image_path  query_images/mediterranean_pollen_causarina_reference.png &  

python annot_init_correction_filtering.py  \
    --patching_dir  ${ssd_project_home}/patching_mediterranean_test_dataset_cleanliness/  \
    --input_coco_json_path ${ssd_project_home}/one_shot_annotations_test_dataset_cleanliness_coco/mediterranean_pollen_cheno_reference_x-${i}_y-${i}.json      \
    --output_coco_json_path ${ssd_project_home}/one_shot_annotations_test_dataset_cleanliness_coco_cleaned/mediterranean_pollen_cheno_reference_x-${i}_y-${i}.json \
    --query_image_path  query_images/mediterranean_pollen_cheno_reference.png &

python annot_init_correction_filtering.py  \
    --patching_dir  ${ssd_project_home}/patching_mediterranean_test_dataset_cleanliness/  \
    --input_coco_json_path ${ssd_project_home}/one_shot_annotations_test_dataset_cleanliness_coco/mediterranean_pollen_olea_reference_x-${i}_y-${i}.json       \
    --output_coco_json_path ${ssd_project_home}/one_shot_annotations_test_dataset_cleanliness_coco_cleaned/mediterranean_pollen_olea_reference_x-${i}_y-${i}.json \
    --query_image_path  query_images/mediterranean_pollen_olea_reference.png & 

python annot_init_correction_filtering.py  \
    --patching_dir  ${ssd_project_home}/patching_mediterranean_test_dataset_cleanliness/  \
    --input_coco_json_path ${ssd_project_home}/one_shot_annotations_test_dataset_cleanliness_coco/mediterranean_pollen_palmaceae_reference_x-${i}_y-${i}.json  \
    --output_coco_json_path ${ssd_project_home}/one_shot_annotations_test_dataset_cleanliness_coco_cleaned/mediterranean_pollen_palmaceae_reference_x-${i}_y-${i}.json \
    --query_image_path  query_images/mediterranean_pollen_palmaceae_reference.png & 

python annot_init_correction_filtering.py  \
    --patching_dir  ${ssd_project_home}/patching_mediterranean_test_dataset_cleanliness/  \
    --input_coco_json_path ${ssd_project_home}/one_shot_annotations_test_dataset_cleanliness_coco/mediterranean_pollen_rumex_reference_x-${i}_y-${i}.json      \
    --output_coco_json_path ${ssd_project_home}/one_shot_annotations_test_dataset_cleanliness_coco_cleaned/mediterranean_pollen_rumex_reference_x-${i}_y-${i}.json \
    --query_image_path  query_images/mediterranean_pollen_rumex_reference.png & 
done