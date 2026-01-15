#!/bin/bash
# Copyright 2025 András Biricz. Licensed under the Apache License, Version 2.0.

# Global settings

## Define the array of sizes to inspect
sizes=(518 672 896 1036 1120 1344 1554)

ssd_project_home=*SPECIFY_VARIABLE*

# Group all one-shot annotations into one coco json to train a corrector network

# Hungarian dataset
for i in "${sizes[@]}"
do
python convert_annotation_data_to_coco_format.py \
    --input_data_directory ${ssd_project_home}/one_shot_annotations_hungary/Ambrosia-Iva_reference_10l_1m_Ambrosia_edf_x-${i}_y-${i}/ \
    --output_data_directory ${ssd_project_home}/one_shot_annotations_coco/  \
    --dataset hungarian & 

python convert_annotation_data_to_coco_format.py \
    --input_data_directory ${ssd_project_home}/one_shot_annotations_hungary/Ambrosia-Iva_reference_10l_1m_Iva_edf_x-${i}_y-${i}/  \
    --output_data_directory ${ssd_project_home}/one_shot_annotations_coco/  \
    --dataset hungarian &
done

wait

## ADD processing for test region to evaluate and give an estimate to dataset cleanliness
# Hungarian dataset
for i in "${sizes[@]}"
do
python convert_annotation_data_to_coco_format.py \
    --input_data_directory ${ssd_project_home}/one_shot_annotations_hungary_test_dataset_cleanliness/Ambrosia-Iva_reference_10l_1m_Ambrosia_edf_x-${i}_y-${i}/ \
    --output_data_directory ${ssd_project_home}/one_shot_annotations_test_dataset_cleanliness_coco/  \
    --dataset hungarian & 

python convert_annotation_data_to_coco_format.py \
    --input_data_directory ${ssd_project_home}/one_shot_annotations_hungary_test_dataset_cleanliness/Ambrosia-Iva_reference_10l_1m_Iva_edf_x-${i}_y-${i}/  \
    --output_data_directory ${ssd_project_home}/one_shot_annotations_test_dataset_cleanliness_coco/  \
    --dataset hungarian &
done


wait


# Swedish dataset
for i in "${sizes[@]}"
do
## DATASET V2
python convert_annotation_data_to_coco_format.py \
    --input_data_directory ${ssd_project_home}/one_shot_annotations_sweden/Alnus_glutinosa_01a_26_layers_40x_ZS028_Al_real40x_x-${i}_y-${i}/  \
    --output_data_directory ${ssd_project_home}/one_shot_annotations_coco/  \
    --dataset swedish &

python convert_annotation_data_to_coco_format.py \
    --input_data_directory ${ssd_project_home}/one_shot_annotations_sweden/Betula_sp_01_40x_ZS013_Be_real40x_x-${i}_y-${i}/    \
    --output_data_directory ${ssd_project_home}/one_shot_annotations_coco/  \
    --dataset swedish &

python convert_annotation_data_to_coco_format.py \
    --input_data_directory ${ssd_project_home}/one_shot_annotations_sweden/Corylus_sp_01_40x_ZS013_Co_real40x_x-${i}_y-${i}/  \
    --output_data_directory ${ssd_project_home}/one_shot_annotations_coco/  \
    --dataset swedish &

python convert_annotation_data_to_coco_format.py \
    --input_data_directory ${ssd_project_home}/one_shot_annotations_sweden/Quercus_robur_Fagaceae_14_layers_40x_check_quality_ZS017_5_mm_circle_real40x_x-${i}_y-${i}/  \
    --output_data_directory ${ssd_project_home}/one_shot_annotations_coco/  \
    --dataset swedish &

python convert_annotation_data_to_coco_format.py \
    --input_data_directory ${ssd_project_home}/one_shot_annotations_sweden/Ulmus_glabra_12_layers_01_40x_ZS014_Ulmus_01_real40x_x-${i}_y-${i}/  \
    --output_data_directory ${ssd_project_home}/one_shot_annotations_coco/  \
    --dataset swedish &


## ADD processing for test region to evaluate and give an estimate to dataset cleanliness
python convert_annotation_data_to_coco_format.py \
    --input_data_directory ${ssd_project_home}/one_shot_annotations_sweden_test_dataset_cleanliness/Alnus_glutinosa_01a_26_layers_40x_ZS028_Al_real40x_x-${i}_y-${i}/  \
    --output_data_directory ${ssd_project_home}/one_shot_annotations_test_dataset_cleanliness_coco/  \
    --dataset swedish &

python convert_annotation_data_to_coco_format.py \
    --input_data_directory ${ssd_project_home}/one_shot_annotations_sweden_test_dataset_cleanliness/Betula_sp_01_40x_ZS013_Be_real40x_x-${i}_y-${i}/    \
    --output_data_directory ${ssd_project_home}/one_shot_annotations_test_dataset_cleanliness_coco/  \
    --dataset swedish &

python convert_annotation_data_to_coco_format.py \
    --input_data_directory ${ssd_project_home}/one_shot_annotations_sweden_test_dataset_cleanliness/Corylus_sp_01_40x_ZS013_Co_real40x_x-${i}_y-${i}/  \
    --output_data_directory ${ssd_project_home}/one_shot_annotations_test_dataset_cleanliness_coco/  \
    --dataset swedish &

python convert_annotation_data_to_coco_format.py \
    --input_data_directory ${ssd_project_home}/one_shot_annotations_sweden_test_dataset_cleanliness/Quercus_robur_Fagaceae_14_layers_40x_check_quality_ZS017_5_mm_circle_real40x_x-${i}_y-${i}/  \
    --output_data_directory ${ssd_project_home}/one_shot_annotations_test_dataset_cleanliness_coco/  \
    --dataset swedish &

python convert_annotation_data_to_coco_format.py \
    --input_data_directory ${ssd_project_home}/one_shot_annotations_sweden_test_dataset_cleanliness/Ulmus_glabra_12_layers_01_40x_ZS014_Ulmus_01_real40x_x-${i}_y-${i}/  \
    --output_data_directory ${ssd_project_home}/one_shot_annotations_test_dataset_cleanliness_coco/  \
    --dataset swedish &



## DATASET V1 - these are all with new edf algorithm
python convert_annotation_data_to_coco_format.py \
    --input_data_directory ${ssd_project_home}/one_shot_annotations_sweden/Alnus_cf_incana_40x_11_steps_merged_reference_x-${i}_y-${i}/  \
    --output_data_directory ${ssd_project_home}/one_shot_annotations_coco/  \
    --dataset swedish &

python convert_annotation_data_to_coco_format.py \
    --input_data_directory ${ssd_project_home}/one_shot_annotations_sweden/Betula_cf_pendula_11_layers_40x_merged_reference_x-${i}_y-${i}/  \
    --output_data_directory ${ssd_project_home}/one_shot_annotations_coco/  \
    --dataset swedish &

python convert_annotation_data_to_coco_format.py \
    --input_data_directory ${ssd_project_home}/one_shot_annotations_sweden/Betula_cf_pendula_40x_11_steps_merged_reference_x-${i}_y-${i}/  \
    --output_data_directory ${ssd_project_home}/one_shot_annotations_coco/  \
    --dataset swedish &

python convert_annotation_data_to_coco_format.py \
    --input_data_directory ${ssd_project_home}/one_shot_annotations_sweden/Corylus_avellana_40x_11_steps_merged_reference_x-${i}_y-${i}/  \
    --output_data_directory ${ssd_project_home}/one_shot_annotations_coco/  \
    --dataset swedish &
done

wait

# Mediterranean dataset
for i in "${sizes[@]}"
do
python convert_annotation_data_to_coco_format.py \
    --input_data_directory ${ssd_project_home}/one_shot_annotations_mediterranean/mediterranean_pollen_causarina_reference_x-${i}_y-${i}/  \
    --output_data_directory ${ssd_project_home}/one_shot_annotations_coco/  \
    --dataset mediterranean &
python convert_annotation_data_to_coco_format.py \
    --input_data_directory ${ssd_project_home}/one_shot_annotations_mediterranean/mediterranean_pollen_cheno_reference_x-${i}_y-${i}/  \
    --output_data_directory ${ssd_project_home}/one_shot_annotations_coco/  \
    --dataset mediterranean &
python convert_annotation_data_to_coco_format.py \
    --input_data_directory ${ssd_project_home}/one_shot_annotations_mediterranean/mediterranean_pollen_olea_reference_x-${i}_y-${i}/  \
    --output_data_directory ${ssd_project_home}/one_shot_annotations_coco/  \
    --dataset mediterranean &
python convert_annotation_data_to_coco_format.py \
    --input_data_directory ${ssd_project_home}/one_shot_annotations_mediterranean/mediterranean_pollen_palmaceae_reference_x-${i}_y-${i}/  \
    --output_data_directory ${ssd_project_home}/one_shot_annotations_coco/  \
    --dataset mediterranean &
python convert_annotation_data_to_coco_format.py \
    --input_data_directory ${ssd_project_home}/one_shot_annotations_mediterranean/mediterranean_pollen_rumex_reference_x-${i}_y-${i}/  \
    --output_data_directory ${ssd_project_home}/one_shot_annotations_coco/  \
    --dataset mediterranean &

## ADD processing for test region to evaluate and give an estimate to dataset cleanliness
python convert_annotation_data_to_coco_format.py \
    --input_data_directory ${ssd_project_home}/one_shot_annotations_mediterranean_test_dataset_cleanliness/mediterranean_pollen_causarina_reference_x-${i}_y-${i}/  \
    --output_data_directory ${ssd_project_home}/one_shot_annotations_test_dataset_cleanliness_coco/  \
    --dataset mediterranean &
python convert_annotation_data_to_coco_format.py \
    --input_data_directory ${ssd_project_home}/one_shot_annotations_mediterranean_test_dataset_cleanliness/mediterranean_pollen_cheno_reference_x-${i}_y-${i}/  \
    --output_data_directory ${ssd_project_home}/one_shot_annotations_test_dataset_cleanliness_coco/  \
    --dataset mediterranean &
python convert_annotation_data_to_coco_format.py \
    --input_data_directory ${ssd_project_home}/one_shot_annotations_mediterranean_test_dataset_cleanliness/mediterranean_pollen_olea_reference_x-${i}_y-${i}/  \
    --output_data_directory ${ssd_project_home}/one_shot_annotations_test_dataset_cleanliness_coco/  \
    --dataset mediterranean &
python convert_annotation_data_to_coco_format.py \
    --input_data_directory ${ssd_project_home}/one_shot_annotations_mediterranean_test_dataset_cleanliness/mediterranean_pollen_palmaceae_reference_x-${i}_y-${i}/  \
    --output_data_directory ${ssd_project_home}/one_shot_annotations_test_dataset_cleanliness_coco/  \
    --dataset mediterranean &
python convert_annotation_data_to_coco_format.py \
    --input_data_directory ${ssd_project_home}/one_shot_annotations_mediterranean_test_dataset_cleanliness/mediterranean_pollen_rumex_reference_x-${i}_y-${i}/  \
    --output_data_directory ${ssd_project_home}/one_shot_annotations_test_dataset_cleanliness_coco/  \
    --dataset mediterranean &
done
