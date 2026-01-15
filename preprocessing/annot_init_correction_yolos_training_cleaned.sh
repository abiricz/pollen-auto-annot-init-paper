#!/bin/bash
# Copyright 2025 András Biricz. Licensed under the Apache License, Version 2.0.
# one-shot correcter training, global settings:

# Define the array of sizes to inspect
sizes=(518 672 896 1036 1120 1344 1554)

ssd_project_home=*SPECIFY_VARIABLE*

# Hungarian dataset
for i in "${sizes[@]}"
do
python annot_init_correction_yolos_training.py  \
    --patching_root_dir  ${ssd_project_home}/patching_hungary/   \
    --annot_coco_path  ${ssd_project_home}/one_shot_annotations_coco_cleaned/Ambrosia-Iva_reference_10l_1m_Ambrosia_edf_x-${i}_y-${i}.json  \
    --model_save_ckp_path   ${ssd_project_home}/one_shot_annotations_correcter_checkpoints/yolos_Ambrosia-Iva_reference_10l_1m_Ambrosia_edf_x-${i}_y-${i}.pt  \
    --num_labels 2  \
    --cuda_nums 0  \
    --num_epochs 25 &
done


for i in "${sizes[@]}"
do
python annot_init_correction_yolos_training.py  \
    --patching_root_dir  ${ssd_project_home}/patching_hungary/   \
    --annot_coco_path  ${ssd_project_home}/one_shot_annotations_coco_cleaned/Ambrosia-Iva_reference_10l_1m_Iva_edf_x-${i}_y-${i}.json  \
    --model_save_ckp_path   ${ssd_project_home}/one_shot_annotations_correcter_checkpoints/yolos_Ambrosia-Iva_reference_10l_1m_Iva_edf_x-${i}_y-${i}.pt  \
    --num_labels 2  \
    --cuda_nums 1  \
    --num_epochs 25 &
done

wait

# Swedish dataset 

for i in "${sizes[@]}"
do
python annot_init_correction_yolos_training.py  \
    --patching_root_dir  ${ssd_project_home}/patching_sweden/   \
    --annot_coco_path  ${ssd_project_home}/one_shot_annotations_coco_cleaned/Alnus_glutinosa_01a_26_layers_40x_ZS028_Al_real40x_x-${i}_y-${i}.json  \
    --model_save_ckp_path   ${ssd_project_home}/one_shot_annotations_correcter_checkpoints/yolos_Alnus_glutinosa_01a_26_layers_40x_ZS028_Al_real40x_x-${i}_y-${i}.pt  \
    --num_labels 5  --cuda_nums 0  --num_epochs 25 &
done

for i in "${sizes[@]}"
do
python annot_init_correction_yolos_training.py  \
    --patching_root_dir  ${ssd_project_home}/patching_sweden/   \
    --annot_coco_path  ${ssd_project_home}/one_shot_annotations_coco_cleaned/Betula_sp_01_40x_ZS013_Be_real40x_x-${i}_y-${i}.json  \
    --model_save_ckp_path   ${ssd_project_home}/one_shot_annotations_correcter_checkpoints/yolos_Betula_sp_01_40x_ZS013_Be_real40x_x-${i}_y-${i}.pt  \
    --num_labels 5  --cuda_nums 1  --num_epochs 25 &
done

wait

for i in "${sizes[@]}"
do
python annot_init_correction_yolos_training.py  \
    --patching_root_dir  ${ssd_project_home}/patching_sweden/   \
    --annot_coco_path  ${ssd_project_home}/one_shot_annotations_coco_cleaned/Corylus_sp_01_40x_ZS013_Co_real40x_x-${i}_y-${i}.json  \
    --model_save_ckp_path   ${ssd_project_home}/one_shot_annotations_correcter_checkpoints/yolos_Corylus_sp_01_40x_ZS013_Co_real40x_x-${i}_y-${i}.pt  \
    --num_labels 5  --cuda_nums 0  --num_epochs 25 &
done

for i in "${sizes[@]}"
do
python annot_init_correction_yolos_training.py  \
    --patching_root_dir  ${ssd_project_home}/patching_sweden/   \
    --annot_coco_path  ${ssd_project_home}/one_shot_annotations_coco_cleaned/Quercus_robur_Fagaceae_14_layers_40x_check_quality_ZS017_5_mm_circle_real40x_x-${i}_y-${i}.json  \
    --model_save_ckp_path   ${ssd_project_home}/one_shot_annotations_correcter_checkpoints/yolos_Quercus_robur_Fagaceae_14_layers_40x_check_quality_ZS017_5_mm_circle_real40x_x-${i}_y-${i}.pt  \
    --num_labels 5  --cuda_nums 1  --num_epochs 25 &
done

wait

for i in "${sizes[@]}"
do
python annot_init_correction_yolos_training.py  \
    --patching_root_dir  ${ssd_project_home}/patching_sweden/   \
    --annot_coco_path  ${ssd_project_home}/one_shot_annotations_coco_cleaned/Ulmus_glabra_12_layers_01_40x_ZS014_Ulmus_01_real40x_x-${i}_y-${i}.json  \
    --model_save_ckp_path   ${ssd_project_home}/one_shot_annotations_correcter_checkpoints/yolos_Ulmus_glabra_12_layers_01_40x_ZS014_Ulmus_01_real40x_x-${i}_y-${i}.pt  \
    --num_labels 5  --cuda_nums 0  --num_epochs 25 &
done

wait

for i in "${sizes[@]}"
do
python annot_init_correction_yolos_training.py  \
    --patching_root_dir  ${ssd_project_home}/patching_sweden/   \
    --annot_coco_path  ${ssd_project_home}/one_shot_annotations_coco_cleaned/Alnus_cf_incana_40x_11_steps_merged_reference_x-${i}_y-${i}.json  \
    --model_save_ckp_path   ${ssd_project_home}/one_shot_annotations_correcter_checkpoints/yolos_Alnus_cf_incana_40x_11_steps_merged_reference_x-${i}_y-${i}.pt  \
    --num_labels 5  --cuda_nums 0  --num_epochs 25 &
done

for i in "${sizes[@]}"
do
python annot_init_correction_yolos_training.py  \
    --patching_root_dir  ${ssd_project_home}/patching_sweden/   \
    --annot_coco_path  ${ssd_project_home}/one_shot_annotations_coco_cleaned/Betula_cf_pendula_11_layers_40x_merged_reference_x-${i}_y-${i}.json  \
    --model_save_ckp_path   ${ssd_project_home}/one_shot_annotations_correcter_checkpoints/yolos_Betula_cf_pendula_11_layers_40x_merged_reference_x-${i}_y-${i}.pt  \
    --num_labels 5  --cuda_nums 1  --num_epochs 25 &
done

wait

for i in "${sizes[@]}"
do
python annot_init_correction_yolos_training.py  \
    --patching_root_dir  ${ssd_project_home}/patching_sweden/   \
    --annot_coco_path  ${ssd_project_home}/one_shot_annotations_coco_cleaned/Betula_cf_pendula_40x_11_steps_merged_reference_x-${i}_y-${i}.json  \
    --model_save_ckp_path   ${ssd_project_home}/one_shot_annotations_correcter_checkpoints/yolos_Betula_cf_pendula_40x_11_steps_merged_reference_x-${i}_y-${i}.pt  \
    --num_labels 5  --cuda_nums 0  --num_epochs 25 &
done

for i in "${sizes[@]}"
do
python annot_init_correction_yolos_training.py  \
    --patching_root_dir  ${ssd_project_home}/patching_sweden/   \
    --annot_coco_path  ${ssd_project_home}/one_shot_annotations_coco_cleaned/Corylus_avellana_40x_11_steps_merged_reference_x-${i}_y-${i}.json  \
    --model_save_ckp_path   ${ssd_project_home}/one_shot_annotations_correcter_checkpoints/yolos_Corylus_avellana_40x_11_steps_merged_reference_x-${i}_y-${i}.pt  \
    --num_labels 5  --cuda_nums 1  --num_epochs 25 &
done

wait


# Mediterranean dataset
for i in "${sizes[@]}"
do
python annot_init_correction_yolos_training.py  \
    --patching_root_dir  ${ssd_project_home}/patching_mediterranean/   \
    --annot_coco_path  ${ssd_project_home}/one_shot_annotations_coco_cleaned/mediterranean_pollen_causarina_reference_x-${i}_y-${i}.json  \
    --model_save_ckp_path   ${ssd_project_home}/one_shot_annotations_correcter_checkpoints/yolos_mediterranean_pollen_causarina_reference_x-${i}_y-${i}.pt  \
    --num_labels 5  --cuda_nums 0  --num_epochs 25 &
done

for i in "${sizes[@]}"
do
python annot_init_correction_yolos_training.py  \
    --patching_root_dir  ${ssd_project_home}/patching_mediterranean/   \
    --annot_coco_path  ${ssd_project_home}/one_shot_annotations_coco_cleaned/mediterranean_pollen_cheno_reference_x-${i}_y-${i}.json  \
    --model_save_ckp_path   ${ssd_project_home}/one_shot_annotations_correcter_checkpoints/yolos_mediterranean_pollen_cheno_reference_x-${i}_y-${i}.pt  \
    --num_labels 5  --cuda_nums 1  --num_epochs 25 &
done

wait

for i in "${sizes[@]}"
do
python annot_init_correction_yolos_training.py  \
    --patching_root_dir  ${ssd_project_home}/patching_mediterranean/   \
    --annot_coco_path  ${ssd_project_home}/one_shot_annotations_coco_cleaned/mediterranean_pollen_olea_reference_x-${i}_y-${i}.json  \
    --model_save_ckp_path   ${ssd_project_home}/one_shot_annotations_correcter_checkpoints/yolos_mediterranean_pollen_olea_reference_x-${i}_y-${i}.pt  \
    --num_labels 5  --cuda_nums 0  --num_epochs 25 &
done

for i in "${sizes[@]}"
do
python annot_init_correction_yolos_training.py  \
    --patching_root_dir  ${ssd_project_home}/patching_mediterranean/   \
    --annot_coco_path  ${ssd_project_home}/one_shot_annotations_coco_cleaned/mediterranean_pollen_palmaceae_reference_x-${i}_y-${i}.json  \
    --model_save_ckp_path   ${ssd_project_home}/one_shot_annotations_correcter_checkpoints/yolos_mediterranean_pollen_palmaceae_reference_x-${i}_y-${i}.pt  \
    --num_labels 5  --cuda_nums 1  --num_epochs 25 &
done

wait

for i in "${sizes[@]}"
do
python annot_init_correction_yolos_training.py  \
    --patching_root_dir  ${ssd_project_home}/patching_mediterranean/   \
    --annot_coco_path  ${ssd_project_home}/one_shot_annotations_coco_cleaned/mediterranean_pollen_rumex_reference_x-${i}_y-${i}.json  \
    --model_save_ckp_path   ${ssd_project_home}/one_shot_annotations_correcter_checkpoints/yolos_mediterranean_pollen_rumex_reference_x-${i}_y-${i}.pt  \
    --num_labels 5  --cuda_nums 0  --num_epochs 25 &
done
