#!/bin/bash
# Copyright 2025 András Biricz. Licensed under the Apache License, Version 2.0.
# one-shot correcter predictions, global settings:

# Define the array of sizes to inspect
sizes=(518 672 896 1036 1120 1344 1554)

ssd_project_home=*SPECIFY_VARIABLE*


# Hungarian dataset
for i in "${sizes[@]}"
do
python annot_init_correction_yolos_prediction.py  \
    --patching_root_dir  ${ssd_project_home}/patching_hungary/  \
    --query_image_path  query_images/Ambrosia-Iva_reference_10l_1m_Ambrosia_edf.png \
    --model_load_ckp_path   ${ssd_project_home}/one_shot_annotations_correcter_checkpoints/yolos_Ambrosia-Iva_reference_10l_1m_Ambrosia_edf_x-${i}_y-${i}.pt  \
    --output_folder  ${ssd_project_home}/corrected_annotations_hungary/Ambrosia-Iva_reference_10l_1m_Ambrosia_edf_x-${i}_y-${i}/  \
    --num_labels 2  --cuda_nums 0  --confidence 0.8 --pollen_name  ambrosia_artemisifolia &
done

for i in "${sizes[@]}"
do
python annot_init_correction_yolos_prediction.py  \
    --patching_root_dir  ${ssd_project_home}/patching_hungary/  \
    --query_image_path  query_images/Ambrosia-Iva_reference_10l_1m_Iva_edf.png \
    --model_load_ckp_path   ${ssd_project_home}/one_shot_annotations_correcter_checkpoints/yolos_Ambrosia-Iva_reference_10l_1m_Iva_edf_x-${i}_y-${i}.pt  \
    --output_folder  ${ssd_project_home}/corrected_annotations_hungary/Ambrosia-Iva_reference_10l_1m_Iva_edf_x-${i}_y-${i}/  \
    --num_labels 2  --cuda_nums 0  --confidence 0.7 --pollen_name  iva_xanthiifolia &
done


## ADD processing for test region to evaluate and give an estimate to dataset cleanliness
# Hungarian dataset
for i in "${sizes[@]}"
do
python annot_init_correction_yolos_prediction.py  \
    --patching_root_dir  ${ssd_project_home}/patching_hungary_test_dataset_cleanliness/  \
    --query_image_path  query_images/Ambrosia-Iva_reference_10l_1m_Ambrosia_edf.png \
    --model_load_ckp_path   ${ssd_project_home}/one_shot_annotations_correcter_checkpoints/yolos_Ambrosia-Iva_reference_10l_1m_Ambrosia_edf_x-${i}_y-${i}.pt  \
    --output_folder  ${ssd_project_home}/corrected_annotations_hungary_test_dataset_cleanliness/Ambrosia-Iva_reference_10l_1m_Ambrosia_edf_x-${i}_y-${i}/  \
    --num_labels 2  --cuda_nums 0  --confidence 0.8 --pollen_name  ambrosia_artemisifolia &
done

for i in "${sizes[@]}"
do
python annot_init_correction_yolos_prediction.py  \
    --patching_root_dir  ${ssd_project_home}/patching_hungary_test_dataset_cleanliness/  \
    --query_image_path  query_images/Ambrosia-Iva_reference_10l_1m_Iva_edf.png \
    --model_load_ckp_path   ${ssd_project_home}/one_shot_annotations_correcter_checkpoints/yolos_Ambrosia-Iva_reference_10l_1m_Iva_edf_x-${i}_y-${i}.pt  \
    --output_folder  ${ssd_project_home}/corrected_annotations_hungary_test_dataset_cleanliness/Ambrosia-Iva_reference_10l_1m_Iva_edf_x-${i}_y-${i}/  \
    --num_labels 2  --cuda_nums 0  --confidence 0.7 --pollen_name  iva_xanthiifolia &
done



# Swedish dataset v1
for i in "${sizes[@]}"
do
python annot_init_correction_yolos_prediction.py  \
    --patching_root_dir  ${ssd_project_home}/patching_sweden/  \
    --query_image_path query_images/Alnus_incana_reference.png \
    --model_load_ckp_path   ${ssd_project_home}/one_shot_annotations_correcter_checkpoints/yolos_Alnus_cf_incana_40x_11_steps_merged_reference_x-${i}_y-${i}.pt  \
    --output_folder  ${ssd_project_home}/corrected_annotations_sweden/Alnus_cf_incana_40x_11_steps_merged_reference_x-${i}_y-${i}/  \
    --num_labels 5  --cuda_nums 0  --confidence 0.8 --pollen_name alnus_glu_inc &
done

for i in "${sizes[@]}"
do
python annot_init_correction_yolos_prediction.py  \
    --patching_root_dir  ${ssd_project_home}/patching_sweden/  \
    --query_image_path query_images/Betula_pendula_reference.png \
    --model_load_ckp_path   ${ssd_project_home}/one_shot_annotations_correcter_checkpoints/yolos_Betula_cf_pendula_11_layers_40x_merged_reference_x-${i}_y-${i}.pt  \
    --output_folder  ${ssd_project_home}/corrected_annotations_sweden/Betula_cf_pendula_11_layers_40x_merged_reference_x-${i}_y-${i}/  \
    --num_labels 5  --cuda_nums 1  --confidence 0.8 --pollen_name betula_pendula &
done

for i in "${sizes[@]}"
do
python annot_init_correction_yolos_prediction.py  \
    --patching_root_dir  ${ssd_project_home}/patching_sweden/  \
    --query_image_path query_images/Betula_pendula_reference.png \
    --model_load_ckp_path   ${ssd_project_home}/one_shot_annotations_correcter_checkpoints/yolos_Betula_cf_pendula_40x_11_steps_merged_reference_x-${i}_y-${i}.pt  \
    --output_folder  ${ssd_project_home}/corrected_annotations_sweden/Betula_cf_pendula_40x_11_steps_merged_reference_x-${i}_y-${i}/  \
    --num_labels 5  --cuda_nums 1  --confidence 0.8 --pollen_name betula_pendula &
done

for i in "${sizes[@]}"
do
python annot_init_correction_yolos_prediction.py  \
    --patching_root_dir  ${ssd_project_home}/patching_sweden/  \
    --query_image_path query_images/Corylus_avellana_reference.png \
    --model_load_ckp_path   ${ssd_project_home}/one_shot_annotations_correcter_checkpoints/yolos_Corylus_avellana_40x_11_steps_merged_reference_x-${i}_y-${i}.pt  \
    --output_folder  ${ssd_project_home}/corrected_annotations_sweden/Corylus_avellana_40x_11_steps_merged_reference_x-${i}_y-${i}/  \
    --num_labels 5  --cuda_nums 1  --confidence 0.8 --pollen_name corylus_avellana &
done

wait

# Swedish dataset v2
for i in "${sizes[@]}"
do
python annot_init_correction_yolos_prediction.py  \
    --patching_root_dir  ${ssd_project_home}/patching_sweden/  \
    --query_image_path  query_images/Alnus_glutinosa_01a_26_layers_40x_ZS028_Al_real40x.png \
    --model_load_ckp_path   ${ssd_project_home}/one_shot_annotations_correcter_checkpoints/yolos_Alnus_cf_incana_40x_11_steps_merged_reference_x-${i}_y-${i}.pt  \
    --output_folder  ${ssd_project_home}/corrected_annotations_sweden/Alnus_glutinosa_01a_26_layers_40x_ZS028_Al_real40x_x-${i}_y-${i}/  \
    --num_labels 5  --cuda_nums 0 --confidence 0.8  --pollen_name alnus_glu_inc &
done
## alnus glutinosa -> incana ckp is used !! --model_load_ckp_path   ${ssd_project_home}/one_shot_annotations_correcter_checkpoints/yolos_Alnus_glutinosa_01a_26_layers_40x_ZS028_Al_x-${i}_y-${i}.pt  \

for i in "${sizes[@]}"
do
python annot_init_correction_yolos_prediction.py  \
    --patching_root_dir  ${ssd_project_home}/patching_sweden/  \
    --query_image_path  query_images/Betula_sp_01_40x_ZS013_Be_real40x.png \
    --model_load_ckp_path   ${ssd_project_home}/one_shot_annotations_correcter_checkpoints/yolos_Betula_cf_pendula_11_layers_40x_merged_reference_x-${i}_y-${i}.pt  \
    --output_folder  ${ssd_project_home}/corrected_annotations_sweden/Betula_sp_01_40x_ZS013_Be_real40x_x-${i}_y-${i}/  \
    --num_labels 5  --cuda_nums 0  --confidence 0.8 --pollen_name betula_pendula &
done
# other ckp is used !! --model_load_ckp_path   ${ssd_project_home}/one_shot_annotations_correcter_checkpoints/yolos_Betula_sp_01_40x_ZS013_Be_x-${i}_y-${i}.pt  \

for i in "${sizes[@]}"
do
python annot_init_correction_yolos_prediction.py  \
    --patching_root_dir  ${ssd_project_home}/patching_sweden/  \
    --query_image_path  query_images/Corylus_sp_01_40x_ZS013_Co_real40x.png \
    --model_load_ckp_path   ${ssd_project_home}/one_shot_annotations_correcter_checkpoints/yolos_Corylus_avellana_40x_11_steps_merged_reference_x-${i}_y-${i}.pt \
    --output_folder  ${ssd_project_home}/corrected_annotations_sweden/Corylus_sp_01_40x_ZS013_Co_real40x_x-${i}_y-${i}/  \
    --num_labels 5  --cuda_nums 0  --confidence 0.8 --pollen_name corylus_avellana &
done
# other ckp is used !! --model_load_ckp_path   ${ssd_project_home}/one_shot_annotations_correcter_checkpoints/yolos_Corylus_sp_01_40x_ZS013_Co_x-${i}_y-${i}.pt  \

for i in "${sizes[@]}"
do
python annot_init_correction_yolos_prediction.py  \
    --patching_root_dir  ${ssd_project_home}/patching_sweden/  \
    --query_image_path  query_images/Quercus_robur_Fagaceae_14_layers_40x_check_quality_ZS017_5_mm_circle_real40x.png \
    --model_load_ckp_path   ${ssd_project_home}/one_shot_annotations_correcter_checkpoints/yolos_Quercus_robur_Fagaceae_14_layers_40x_check_quality_ZS017_5_mm_circle_real40x_x-${i}_y-${i}.pt  \
    --output_folder  ${ssd_project_home}/corrected_annotations_sweden/Quercus_robur_Fagaceae_14_layers_40x_check_quality_ZS017_5_mm_circle_real40x_x-${i}_y-${i}/  \
    --num_labels 5  --cuda_nums 1  --confidence 0.5 --pollen_name quercus_robur &
done

for i in "${sizes[@]}"
do
python annot_init_correction_yolos_prediction.py  \
    --patching_root_dir  ${ssd_project_home}/patching_sweden/  \
    --query_image_path  query_images/Ulmus_glabra_12_layers_01_40x_ZS014_Ulmus_01_real40x.png  \
    --model_load_ckp_path   ${ssd_project_home}/one_shot_annotations_correcter_checkpoints/yolos_Ulmus_glabra_12_layers_01_40x_ZS014_Ulmus_01_real40x_x-${i}_y-${i}.pt  \
    --output_folder  ${ssd_project_home}/corrected_annotations_sweden/Ulmus_glabra_12_layers_01_40x_ZS014_Ulmus_01_real40x_x-${i}_y-${i}/  \
    --num_labels 5  --cuda_nums 1  --confidence 0.5 --pollen_name ulmus_glabra &
done

wait

## ADD processing for test region to evaluate and give an estimate to dataset cleanliness
# Swedish dataset v2
for i in "${sizes[@]}"
do
python annot_init_correction_yolos_prediction.py  \
    --patching_root_dir  ${ssd_project_home}/patching_sweden_test_dataset_cleanliness/  \
    --query_image_path  query_images/Alnus_glutinosa_01a_26_layers_40x_ZS028_Al_real40x.png \
    --model_load_ckp_path   ${ssd_project_home}/one_shot_annotations_correcter_checkpoints/yolos_Alnus_cf_incana_40x_11_steps_merged_reference_x-${i}_y-${i}.pt  \
    --output_folder  ${ssd_project_home}/corrected_annotations_sweden_test_dataset_cleanliness/Alnus_glutinosa_01a_26_layers_40x_ZS028_Al_real40x_x-${i}_y-${i}/  \
    --num_labels 5  --cuda_nums 0 --confidence 0.8  --pollen_name alnus_glu_inc &
done
## alnus glutinosa -> incana ckp is used !! --model_load_ckp_path   ${ssd_project_home}/one_shot_annotations_correcter_checkpoints/yolos_Alnus_glutinosa_01a_26_layers_40x_ZS028_Al_x-${i}_y-${i}.pt  \

for i in "${sizes[@]}"
do
python annot_init_correction_yolos_prediction.py  \
    --patching_root_dir  ${ssd_project_home}/patching_sweden_test_dataset_cleanliness/  \
    --query_image_path  query_images/Betula_sp_01_40x_ZS013_Be_real40x.png \
    --model_load_ckp_path   ${ssd_project_home}/one_shot_annotations_correcter_checkpoints/yolos_Betula_cf_pendula_11_layers_40x_merged_reference_x-${i}_y-${i}.pt  \
    --output_folder  ${ssd_project_home}/corrected_annotations_sweden_test_dataset_cleanliness/Betula_sp_01_40x_ZS013_Be_real40x_x-${i}_y-${i}/  \
    --num_labels 5  --cuda_nums 0  --confidence 0.8 --pollen_name betula_pendula &
done
# other ckp is used !! --model_load_ckp_path   ${ssd_project_home}/one_shot_annotations_correcter_checkpoints/yolos_Betula_sp_01_40x_ZS013_Be_x-${i}_y-${i}.pt  \

for i in "${sizes[@]}"
do
python annot_init_correction_yolos_prediction.py  \
    --patching_root_dir  ${ssd_project_home}/patching_sweden_test_dataset_cleanliness/  \
    --query_image_path  query_images/Corylus_sp_01_40x_ZS013_Co_real40x.png \
    --model_load_ckp_path   ${ssd_project_home}/one_shot_annotations_correcter_checkpoints/yolos_Corylus_avellana_40x_11_steps_merged_reference_x-${i}_y-${i}.pt \
    --output_folder  ${ssd_project_home}/corrected_annotations_sweden_test_dataset_cleanliness/Corylus_sp_01_40x_ZS013_Co_real40x_x-${i}_y-${i}/  \
    --num_labels 5  --cuda_nums 0  --confidence 0.8 --pollen_name corylus_avellana &
done
# other ckp is used !! --model_load_ckp_path   ${ssd_project_home}/one_shot_annotations_correcter_checkpoints/yolos_Corylus_sp_01_40x_ZS013_Co_x-${i}_y-${i}.pt  \

for i in "${sizes[@]}"
do
python annot_init_correction_yolos_prediction.py  \
    --patching_root_dir  ${ssd_project_home}/patching_sweden_test_dataset_cleanliness/  \
    --query_image_path  query_images/Quercus_robur_Fagaceae_14_layers_40x_check_quality_ZS017_5_mm_circle_real40x.png \
    --model_load_ckp_path   ${ssd_project_home}/one_shot_annotations_correcter_checkpoints/yolos_Quercus_robur_Fagaceae_14_layers_40x_check_quality_ZS017_5_mm_circle_real40x_x-${i}_y-${i}.pt  \
    --output_folder  ${ssd_project_home}/corrected_annotations_sweden_test_dataset_cleanliness/Quercus_robur_Fagaceae_14_layers_40x_check_quality_ZS017_5_mm_circle_real40x_x-${i}_y-${i}/  \
    --num_labels 5  --cuda_nums 1  --confidence 0.5 --pollen_name quercus_robur &
done

for i in "${sizes[@]}"
do
python annot_init_correction_yolos_prediction.py  \
    --patching_root_dir  ${ssd_project_home}/patching_sweden_test_dataset_cleanliness/  \
    --query_image_path  query_images/Ulmus_glabra_12_layers_01_40x_ZS014_Ulmus_01_real40x.png  \
    --model_load_ckp_path   ${ssd_project_home}/one_shot_annotations_correcter_checkpoints/yolos_Ulmus_glabra_12_layers_01_40x_ZS014_Ulmus_01_real40x_x-${i}_y-${i}.pt  \
    --output_folder  ${ssd_project_home}/corrected_annotations_sweden_test_dataset_cleanliness/Ulmus_glabra_12_layers_01_40x_ZS014_Ulmus_01_real40x_x-${i}_y-${i}/  \
    --num_labels 5  --cuda_nums 1  --confidence 0.5 --pollen_name ulmus_glabra &
done




# Mediterranean dataset
for i in "${sizes[@]}"
do
python annot_init_correction_yolos_prediction.py  \
    --patching_root_dir  ${ssd_project_home}/patching_mediterranean/  \
    --query_image_path  query_images/mediterranean_pollen_causarina_reference.png \
    --model_load_ckp_path   ${ssd_project_home}/one_shot_annotations_correcter_checkpoints/yolos_mediterranean_pollen_causarina_reference_x-${i}_y-${i}.pt  \
    --output_folder  ${ssd_project_home}/corrected_annotations_mediterranean/mediterranean_pollen_causarina_reference_x-${i}_y-${i}/  \
    --num_labels 5  --cuda_nums 0  --confidence 0.8 --pollen_name mediterranean_casuarina &
done

for i in "${sizes[@]}"
do
python annot_init_correction_yolos_prediction.py  \
    --patching_root_dir  ${ssd_project_home}/patching_mediterranean/  \
    --query_image_path  query_images/mediterranean_pollen_cheno_reference.png  \
    --model_load_ckp_path   ${ssd_project_home}/one_shot_annotations_correcter_checkpoints/yolos_mediterranean_pollen_cheno_reference_x-${i}_y-${i}.pt  \
    --output_folder  ${ssd_project_home}/corrected_annotations_mediterranean/mediterranean_pollen_cheno_reference_x-${i}_y-${i}/  \
    --num_labels 5  --cuda_nums 0  --confidence 0.8 --pollen_name mediterranean_cheno &
done

for i in "${sizes[@]}"
do
python annot_init_correction_yolos_prediction.py  \
    --patching_root_dir  ${ssd_project_home}/patching_mediterranean/  \
    --query_image_path  query_images/mediterranean_pollen_olea_reference.png  \
    --model_load_ckp_path   ${ssd_project_home}/one_shot_annotations_correcter_checkpoints/yolos_mediterranean_pollen_olea_reference_x-${i}_y-${i}.pt  \
    --output_folder  ${ssd_project_home}/corrected_annotations_mediterranean/mediterranean_pollen_olea_reference_x-${i}_y-${i}/  \
    --num_labels 5  --cuda_nums 0  --confidence 0.8 --pollen_name mediterranean_olea &
done

for i in "${sizes[@]}"
do
python annot_init_correction_yolos_prediction.py  \
    --patching_root_dir  ${ssd_project_home}/patching_mediterranean/  \
    --query_image_path  query_images/mediterranean_pollen_palmaceae_reference.png  \
    --model_load_ckp_path   ${ssd_project_home}/one_shot_annotations_correcter_checkpoints/yolos_mediterranean_pollen_palmaceae_reference_x-${i}_y-${i}.pt  \
    --output_folder  ${ssd_project_home}/corrected_annotations_mediterranean/mediterranean_pollen_palmaceae_reference_x-${i}_y-${i}/  \
    --num_labels 5  --cuda_nums 1  --confidence 0.8 --pollen_name mediterranean_palmaceae &
done

for i in "${sizes[@]}"
do
python annot_init_correction_yolos_prediction.py  \
    --patching_root_dir  ${ssd_project_home}/patching_mediterranean/  \
    --query_image_path  query_images/mediterranean_pollen_rumex_reference.png  \
    --model_load_ckp_path   ${ssd_project_home}/one_shot_annotations_correcter_checkpoints/yolos_mediterranean_pollen_rumex_reference_x-${i}_y-${i}.pt  \
    --output_folder  ${ssd_project_home}/corrected_annotations_mediterranean/mediterranean_pollen_rumex_reference_x-${i}_y-${i}/  \
    --num_labels 5  --cuda_nums 1  --confidence 0.25 --pollen_name mediterranean_rumex &
done


## ADD processing for test region to evaluate and give an estimate to dataset cleanliness
for i in "${sizes[@]}"
do
python annot_init_correction_yolos_prediction.py  \
    --patching_root_dir  ${ssd_project_home}/patching_mediterranean_test_dataset_cleanliness/  \
    --query_image_path  query_images/mediterranean_pollen_causarina_reference.png \
    --model_load_ckp_path   ${ssd_project_home}/one_shot_annotations_correcter_checkpoints/yolos_mediterranean_pollen_causarina_reference_x-${i}_y-${i}.pt  \
    --output_folder  ${ssd_project_home}/corrected_annotations_mediterranean_test_dataset_cleanliness/mediterranean_pollen_causarina_reference_x-${i}_y-${i}/  \
    --num_labels 5  --cuda_nums 0  --confidence 0.8 --pollen_name mediterranean_casuarina &
done

for i in "${sizes[@]}"
do
python annot_init_correction_yolos_prediction.py  \
    --patching_root_dir  ${ssd_project_home}/patching_mediterranean_test_dataset_cleanliness/  \
    --query_image_path  query_images/mediterranean_pollen_cheno_reference.png  \
    --model_load_ckp_path   ${ssd_project_home}/one_shot_annotations_correcter_checkpoints/yolos_mediterranean_pollen_cheno_reference_x-${i}_y-${i}.pt  \
    --output_folder  ${ssd_project_home}/corrected_annotations_mediterranean_test_dataset_cleanliness/mediterranean_pollen_cheno_reference_x-${i}_y-${i}/  \
    --num_labels 5  --cuda_nums 0  --confidence 0.8 --pollen_name mediterranean_cheno &
done

for i in "${sizes[@]}"
do
python annot_init_correction_yolos_prediction.py  \
    --patching_root_dir  ${ssd_project_home}/patching_mediterranean_test_dataset_cleanliness/  \
    --query_image_path  query_images/mediterranean_pollen_olea_reference.png  \
    --model_load_ckp_path   ${ssd_project_home}/one_shot_annotations_correcter_checkpoints/yolos_mediterranean_pollen_olea_reference_x-${i}_y-${i}.pt  \
    --output_folder  ${ssd_project_home}/corrected_annotations_mediterranean_test_dataset_cleanliness/mediterranean_pollen_olea_reference_x-${i}_y-${i}/  \
    --num_labels 5  --cuda_nums 0  --confidence 0.8 --pollen_name mediterranean_olea &
done

for i in "${sizes[@]}"
do
python annot_init_correction_yolos_prediction.py  \
    --patching_root_dir  ${ssd_project_home}/patching_mediterranean_test_dataset_cleanliness/  \
    --query_image_path  query_images/mediterranean_pollen_palmaceae_reference.png  \
    --model_load_ckp_path   ${ssd_project_home}/one_shot_annotations_correcter_checkpoints/yolos_mediterranean_pollen_palmaceae_reference_x-${i}_y-${i}.pt  \
    --output_folder  ${ssd_project_home}/corrected_annotations_mediterranean_test_dataset_cleanliness/mediterranean_pollen_palmaceae_reference_x-${i}_y-${i}/  \
    --num_labels 5  --cuda_nums 1  --confidence 0.8 --pollen_name mediterranean_palmaceae &
done

for i in "${sizes[@]}"
do
python annot_init_correction_yolos_prediction.py  \
    --patching_root_dir  ${ssd_project_home}/patching_mediterranean_test_dataset_cleanliness/  \
    --query_image_path  query_images/mediterranean_pollen_rumex_reference.png  \
    --model_load_ckp_path   ${ssd_project_home}/one_shot_annotations_correcter_checkpoints/yolos_mediterranean_pollen_rumex_reference_x-${i}_y-${i}.pt  \
    --output_folder  ${ssd_project_home}/corrected_annotations_mediterranean_test_dataset_cleanliness/mediterranean_pollen_rumex_reference_x-${i}_y-${i}/  \
    --num_labels 5  --cuda_nums 1  --confidence 0.25 --pollen_name mediterranean_rumex &
done
