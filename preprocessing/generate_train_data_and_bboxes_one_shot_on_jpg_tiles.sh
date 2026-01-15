#!/bin/bash
# Copyright 2025 András Biricz. Licensed under the Apache License, Version 2.0.

# Global settings

## Define the array of sizes to inspect
sizes=(518 672 896 1036 1120 1344 1554)

ssd_project_home=*SPECIFY_VARIABLE*

# Process

## First separate test sets - done 

### Hungarian data
for i in "${sizes[@]}"
do
python generate_train_data_and_bboxes_one_shot_on_jpg_tiles.py  \
    --data_parent_path  ${ssd_project_home}/patching_hungary/ \
    --current_slide_name Ambrosia-Iva_reference_10l_1m_Ambrosia_edf_x-${i}_y-${i} \
    --query_image_path  query_images/Ambrosia-Iva_reference_10l_1m_Ambrosia_edf.png \
    --output_folder  ${ssd_project_home}/one_shot_annotations_hungary/Ambrosia-Iva_reference_10l_1m_Ambrosia_edf_x-${i}_y-${i}/ \
    --device cuda:0 --confidence 0.9 --pollen_name ambrosia_artemisifolia &
done

#wait # Wait for all background processes to finish

for i in "${sizes[@]}"
do
python generate_train_data_and_bboxes_one_shot_on_jpg_tiles.py  \
    --data_parent_path  ${ssd_project_home}/patching_hungary/ \
    --current_slide_name Ambrosia-Iva_reference_10l_1m_Iva_edf_x-${i}_y-${i} \
    --query_image_path  query_images/Ambrosia-Iva_reference_10l_1m_Iva_edf.png \
    --output_folder  ${ssd_project_home}/one_shot_annotations_hungary/Ambrosia-Iva_reference_10l_1m_Iva_edf_x-${i}_y-${i}/  \
    --device 'cuda:1' --confidence 0.9 --pollen_name iva_xanthiifolia & 
done

wait # Wait for all background processes to finish                                                                                                                              


## ADD processing for test region to evaluate and give an estimate to dataset cleanliness
### Hungarian data
for i in "${sizes[@]}"
do
python generate_train_data_and_bboxes_one_shot_on_jpg_tiles.py  \
    --data_parent_path  ${ssd_project_home}/patching_hungary_test_dataset_cleanliness/ \
    --current_slide_name Ambrosia-Iva_reference_10l_1m_Ambrosia_edf_x-${i}_y-${i} \
    --query_image_path  query_images/Ambrosia-Iva_reference_10l_1m_Ambrosia_edf.png \
    --output_folder  ${ssd_project_home}/one_shot_annotations_hungary_test_dataset_cleanliness/Ambrosia-Iva_reference_10l_1m_Ambrosia_edf_x-${i}_y-${i}/ \
    --device cuda:0 --confidence 0.9 --pollen_name ambrosia_artemisifolia &
done

#wait # Wait for all background processes to finish

for i in "${sizes[@]}"
do
python generate_train_data_and_bboxes_one_shot_on_jpg_tiles.py  \
    --data_parent_path  ${ssd_project_home}/patching_hungary_test_dataset_cleanliness/ \
    --current_slide_name Ambrosia-Iva_reference_10l_1m_Iva_edf_x-${i}_y-${i} \
    --query_image_path  query_images/Ambrosia-Iva_reference_10l_1m_Iva_edf.png \
    --output_folder  ${ssd_project_home}/one_shot_annotations_hungary_test_dataset_cleanliness/Ambrosia-Iva_reference_10l_1m_Iva_edf_x-${i}_y-${i}/  \
    --device 'cuda:1' --confidence 0.9 --pollen_name iva_xanthiifolia & 
done

wait


## Swedish

for i in "${sizes[@]}"
do
python generate_train_data_and_bboxes_one_shot_on_jpg_tiles.py \
    --data_parent_path  ${ssd_project_home}/patching_sweden/ \
    --current_slide_name Alnus_glutinosa_01a_26_layers_40x_ZS028_Al_real40x_x-${i}_y-${i} \
    --query_image_path  query_images/Alnus_glutinosa_01a_26_layers_40x_ZS028_Al_real40x.png \
    --output_folder  ${ssd_project_home}/one_shot_annotations_sweden/Alnus_glutinosa_01a_26_layers_40x_ZS028_Al_real40x_x-${i}_y-${i}/ \
    --device 'cuda:1' --confidence 0.9    --pollen_name alnus_glu_inc & 
done

for i in "${sizes[@]}"
do
python generate_train_data_and_bboxes_one_shot_on_jpg_tiles.py \
    --data_parent_path  ${ssd_project_home}/patching_sweden/ \
    --current_slide_name Betula_sp_01_40x_ZS013_Be_real40x_x-${i}_y-${i} \
    --query_image_path  query_images/Betula_sp_01_40x_ZS013_Be_real40x.png \
    --output_folder  ${ssd_project_home}/one_shot_annotations_sweden/Betula_sp_01_40x_ZS013_Be_real40x_x-${i}_y-${i}/ \
    --device 'cuda:1' --confidence 0.5  --pollen_name  betula_pendula & 
done

wait  

for i in "${sizes[@]}"
do
python generate_train_data_and_bboxes_one_shot_on_jpg_tiles.py  \
    --data_parent_path  ${ssd_project_home}/patching_sweden/ \
    --current_slide_name Corylus_sp_01_40x_ZS013_Co_real40x_x-${i}_y-${i} \
    --query_image_path  query_images/Corylus_sp_01_40x_ZS013_Co_real40x.png \
    --output_folder  ${ssd_project_home}/one_shot_annotations_sweden/Corylus_sp_01_40x_ZS013_Co_real40x_x-${i}_y-${i}/  \
    --device 'cuda:1' --confidence 0.99  --pollen_name  corylus_avellana &
done

for i in "${sizes[@]}"
do
python generate_train_data_and_bboxes_one_shot_on_jpg_tiles.py  \
    --data_parent_path  ${ssd_project_home}/patching_sweden/ \
    --current_slide_name Quercus_robur_Fagaceae_14_layers_40x_check_quality_ZS017_5_mm_circle_real40x_x-${i}_y-${i} \
    --query_image_path  query_images/Quercus_robur_Fagaceae_14_layers_40x_check_quality_ZS017_5_mm_circle_real40x.png \
    --output_folder  ${ssd_project_home}/one_shot_annotations_sweden/Quercus_robur_Fagaceae_14_layers_40x_check_quality_ZS017_5_mm_circle_real40x_x-${i}_y-${i}/ \
    --device 'cuda:1' --confidence 0.98  --pollen_name quercus_robur &
done

wait

for i in "${sizes[@]}"
do
python generate_train_data_and_bboxes_one_shot_on_jpg_tiles.py  \
    --data_parent_path  ${ssd_project_home}/patching_sweden/  \
    --current_slide_name Ulmus_glabra_12_layers_01_40x_ZS014_Ulmus_01_real40x_x-${i}_y-${i} \
    --query_image_path  query_images/Ulmus_glabra_12_layers_01_40x_ZS014_Ulmus_01_real40x.png  \
    --output_folder  ${ssd_project_home}/one_shot_annotations_sweden/Ulmus_glabra_12_layers_01_40x_ZS014_Ulmus_01_real40x_x-${i}_y-${i}/ \
    --device 'cuda:1' --confidence 0.99  --pollen_name  ulmus_glabra &
done

wait


## ADD processing for test region to evaluate and give an estimate to dataset cleanliness
## Swedish

for i in "${sizes[@]}"
do
python generate_train_data_and_bboxes_one_shot_on_jpg_tiles.py \
    --data_parent_path  ${ssd_project_home}/patching_sweden_test_dataset_cleanliness/ \
    --current_slide_name Alnus_glutinosa_01a_26_layers_40x_ZS028_Al_real40x_x-${i}_y-${i} \
    --query_image_path  query_images/Alnus_glutinosa_01a_26_layers_40x_ZS028_Al_real40x.png \
    --output_folder  ${ssd_project_home}/one_shot_annotations_sweden_test_dataset_cleanliness/Alnus_glutinosa_01a_26_layers_40x_ZS028_Al_real40x_x-${i}_y-${i}/ \
    --device 'cuda:1' --confidence 0.9    --pollen_name alnus_glu_inc & 
done

for i in "${sizes[@]}"
do
python generate_train_data_and_bboxes_one_shot_on_jpg_tiles.py \
    --data_parent_path  ${ssd_project_home}/patching_sweden_test_dataset_cleanliness/ \
    --current_slide_name Betula_sp_01_40x_ZS013_Be_real40x_x-${i}_y-${i} \
    --query_image_path  query_images/Betula_sp_01_40x_ZS013_Be_real40x.png \
    --output_folder  ${ssd_project_home}/one_shot_annotations_sweden_test_dataset_cleanliness/Betula_sp_01_40x_ZS013_Be_real40x_x-${i}_y-${i}/ \
    --device 'cuda:1' --confidence 0.5  --pollen_name  betula_pendula & 
done

wait  

for i in "${sizes[@]}"
do
python generate_train_data_and_bboxes_one_shot_on_jpg_tiles.py  \
    --data_parent_path  ${ssd_project_home}/patching_sweden_test_dataset_cleanliness/ \
    --current_slide_name Corylus_sp_01_40x_ZS013_Co_real40x_x-${i}_y-${i} \
    --query_image_path  query_images/Corylus_sp_01_40x_ZS013_Co_real40x.png \
    --output_folder  ${ssd_project_home}/one_shot_annotations_sweden_test_dataset_cleanliness/Corylus_sp_01_40x_ZS013_Co_real40x_x-${i}_y-${i}/  \
    --device 'cuda:1' --confidence 0.99  --pollen_name  corylus_avellana &
done

for i in "${sizes[@]}"
do
python generate_train_data_and_bboxes_one_shot_on_jpg_tiles.py  \
    --data_parent_path  ${ssd_project_home}/patching_sweden_test_dataset_cleanliness/ \
    --current_slide_name Quercus_robur_Fagaceae_14_layers_40x_check_quality_ZS017_5_mm_circle_real40x_x-${i}_y-${i} \
    --query_image_path  query_images/Quercus_robur_Fagaceae_14_layers_40x_check_quality_ZS017_5_mm_circle_real40x.png \
    --output_folder  ${ssd_project_home}/one_shot_annotations_sweden_test_dataset_cleanliness/Quercus_robur_Fagaceae_14_layers_40x_check_quality_ZS017_5_mm_circle_real40x_x-${i}_y-${i}/ \
    --device 'cuda:1' --confidence 0.98  --pollen_name quercus_robur &
done

wait

for i in "${sizes[@]}"
do
python generate_train_data_and_bboxes_one_shot_on_jpg_tiles.py  \
    --data_parent_path  ${ssd_project_home}/patching_sweden_test_dataset_cleanliness/  \
    --current_slide_name Ulmus_glabra_12_layers_01_40x_ZS014_Ulmus_01_real40x_x-${i}_y-${i} \
    --query_image_path  query_images/Ulmus_glabra_12_layers_01_40x_ZS014_Ulmus_01_real40x.png  \
    --output_folder  ${ssd_project_home}/one_shot_annotations_sweden_test_dataset_cleanliness/Ulmus_glabra_12_layers_01_40x_ZS014_Ulmus_01_real40x_x-${i}_y-${i}/ \
    --device 'cuda:1' --confidence 0.99  --pollen_name  ulmus_glabra &
done

wait




## DATASET V1 FROM SWEDEN

# Alnus incana (merged into alnus glutinosa)
for i in "${sizes[@]}"
do
python generate_train_data_and_bboxes_one_shot_on_jpg_tiles.py \
    --data_parent_path ${ssd_project_home}/patching_sweden/ \
    --current_slide_name Alnus_cf_incana_40x_11_steps_merged_reference_x-${i}_y-${i} \
    --query_image_path query_images/Alnus_incana_reference.png \
    --output_folder ${ssd_project_home}/one_shot_annotations_sweden/Alnus_cf_incana_40x_11_steps_merged_reference_x-${i}_y-${i}/ \
    --device 'cuda:0' \
    --confidence 0.9 \
    --pollen_name alnus_glu_inc & 
done


# Betula_cf_pendula_11_layers_40x
for i in "${sizes[@]}"
do
python generate_train_data_and_bboxes_one_shot_on_jpg_tiles.py \
    --data_parent_path ${ssd_project_home}/patching_sweden/ \
    --current_slide_name Betula_cf_pendula_11_layers_40x_merged_reference_x-${i}_y-${i} \
    --query_image_path query_images/Betula_pendula_reference.png \
    --output_folder ${ssd_project_home}/one_shot_annotations_sweden/Betula_cf_pendula_11_layers_40x_merged_reference_x-${i}_y-${i}/ \
    --device 'cuda:1' \
    --confidence 0.9 \
    --pollen_name betula_pendula & 
done

wait

# Betula_cf_pendula_40x_11_steps_slide
for i in "${sizes[@]}"
do
python generate_train_data_and_bboxes_one_shot_on_jpg_tiles.py \
    --data_parent_path ${ssd_project_home}/patching_sweden/ \
    --current_slide_name Betula_cf_pendula_40x_11_steps_merged_reference_x-${i}_y-${i} \
    --query_image_path query_images/Betula_pendula_reference.png \
    --output_folder ${ssd_project_home}/one_shot_annotations_sweden/Betula_cf_pendula_40x_11_steps_merged_reference_x-${i}_y-${i}/ \
    --device 'cuda:0' \
    --confidence 0.9 \
    --pollen_name betula_pendula & 
done

# Corylus avellana
for i in "${sizes[@]}"
do
python generate_train_data_and_bboxes_one_shot_on_jpg_tiles.py \
        --data_parent_path ${ssd_project_home}/patching_sweden/ \
        --current_slide_name Corylus_avellana_40x_11_steps_merged_reference_x-${i}_y-${i} \
        --query_image_path query_images/Corylus_avellana_reference.png \
        --output_folder ${ssd_project_home}/one_shot_annotations_sweden/Corylus_avellana_40x_11_steps_merged_reference_x-${i}_y-${i}/ \
        --device 'cuda:1' \
        --confidence 0.9 \
        --pollen_name corylus_avellana & 
done
wait



## Mediterranean
for i in "${sizes[@]}"
do
python generate_train_data_and_bboxes_one_shot_on_jpg_tiles.py  \
    --data_parent_path  ${ssd_project_home}/patching_mediterranean/ \
    --current_slide_name mediterranean_pollen_causarina_reference_x-${i}_y-${i}  \
    --query_image_path  query_images/mediterranean_pollen_causarina_reference.png \
    --output_folder  ${ssd_project_home}/one_shot_annotations_mediterranean/mediterranean_pollen_causarina_reference_x-${i}_y-${i}/ \
    --device 'cuda:0' --confidence 0.9  --pollen_name mediterranean_casuarina &
done

for i in "${sizes[@]}"
do
python generate_train_data_and_bboxes_one_shot_on_jpg_tiles.py  \
    --data_parent_path  ${ssd_project_home}/patching_mediterranean/  \
    --current_slide_name mediterranean_pollen_cheno_reference_x-${i}_y-${i}  \
    --query_image_path  query_images/mediterranean_pollen_cheno_reference.png  \
    --output_folder  ${ssd_project_home}/one_shot_annotations_mediterranean/mediterranean_pollen_cheno_reference_x-${i}_y-${i}/  \
    --device 'cuda:1' --confidence 0.9  --pollen_name  mediterranean_cheno & 
done

wait


for i in "${sizes[@]}"
do
python generate_train_data_and_bboxes_one_shot_on_jpg_tiles.py  \
    --data_parent_path  ${ssd_project_home}/patching_mediterranean/  \
    --current_slide_name mediterranean_pollen_olea_reference_x-${i}_y-${i}  \
    --query_image_path  query_images/mediterranean_pollen_olea_reference.png  \
    --output_folder  ${ssd_project_home}/one_shot_annotations_mediterranean/mediterranean_pollen_olea_reference_x-${i}_y-${i}/  \
    --device 'cuda:0' --confidence 0.9  --pollen_name  mediterranean_olea &
done

for i in "${sizes[@]}"
do
python generate_train_data_and_bboxes_one_shot_on_jpg_tiles.py  \
    --data_parent_path  ${ssd_project_home}/patching_mediterranean/  \
    --current_slide_name mediterranean_pollen_palmaceae_reference_x-${i}_y-${i}  \
    --query_image_path  query_images/mediterranean_pollen_palmaceae_reference.png  \
    --output_folder  ${ssd_project_home}/one_shot_annotations_mediterranean/mediterranean_pollen_palmaceae_reference_x-${i}_y-${i}/  \
    --device 'cuda:1' --confidence 0.5  --pollen_name  mediterranean_palmaceae & 
done

wait


for i in "${sizes[@]}"
do
python generate_train_data_and_bboxes_one_shot_on_jpg_tiles.py  \
    --data_parent_path  ${ssd_project_home}/patching_mediterranean/  \
    --current_slide_name mediterranean_pollen_rumex_reference_x-${i}_y-${i}  \
    --query_image_path  query_images/mediterranean_pollen_rumex_reference.png  \
    --output_folder  ${ssd_project_home}/one_shot_annotations_mediterranean/mediterranean_pollen_rumex_reference_x-${i}_y-${i}/  \
    --device 'cuda:1' --confidence 0.9  --pollen_name  mediterranean_rumex & 
done


## ADD processing for test region to evaluate and give an estimate to dataset cleanliness
## Mediterranean
for i in "${sizes[@]}"
do
python generate_train_data_and_bboxes_one_shot_on_jpg_tiles.py  \
    --data_parent_path  ${ssd_project_home}/patching_mediterranean_test_dataset_cleanliness/ \
    --current_slide_name mediterranean_pollen_causarina_reference_x-${i}_y-${i}  \
    --query_image_path  query_images/mediterranean_pollen_causarina_reference.png \
    --output_folder  ${ssd_project_home}/one_shot_annotations_mediterranean_test_dataset_cleanliness/mediterranean_pollen_causarina_reference_x-${i}_y-${i}/ \
    --device 'cuda:0' --confidence 0.9  --pollen_name mediterranean_casuarina &
done

for i in "${sizes[@]}"
do
python generate_train_data_and_bboxes_one_shot_on_jpg_tiles.py  \
    --data_parent_path  ${ssd_project_home}/patching_mediterranean_test_dataset_cleanliness/  \
    --current_slide_name mediterranean_pollen_cheno_reference_x-${i}_y-${i}  \
    --query_image_path  query_images/mediterranean_pollen_cheno_reference.png  \
    --output_folder  ${ssd_project_home}/one_shot_annotations_mediterranean_test_dataset_cleanliness/mediterranean_pollen_cheno_reference_x-${i}_y-${i}/  \
    --device 'cuda:1' --confidence 0.9  --pollen_name  mediterranean_cheno & 
done

wait


for i in "${sizes[@]}"
do
python generate_train_data_and_bboxes_one_shot_on_jpg_tiles.py  \
    --data_parent_path  ${ssd_project_home}/patching_mediterranean_test_dataset_cleanliness/  \
    --current_slide_name mediterranean_pollen_olea_reference_x-${i}_y-${i}  \
    --query_image_path  query_images/mediterranean_pollen_olea_reference.png  \
    --output_folder  ${ssd_project_home}/one_shot_annotations_mediterranean_test_dataset_cleanliness/mediterranean_pollen_olea_reference_x-${i}_y-${i}/  \
    --device 'cuda:0' --confidence 0.9  --pollen_name  mediterranean_olea &
done

for i in "${sizes[@]}"
do
python generate_train_data_and_bboxes_one_shot_on_jpg_tiles.py  \
    --data_parent_path  ${ssd_project_home}/patching_mediterranean_test_dataset_cleanliness/  \
    --current_slide_name mediterranean_pollen_palmaceae_reference_x-${i}_y-${i}  \
    --query_image_path  query_images/mediterranean_pollen_palmaceae_reference.png  \
    --output_folder  ${ssd_project_home}/one_shot_annotations_mediterranean_test_dataset_cleanliness/mediterranean_pollen_palmaceae_reference_x-${i}_y-${i}/  \
    --device 'cuda:1' --confidence 0.5  --pollen_name  mediterranean_palmaceae & 
done

wait


for i in "${sizes[@]}"
do
python generate_train_data_and_bboxes_one_shot_on_jpg_tiles.py  \
    --data_parent_path  ${ssd_project_home}/patching_mediterranean_test_dataset_cleanliness/  \
    --current_slide_name mediterranean_pollen_rumex_reference_x-${i}_y-${i}  \
    --query_image_path  query_images/mediterranean_pollen_rumex_reference.png  \
    --output_folder  ${ssd_project_home}/one_shot_annotations_mediterranean_test_dataset_cleanliness/mediterranean_pollen_rumex_reference_x-${i}_y-${i}/  \
    --device 'cuda:1' --confidence 0.9  --pollen_name  mediterranean_rumex & 
done