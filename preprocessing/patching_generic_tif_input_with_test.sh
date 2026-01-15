#!/bin/bash
# Copyright 2025 András Biricz. Licensed under the Apache License, Version 2.0.

# Global settings

## Define the array of sizes to inspect
sizes=(518 672 896 1036 1120 1344 1554)

hdd_project_home=*SPECIFY_VARIABLE*
ssd_project_home=*SPECIFY_VARIABLE*

# Process

## First separate test sets

### Hungarian data
### ext test list: 
# Ambrosia_artemisifolia_Asteraceae_40x_14_layers_edf_testregion.png
# Ambrosia-Iva-keverve_reference_10l_1m_edf_testregion.png
for i in "${sizes[@]}"
do
#### Ambrosia - 40x
python patching_generic_tif_input.py \
    --input_slide_name ${hdd_project_home}/data_hungary/v1/tif_input/Ambrosia-Iva_reference_10l_1m_Ambrosia_edf.tif \
    --output_folder ${ssd_project_home}/patching_hungary_test/ \
    --maxnum_thread 4  --start_x 0 --stop_x 7500 --start_y 0 --stop_y 7500  --overlap_ratio 0.5 \
    --size_x ${i} --size_y ${i}

#### Iva - 40x
python patching_generic_tif_input.py \
    --input_slide_name ${hdd_project_home}/data_hungary/v1/tif_input/Ambrosia-Iva_reference_10l_1m_Iva_edf.tif  \
    --output_folder ${ssd_project_home}/patching_hungary_test/  \
    --maxnum_thread 4  --start_x 0 --stop_x 7500 --start_y 0 --stop_y 7500  --overlap_ratio 0.5 \
    --size_x ${i} --size_y ${i}

#### Hungarian test slide - Ambrosia Iva mix - 40x 
python patching_generic_tif_input.py \
    --input_slide_name ${hdd_project_home}/data_hungary/v1/tif_input/Ambrosia-Iva-keverve_reference_10l_1m_edf.tif \
    --output_folder ${ssd_project_home}/patching_hungary_test/  \
    --maxnum_thread 4  --start_x 0 --stop_x 7500 --start_y 0 --stop_y 7500  --overlap_ratio 0.5 \
    --size_x ${i} --size_y ${i}
done

## ADD patching for test region to evaluate and give an estimate to dataset cleanliness

for i in "${sizes[@]}"
do
#### Ambrosia - 40x
python patching_generic_tif_input.py \
    --input_slide_name ${hdd_project_home}/data_hungary/v1/tif_input/Ambrosia-Iva_reference_10l_1m_Ambrosia_edf.tif \
    --output_folder ${ssd_project_home}/patching_hungary_test_dataset_cleanliness/ \
    --maxnum_thread 4  --start_x 0 --stop_x 7500 --start_y 0 --stop_y 7500  --overlap_ratio 0.0 \
    --size_x ${i} --size_y ${i}

#### Iva - 40x
python patching_generic_tif_input.py \
    --input_slide_name ${hdd_project_home}/data_hungary/v1/tif_input/Ambrosia-Iva_reference_10l_1m_Iva_edf.tif  \
    --output_folder ${ssd_project_home}/patching_hungary_test_dataset_cleanliness/  \
    --maxnum_thread 4  --start_x 0 --stop_x 7500 --start_y 0 --stop_y 7500  --overlap_ratio 0.0 \
    --size_x ${i} --size_y ${i}

#### Hungarian test slide - Ambrosia Iva mix - 40x 
python patching_generic_tif_input.py \
    --input_slide_name ${hdd_project_home}/data_hungary/v1/tif_input/Ambrosia-Iva-keverve_reference_10l_1m_edf.tif \
    --output_folder ${ssd_project_home}/patching_hungary_test_dataset_cleanliness/  \
    --maxnum_thread 4  --start_x 0 --stop_x 7500 --start_y 0 --stop_y 7500  --overlap_ratio 0.0 \
    --size_x ${i} --size_y ${i}
done


### Swedish data
### ext test list: 
# A4_Blandprep2_Bet_Cor_Aln_40x_14_layers_edf_testregion.png
for i in "${sizes[@]}"
do
python patching_generic_tif_input.py \
    --input_slide_name ${hdd_project_home}/data_sweden/v2/tif_input/Alnus_glutinosa_01a_26_layers_40x_ZS028_Al_real40x.tif   \
    --output_folder ${ssd_project_home}/patching_sweden_test/  \
    --maxnum_thread 4  --start_x 0 --stop_x 7500 --start_y 0 --stop_y 7500  --overlap_ratio 0.5 \
    --size_x ${i} --size_y ${i}

python patching_generic_tif_input.py \
    --input_slide_name ${hdd_project_home}/data_sweden/v2/tif_input/Betula_sp_01_40x_ZS013_Be_real40x.tif \
    --output_folder ${ssd_project_home}/patching_sweden_test/  \
    --maxnum_thread 4  --start_x 0 --stop_x 7500 --start_y 0 --stop_y 7500  --overlap_ratio 0.5 \
    --size_x ${i} --size_y ${i}

python patching_generic_tif_input.py \
    --input_slide_name ${hdd_project_home}/data_sweden/v2/tif_input/Corylus_sp_01_40x_ZS013_Co_real40x.tif  \
    --output_folder ${ssd_project_home}/patching_sweden_test/  \
    --maxnum_thread 4  --start_x 0 --stop_x 7500 --start_y 0 --stop_y 7500  --overlap_ratio 0.5 \
    --size_x ${i} --size_y ${i}

python patching_generic_tif_input.py \
    --input_slide_name ${hdd_project_home}/data_sweden/v2/tif_input/Quercus_robur_Fagaceae_14_layers_40x_check_quality_ZS017_5_mm_circle_real40x.tif  \
    --output_folder ${ssd_project_home}/patching_sweden_test/  \
    --maxnum_thread 4  --start_x 0 --stop_x 15000 --start_y 0 --stop_y 15000  --overlap_ratio 0.5 \
    --size_x ${i} --size_y ${i}

python patching_generic_tif_input.py \
    --input_slide_name ${hdd_project_home}/data_sweden/v2/tif_input/Ulmus_glabra_12_layers_01_40x_ZS014_Ulmus_01_real40x.tif  \
    --output_folder ${ssd_project_home}/patching_sweden_test/  \
    --maxnum_thread 4  --start_x 0 --stop_x 15000 --start_y 0 --stop_y 15000  --overlap_ratio 0.5 \
    --size_x ${i} --size_y ${i}

python patching_generic_tif_input.py \
    --input_slide_name ${hdd_project_home}/data_sweden/v2/tif_input/A4_Blandprep2_Bet_Cor_Aln_40x_14_layers_edf_real40x.tif \
    --output_folder ${ssd_project_home}/patching_sweden_test/ \
    --maxnum_thread 4  --start_x 0 --stop_x 15000 --start_y 0 --stop_y 15000  --overlap_ratio 0.5 \
    --size_x ${i} --size_y ${i}

python patching_generic_tif_input.py \
    --input_slide_name ${hdd_project_home}/data_sweden/v2/tif_input/Ambrosia_artemisifolia_Asteraceae_40x_14_layers_edf_real40x.tif  \
    --output_folder ${ssd_project_home}/patching_sweden_test/  \
    --maxnum_thread 4  --start_x 0 --stop_x 15000 --start_y 0 --stop_y 15000  --overlap_ratio 0.5 \
    --size_x ${i} --size_y ${i}
done


## ADD patching for test region to evaluate and give an estimate to dataset cleanliness
for i in "${sizes[@]}"
do
python patching_generic_tif_input.py \
    --input_slide_name ${hdd_project_home}/data_sweden/v2/tif_input/Alnus_glutinosa_01a_26_layers_40x_ZS028_Al_real40x.tif   \
    --output_folder ${ssd_project_home}/patching_sweden_test_dataset_cleanliness/  \
    --maxnum_thread 4  --start_x 0 --stop_x 7500 --start_y 0 --stop_y 7500  --overlap_ratio 0.0 \
    --size_x ${i} --size_y ${i}

python patching_generic_tif_input.py \
    --input_slide_name ${hdd_project_home}/data_sweden/v2/tif_input/Betula_sp_01_40x_ZS013_Be_real40x.tif \
    --output_folder ${ssd_project_home}/patching_sweden_test_dataset_cleanliness/  \
    --maxnum_thread 4  --start_x 0 --stop_x 7500 --start_y 0 --stop_y 7500  --overlap_ratio 0.0 \
    --size_x ${i} --size_y ${i}

python patching_generic_tif_input.py \
    --input_slide_name ${hdd_project_home}/data_sweden/v2/tif_input/Corylus_sp_01_40x_ZS013_Co_real40x.tif  \
    --output_folder ${ssd_project_home}/patching_sweden_test_dataset_cleanliness/  \
    --maxnum_thread 4  --start_x 0 --stop_x 7500 --start_y 0 --stop_y 7500  --overlap_ratio 0.0 \
    --size_x ${i} --size_y ${i}

python patching_generic_tif_input.py \
    --input_slide_name ${hdd_project_home}/data_sweden/v2/tif_input/Quercus_robur_Fagaceae_14_layers_40x_check_quality_ZS017_5_mm_circle_real40x.tif  \
    --output_folder ${ssd_project_home}/patching_sweden_test_dataset_cleanliness/  \
    --maxnum_thread 4  --start_x 0 --stop_x 15000 --start_y 0 --stop_y 15000  --overlap_ratio 0.0 \
    --size_x ${i} --size_y ${i}

python patching_generic_tif_input.py \
    --input_slide_name ${hdd_project_home}/data_sweden/v2/tif_input/Ulmus_glabra_12_layers_01_40x_ZS014_Ulmus_01_real40x.tif  \
    --output_folder ${ssd_project_home}/patching_sweden_test_dataset_cleanliness/  \
    --maxnum_thread 4  --start_x 0 --stop_x 15000 --start_y 0 --stop_y 15000  --overlap_ratio 0.0 \
    --size_x ${i} --size_y ${i}
done



### FRENCH SAMPLES
for i in "${sizes[@]}"
do
python patching_generic_tif_input.py \
    --input_slide_name ${hdd_project_home}/data_france/v1/tif_input/ambrosia_edf.tif   \
    --output_folder ${ssd_project_home}/patching_france_test/  \
    --maxnum_thread 4  --start_x 0 --stop_x 15000 --start_y 0 --stop_y 15000  --overlap_ratio 0.5 \
    --size_x ${i} --size_y ${i}

python patching_generic_tif_input.py \
    --input_slide_name ${hdd_project_home}/data_france/v1/tif_input/betula_edf.tif   \
    --output_folder ${ssd_project_home}/patching_france_test/  \
    --maxnum_thread 4  --start_x 0 --stop_x 15000 --start_y 0 --stop_y 15000  --overlap_ratio 0.5 \
    --size_x ${i} --size_y ${i}

# corylus 2 region was renamed to be corylus in tit_input folder ! 
python patching_generic_tif_input.py \
    --input_slide_name ${hdd_project_home}/data_france/v1/tif_input/corylus_edf.tif   \
    --output_folder ${ssd_project_home}/patching_france_test/  \
    --maxnum_thread 4  --start_x 0 --stop_x 15000 --start_y 0 --stop_y 15000  --overlap_ratio 0.5 \
    --size_x ${i} --size_y ${i}

python patching_generic_tif_input.py \
    --input_slide_name ${hdd_project_home}/data_france/v1/tif_input/quercus_edf.tif   \
    --output_folder ${ssd_project_home}/patching_france_test/  \
    --maxnum_thread 4  --start_x 0 --stop_x 15000 --start_y 0 --stop_y 15000  --overlap_ratio 0.5 \
    --size_x ${i} --size_y ${i}

python patching_generic_tif_input.py \
    --input_slide_name ${hdd_project_home}/data_france/v1/tif_input/ulmus_edf.tif   \
    --output_folder ${ssd_project_home}/patching_france_test/  \
    --maxnum_thread 4  --start_x 0 --stop_x 15000 --start_y 0 --stop_y 15000  --overlap_ratio 0.5 \
    --size_x ${i} --size_y ${i}
done



### Mediterranean data
for i in "${sizes[@]}"
do
python patching_generic_tif_input.py \
    --input_slide_name  ${hdd_project_home}/data_mediterranean/tif_input/mediterranean_pollen_causarina_reference.tif  \
    --output_folder ${ssd_project_home}/patching_mediterranean_test/  \
    --maxnum_thread 4  --start_x 0 --stop_x 7500 --start_y 0 --stop_y 7500  --overlap_ratio 0.5 \
    --size_x ${i} --size_y ${i}

python patching_generic_tif_input.py \
    --input_slide_name  ${hdd_project_home}/data_mediterranean/tif_input/mediterranean_pollen_cheno_reference.tif  \
    --output_folder ${ssd_project_home}/patching_mediterranean_test/  \
    --maxnum_thread 4  --start_x 0 --stop_x 7500 --start_y 0 --stop_y 7500  --overlap_ratio 0.5 \
    --size_x ${i} --size_y ${i}

python patching_generic_tif_input.py \
    --input_slide_name  ${hdd_project_home}/data_mediterranean/tif_input/mediterranean_pollen_olea_reference.tif  \
    --output_folder ${ssd_project_home}/patching_mediterranean_test/  \
    --maxnum_thread 4  --start_x 0 --stop_x 7500 --start_y 0 --stop_y 7500  --overlap_ratio 0.5 \
    --size_x ${i} --size_y ${i}

python patching_generic_tif_input.py \
    --input_slide_name  ${hdd_project_home}/data_mediterranean/tif_input/mediterranean_pollen_palmaceae_reference.tif \
    --output_folder ${ssd_project_home}/patching_mediterranean_test/  \
    --maxnum_thread 4  --start_x 0 --stop_x 7500 --start_y 0 --stop_y 7500  --overlap_ratio 0.5 \
    --size_x ${i} --size_y ${i}

python patching_generic_tif_input.py \
    --input_slide_name  ${hdd_project_home}/data_mediterranean/tif_input/mediterranean_pollen_rumex_reference.tif \
    --output_folder ${ssd_project_home}/patching_mediterranean_test/  \
    --maxnum_thread 4  --start_x 0 --stop_x 7500 --start_y 0 --stop_y 7500  --overlap_ratio 0.5 \
    --size_x ${i} --size_y ${i}
done


## ADD patching for test region to evaluate and give an estimate to dataset cleanliness
### Mediterranean data
for i in "${sizes[@]}"
do
python patching_generic_tif_input.py \
    --input_slide_name  ${hdd_project_home}/data_mediterranean/tif_input/mediterranean_pollen_causarina_reference.tif  \
    --output_folder ${ssd_project_home}/patching_mediterranean_test_dataset_cleanliness/  \
    --maxnum_thread 4  --start_x 0 --stop_x 7500 --start_y 0 --stop_y 7500  --overlap_ratio 0.0 \
    --size_x ${i} --size_y ${i}

python patching_generic_tif_input.py \
    --input_slide_name  ${hdd_project_home}/data_mediterranean/tif_input/mediterranean_pollen_cheno_reference.tif  \
    --output_folder ${ssd_project_home}/patching_mediterranean_test_dataset_cleanliness/  \
    --maxnum_thread 4  --start_x 0 --stop_x 7500 --start_y 0 --stop_y 7500  --overlap_ratio 0.0 \
    --size_x ${i} --size_y ${i}

python patching_generic_tif_input.py \
    --input_slide_name  ${hdd_project_home}/data_mediterranean/tif_input/mediterranean_pollen_olea_reference.tif  \
    --output_folder ${ssd_project_home}/patching_mediterranean_test_dataset_cleanliness/  \
    --maxnum_thread 4  --start_x 0 --stop_x 7500 --start_y 0 --stop_y 7500  --overlap_ratio 0.0 \
    --size_x ${i} --size_y ${i}

python patching_generic_tif_input.py \
    --input_slide_name  ${hdd_project_home}/data_mediterranean/tif_input/mediterranean_pollen_palmaceae_reference.tif \
    --output_folder ${ssd_project_home}/patching_mediterranean_test_dataset_cleanliness/  \
    --maxnum_thread 4  --start_x 0 --stop_x 7500 --start_y 0 --stop_y 7500  --overlap_ratio 0.0 \
    --size_x ${i} --size_y ${i}

python patching_generic_tif_input.py \
    --input_slide_name  ${hdd_project_home}/data_mediterranean/tif_input/mediterranean_pollen_rumex_reference.tif \
    --output_folder ${ssd_project_home}/patching_mediterranean_test_dataset_cleanliness/  \
    --maxnum_thread 4  --start_x 0 --stop_x 7500 --start_y 0 --stop_y 7500  --overlap_ratio 0.0 \
    --size_x ${i} --size_y ${i}
done




## Then, process rest, training data  ### NOW THIS WILL BE EXECUTED IN PARALELL - ADJUST PARAMETERS IF NEEDED !!!  ###         !! CAUTION !!

for i in "${sizes[@]}"
do
#### Hungarian data
python patching_generic_tif_input.py \
    --input_slide_name ${hdd_project_home}/data_hungary/v1/tif_input/Ambrosia-Iva_reference_10l_1m_Ambrosia_edf.tif  \
    --output_folder ${ssd_project_home}/patching_hungary/  \
    --maxnum_thread 4  --start_x 7500 --stop_x -1 --start_y 7500 --stop_y -1  --overlap_ratio 0 \
    --size_x ${i} --size_y ${i} & 

python patching_generic_tif_input.py \
    --input_slide_name ${hdd_project_home}/data_hungary/v1/tif_input/Ambrosia-Iva_reference_10l_1m_Iva_edf.tif  \
    --output_folder ${ssd_project_home}/patching_hungary/ \
    --maxnum_thread 4  --start_x 7500 --stop_x -1 --start_y 7500 --stop_y -1  --overlap_ratio 0 \
    --size_x ${i} --size_y ${i} & 
done

wait



for i in "${sizes[@]}"
do
#### Swedish data v2
python patching_generic_tif_input.py \
    --input_slide_name ${hdd_project_home}/data_sweden/v2/tif_input/Alnus_glutinosa_01a_26_layers_40x_ZS028_Al_real40x.tif \
    --output_folder ${ssd_project_home}/patching_sweden/  \
    --maxnum_thread 4  --start_x 7500 --stop_x -1 --start_y 7500 --stop_y -1  --overlap_ratio 0 \
    --size_x ${i} --size_y ${i} & 

python patching_generic_tif_input.py \
    --input_slide_name ${hdd_project_home}/data_sweden/v2/tif_input/Betula_sp_01_40x_ZS013_Be_real40x.tif  \
    --output_folder ${ssd_project_home}/patching_sweden/  \
    --maxnum_thread 4  --start_x 7500 --stop_x -1 --start_y 7500 --stop_y -1  --overlap_ratio 0 \
    --size_x ${i} --size_y ${i} & 
done

wait

for i in "${sizes[@]}"
do
python patching_generic_tif_input.py \
    --input_slide_name ${hdd_project_home}/data_sweden/v2/tif_input/Corylus_sp_01_40x_ZS013_Co_real40x.tif   \
    --output_folder ${ssd_project_home}/patching_sweden/  \
    --maxnum_thread 4  --start_x 7500 --stop_x -1 --start_y 7500 --stop_y -1  --overlap_ratio 0 \
    --size_x ${i} --size_y ${i} & 

python patching_generic_tif_input.py \
    --input_slide_name ${hdd_project_home}/data_sweden/v2/tif_input/Quercus_robur_Fagaceae_14_layers_40x_check_quality_ZS017_5_mm_circle_real40x.tif   \
    --output_folder ${ssd_project_home}/patching_sweden/  \
    --maxnum_thread 4  --start_x 15000 --stop_x -1 --start_y 15000 --stop_y -1  --overlap_ratio 0 \
    --size_x ${i} --size_y ${i}  &

python patching_generic_tif_input.py \
    --input_slide_name ${hdd_project_home}/data_sweden/v2/tif_input/Ulmus_glabra_12_layers_01_40x_ZS014_Ulmus_01_real40x.tif  \
    --output_folder ${ssd_project_home}/patching_sweden/  \
    --maxnum_thread 1  --start_x 15000 --stop_x -1 --start_y 15000 --stop_y -1  --overlap_ratio 0 \
    --size_x ${i} --size_y ${i} & 
done

wait

for i in "${sizes[@]}"
do
#### Swedish data v1

##### Alnus incana
python patching_generic_tif_input.py \
    --input_slide_name ${hdd_project_home}/data_sweden/v1/tif_input/Alnus_cf_incana_40x_11_steps_merged_reference.tif \
    --output_folder ${ssd_project_home}/patching_sweden/ \
    --maxnum_thread 4 \
    --start_x 0 \
    --stop_x -1 \
    --start_y 0 \
    --stop_y -1 \
    --overlap_ratio 0 \
    --size_x ${i} --size_y ${i} &

##### Betula_cf_pendula_11_layers_40x
python patching_generic_tif_input.py \
    --input_slide_name ${hdd_project_home}/data_sweden/v1/tif_input/Betula_cf_pendula_11_layers_40x_merged_reference.tif \
    --output_folder ${ssd_project_home}/patching_sweden/ \
    --maxnum_thread 4 \
    --start_x 0 \
    --stop_x -1 \
    --start_y 0 \
    --stop_y -1 \
    --overlap_ratio 0 \
    --size_x ${i} --size_y ${i} &
done

wait

for i in "${sizes[@]}"
do
##### Betula_cf_pendula_40x_11_steps_slide
python patching_generic_tif_input.py \
    --input_slide_name ${hdd_project_home}/data_sweden/v1/tif_input/Betula_cf_pendula_40x_11_steps_merged_reference.tif \
    --output_folder ${ssd_project_home}/patching_sweden/ \
    --maxnum_thread 4 \
    --start_x 0 \
    --stop_x -1 \
    --start_y 0 \
    --stop_y -1 \
    --overlap_ratio 0 \
    --size_x ${i} --size_y ${i} & 

##### Corylus avellana
python patching_generic_tif_input.py \
    --input_slide_name ${hdd_project_home}/data_sweden/v1/tif_input/Corylus_avellana_40x_11_steps_merged_reference.tif \
    --output_folder ${ssd_project_home}/patching_sweden/ \
    --maxnum_thread 4 \
    --start_x 0 \
    --stop_x -1 \
    --start_y 0 \
    --stop_y -1 \
    --overlap_ratio 0 \
    --size_x ${i} --size_y ${i} & 
done

wait


#### Mediterranean data
for i in "${sizes[@]}"
do
python patching_generic_tif_input.py  \
    --input_slide_name  ${hdd_project_home}/data_mediterranean/tif_input/mediterranean_pollen_causarina_reference.tif  \
    --output_folder ${ssd_project_home}/patching_mediterranean/  \
    --maxnum_thread 4  --start_x 7500 --stop_x -1 --start_y 7500 --stop_y -1  --overlap_ratio 0 \
    --size_x ${i} --size_y ${i} & 

python patching_generic_tif_input.py  \
    --input_slide_name  ${hdd_project_home}/data_mediterranean/tif_input/mediterranean_pollen_cheno_reference.tif  \
    --output_folder ${ssd_project_home}/patching_mediterranean/  \
    --maxnum_thread 4  --start_x 7500 --stop_x -1 --start_y 7500 --stop_y -1  --overlap_ratio 0 \
    --size_x ${i} --size_y ${i} & 

python patching_generic_tif_input.py \
    --input_slide_name  ${hdd_project_home}/data_mediterranean/tif_input/mediterranean_pollen_olea_reference.tif  \
    --output_folder ${ssd_project_home}/patching_mediterranean/  \
    --maxnum_thread 4  --start_x 7500 --stop_x -1 --start_y 7500 --stop_y -1  --overlap_ratio 0 \
    --size_x ${i} --size_y ${i} & 
done

wait

for i in "${sizes[@]}"
do

python patching_generic_tif_input.py \
    --input_slide_name  ${hdd_project_home}/data_mediterranean/tif_input/mediterranean_pollen_palmaceae_reference.tif \
    --output_folder ${ssd_project_home}/patching_mediterranean/  \
    --maxnum_thread 4  --start_x 7500 --stop_x -1 --start_y 7500 --stop_y -1  --overlap_ratio 0 \
    --size_x ${i} --size_y ${i} & 

python patching_generic_tif_input.py \
    --input_slide_name  ${hdd_project_home}/data_mediterranean/tif_input/mediterranean_pollen_rumex_reference.tif  \
    --output_folder ${ssd_project_home}/patching_mediterranean/  \
    --maxnum_thread 4  --start_x 7500 --stop_x -1 --start_y 7500 --stop_y -1  --overlap_ratio 0 \
    --size_x ${i} --size_y ${i} & 
done
