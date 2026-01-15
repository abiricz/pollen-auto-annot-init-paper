#!/bin/bash
# Copyright 2025 András Biricz. Licensed under the Apache License, Version 2.0.

#### HUNGARIAN 


# Define the array of sizes to inspect
sizes=(518 672 896 1036 1120 1344 1554)

ssd_project_home=*SPECIFY_VARIABLE*


## only Hungarian data
for n in "${sizes[@]}"
do
# Define the base directory for input and output
input_base_directory="${ssd_project_home}/cv_splits_hungary_x-${n}_y-${n}"
output_base_directory="${ssd_project_home}/cv_splits_hungary_x-${n}_y-${n}"

# Create the output directory if it does not exist
mkdir -p "$output_base_directory"

for i in {0..4}
do
    echo "Processing cv_$i..."

    # Define specific input and output directories for the current iteration
    input_directory="$input_base_directory/cv_$i"
    output_directory="$output_base_directory/cv_$i"

    # Create the output subdirectory for the current iteration
    mkdir -p "$output_directory"

    # Run the Python script for 'train' and 'val'
    python convert_annotation_data_to_coco_format.py --input_data_directory "$input_directory/train/" --output_data_directory "$output_directory/"  --dataset hungarian
    python convert_annotation_data_to_coco_format.py --input_data_directory "$input_directory/val/" --output_data_directory "$output_directory/"  --dataset hungarian

    echo "Finished processing cv_$i."
    python convert_annotation_data_to_coco_format.py --input_data_directory "$input_base_directory/test/" --output_data_directory "$output_base_directory/"  --dataset hungarian

done

done

echo "All processes completed."


#### SWEDISH 

for n in "${sizes[@]}"
do
# Define the base directory for input and output
input_base_directory="${ssd_project_home}/cv_splits_sweden_x-${n}_y-${n}"
output_base_directory="${ssd_project_home}/cv_splits_sweden_x-${n}_y-${n}"

# Create the output directory if it does not exist
mkdir -p "$output_base_directory"

for i in {0..4}
do
    echo "Processing cv_$i..."

    # Define specific input and output directories for the current iteration
    input_directory="$input_base_directory/cv_$i"
    output_directory="$output_base_directory/cv_$i"

    # Create the output subdirectory for the current iteration
    mkdir -p "$output_directory"

    # Run the Python script for 'train' and 'val'
    python convert_annotation_data_to_coco_format.py --input_data_directory "$input_directory/train/" --output_data_directory "$output_directory/"  --dataset swedish
    python convert_annotation_data_to_coco_format.py --input_data_directory "$input_directory/val/" --output_data_directory "$output_directory/"  --dataset swedish

    echo "Finished processing cv_$i."
    python convert_annotation_data_to_coco_format.py --input_data_directory "$input_base_directory/test/" --output_data_directory "$output_base_directory/"  --dataset swedish

done

done
echo "All processes completed."


#### MEDITERRANEAN 

for n in "${sizes[@]}"
do
# Define the base directory for input and output
input_base_directory="${ssd_project_home}/cv_splits_mediterranean_x-${n}_y-${n}"
output_base_directory="${ssd_project_home}/cv_splits_mediterranean_x-${n}_y-${n}"

# Create the output directory if it does not exist
mkdir -p "$output_base_directory"

for i in {0..4}
do
    echo "Processing cv_$i..."

    # Define specific input and output directories for the current iteration
    input_directory="$input_base_directory/cv_$i"
    output_directory="$output_base_directory/cv_$i"

    # Create the output subdirectory for the current iteration
    mkdir -p "$output_directory"

    # Run the Python script for 'train' and 'val'
    python convert_annotation_data_to_coco_format.py --input_data_directory "$input_directory/train/" --output_data_directory "$output_directory/"  --dataset mediterranean
    python convert_annotation_data_to_coco_format.py --input_data_directory "$input_directory/val/" --output_data_directory "$output_directory/"  --dataset mediterranean

    echo "Finished processing cv_$i."
    python convert_annotation_data_to_coco_format.py --input_data_directory "$input_base_directory/test/" --output_data_directory "$output_base_directory/"  --dataset mediterranean

done

done
echo "All processes completed."



### Annotation cleanliness investigation - and how it matters if at all

#!/bin/bash

#### HUNGARIAN 


# Define the array of sizes to inspect
sizes=(518 896)

## only Hungarian data
for n in "${sizes[@]}"
do
# Define the base directory for input and output
input_base_directory="${ssd_project_home}/cv_splits_curated_hungary_x-${n}_y-${n}"
output_base_directory="${ssd_project_home}/cv_splits_curated_hungary_x-${n}_y-${n}"

# Create the output directory if it does not exist
mkdir -p "$output_base_directory"

for i in {0..4}
do
    echo "Processing cv_$i..."

    # Define specific input and output directories for the current iteration
    input_directory="$input_base_directory/cv_$i"
    output_directory="$output_base_directory/cv_$i"

    # Create the output subdirectory for the current iteration
    mkdir -p "$output_directory"

    # Run the Python script for 'train' and 'val'
    python convert_annotation_data_to_coco_format.py --input_data_directory "$input_directory/train/" --output_data_directory "$output_directory/"  --dataset hungarian
    python convert_annotation_data_to_coco_format.py --input_data_directory "$input_directory/val/" --output_data_directory "$output_directory/"  --dataset hungarian

    echo "Finished processing cv_$i."
    python convert_annotation_data_to_coco_format.py --input_data_directory "$input_base_directory/test/" --output_data_directory "$output_base_directory/"  --dataset hungarian

done

done


#### SWEDISH 

for n in "${sizes[@]}"
do
# Define the base directory for input and output
input_base_directory="${ssd_project_home}/cv_splits_curated_sweden_x-${n}_y-${n}"
output_base_directory="${ssd_project_home}/cv_splits_curated_sweden_x-${n}_y-${n}"

# Create the output directory if it does not exist
mkdir -p "$output_base_directory"

for i in {0..4}
do
    echo "Processing cv_$i..."

    # Define specific input and output directories for the current iteration
    input_directory="$input_base_directory/cv_$i"
    output_directory="$output_base_directory/cv_$i"

    # Create the output subdirectory for the current iteration
    mkdir -p "$output_directory"

    # Run the Python script for 'train' and 'val'
    python convert_annotation_data_to_coco_format.py --input_data_directory "$input_directory/train/" --output_data_directory "$output_directory/"  --dataset swedish
    python convert_annotation_data_to_coco_format.py --input_data_directory "$input_directory/val/" --output_data_directory "$output_directory/"  --dataset swedish

    echo "Finished processing cv_$i."
    python convert_annotation_data_to_coco_format.py --input_data_directory "$input_base_directory/test/" --output_data_directory "$output_base_directory/"  --dataset swedish

done

done
echo "All processes completed."
