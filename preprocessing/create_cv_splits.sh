#!/bin/bash
# Copyright 2025 András Biricz. Licensed under the Apache License, Version 2.0.

# Define the array of sizes to inspect
sizes=(518 672 896 1036 1120 1344 1554)

ssd_project_home=*SPECIFY_VARIABLE*

## only Hungarian data
for i in "${sizes[@]}"
do
python create_cv_splits.py \
    --patching_dir  ${ssd_project_home}/patching_hungary/  \
    --annotation_dir  ${ssd_project_home}/corrected_annotations_hungary/  \
    --cv_output_dir ${ssd_project_home}/cv_splits_hungary_x-${i}_y-${i}/ \
    --size_x ${i} --size_y ${i} &
done

wait

## only Swedish data
for i in "${sizes[@]}"
do
python create_cv_splits.py \
    --patching_dir  ${ssd_project_home}/patching_sweden/  \
    --annotation_dir  ${ssd_project_home}/corrected_annotations_sweden/  \
    --cv_output_dir ${ssd_project_home}/cv_splits_sweden_x-${i}_y-${i}/ \
    --size_x ${i} --size_y ${i} &
done

wait

## only Mediterranean data
for i in "${sizes[@]}"
do
python create_cv_splits.py \
    --patching_dir  ${ssd_project_home}/patching_mediterranean/  \
    --annotation_dir  ${ssd_project_home}/corrected_annotations_mediterranean/  \
    --cv_output_dir ${ssd_project_home}/cv_splits_mediterranean_x-${i}_y-${i}/ \
    --size_x ${i} --size_y ${i} &
done


### Annotation cleanliness investigation - and how it matters if at all

#!/bin/bash

# Define the array of sizes to inspect
sizes=(518 896)

## only Hungarian data
for i in "${sizes[@]}"
do
python create_cv_splits.py \
    --patching_dir  ${ssd_project_home}/patching_hungary/  \
    --annotation_dir  ${ssd_project_home}/curated_annotations_hungary/  \
    --cv_output_dir ${ssd_project_home}/cv_splits_curated_hungary_x-${i}_y-${i}/ \
    --size_x ${i} --size_y ${i} &
done

wait

## only Swedish data
for i in "${sizes[@]}"
do
python create_cv_splits.py \
    --patching_dir  ${ssd_project_home}/patching_sweden/  \
    --annotation_dir  ${ssd_project_home}/curated_annotations_sweden/  \
    --cv_output_dir ${ssd_project_home}/cv_splits_curated_sweden_x-${i}_y-${i}/ \
    --size_x ${i} --size_y ${i} &
done