# Copyright 2025 András Biricz. Licensed under the Apache License, Version 2.0.

import os
import numpy as np
from PIL import Image
import json

import argparse


def load_coco_json(file_path):
    """ Load a COCO JSON file. """
    with open(file_path, 'r') as file:
        return json.load(file)

def save_coco_json(data, file_path):
    """ Save a COCO JSON file. """
    with open(file_path, 'w') as outfile:
        json.dump(data, outfile, indent=4)

def filter_annotations(coco_data, valid_annotations):
    """ Filter annotations based on a list of valid indices. """
    # Filter annotations
    filtered_annotations = [ann for ann, valid in zip(coco_data['annotations'], valid_annotations) if valid]
    coco_data['annotations'] = filtered_annotations

    # Filter images and categories based on active references
    active_image_ids = set(ann['image_id'] for ann in filtered_annotations)
    active_category_ids = set(ann['category_id'] for ann in filtered_annotations)

    coco_data['images'] = [img for img in coco_data['images'] if img['id'] in active_image_ids]
    coco_data['categories'] = [cat for cat in coco_data['categories'] if cat['id'] in active_category_ids]

    return coco_data

def get_centroids_and_patches(image_directory, coco_data):
    centroids_and_patches = []
    
    for annotation in coco_data['annotations']:
        image_id = annotation['image_id']
        x_min, y_min, width, height = annotation['bbox']
        x_center = x_min + width / 2
        y_center = y_min + height / 2
        
        # Load the image associated with this annotation
        image_path = f"{image_directory}{coco_data['images'][image_id]['file_name']}"  # Adjust format as needed
        image = Image.open(image_path)
        
        # Calculate top-left corner of the square
        left = int(x_center - square_size / 2)
        top = int(y_center - square_size / 2)
        
        # Correct coordinates to stay within the image boundaries
        left = max(0, left)
        top = max(0, top)
        right = min(image.width, left + square_size)
        bottom = min(image.height, top + square_size)
        
        # Extract the region
        patch = image.crop((left, top, right, bottom))
        
        # Store centroid and patch info
        centroids_and_patches.append({
            'image_id': image_id,
            'annotation_id': annotation['id'],
            'centroid': (x_center, y_center),
            'patch':  patch #f"patches/{image_id}_{annotation['id']}_patch.jpg"
        })
    
    return centroids_and_patches


def pad_image_to_size(img, target_width=100, target_height=100, background_color=(255, 255, 255)):
    """
    Pad an image up to the target size with a specified background color.

    Args:
    img (PIL.Image): The source image.
    target_width (int): Desired width.
    target_height (int): Desired height.
    background_color (tuple): Background color fill (R, G, B).

    Returns:
    PIL.Image: Padded image.
    """
    # Create a new image with white background
    padded_img = Image.new("RGB", (target_width, target_height), background_color)
    # Calculate coordinates to center the image
    left = (target_width - img.width) // 2
    top = (target_height - img.height) // 2
    # Paste the original image into the center of the large image
    padded_img.paste(img, (left, top))
    return padded_img

def pad_patches_all(centroids_and_patches, pad_size=100):
    # Assuming centroids_and_patches is already defined and contains paths to the images
    patches_all = []
    for item in centroids_and_patches:
        # Load the image
        img = item['patch']
        # Pad the image if it is smaller than pad_size
        #print(pad_size)
        if img.width <= pad_size or img.height <= pad_size:
            img = pad_image_to_size(img)
        # Convert the image to a numpy array and append to the list
        patches_all.append(np.array(img))
    
    # Convert list of arrays to a single numpy array
    patches_all = np.array(patches_all)

    return patches_all

def filtering_patches_all(patches_all):

    # Assuming color_means is an array where each row is an image and columns are the mean values of Red, Green, and Blue channels
    color_means = np.array([np.mean(patch, axis=(0, 1)) for patch in patches_all])  # Re-iterating the extraction of color means
    
    # Calculate the mean and standard deviation
    mean_values = np.mean(color_means, axis=0)
    std_deviation = np.std(color_means, axis=0)
    
    lower_bounds = mean_values - std_deviation
    upper_bounds = mean_values + std_deviation
    
    # Create masks for filtering data within one standard deviation
    filtered_indices = np.all((color_means >= lower_bounds) & (color_means <= upper_bounds), axis=1)
    return filtered_indices
    

def reindex_coco_data(coco_data):
    """Reindex all IDs in the COCO dataset to be consecutive starting from 1."""
    # Reindex images
    image_id_mapping = {img['id']: idx  for idx, img in enumerate(coco_data['images'])}
    for img in coco_data['images']:
        img['id'] = image_id_mapping[img['id']]
    
    # Reindex categories if necessary
    category_id_mapping = {cat['id']: idx  for idx, cat in enumerate(coco_data['categories'])}
    for cat in coco_data['categories']:
        cat['id'] = category_id_mapping[cat['id']]

    # Reindex annotations
    new_annotation_id = 0 # was 1
    for ann in coco_data['annotations']:
        ann['image_id'] = image_id_mapping[ann['image_id']]
        ann['category_id'] = category_id_mapping[ann['category_id']]
        ann['id'] = new_annotation_id  # Assign new consecutive IDs
        new_annotation_id += 1  # Increment for next annotation

    return coco_data

## MAIN CODE 

# Add arguments
parser = argparse.ArgumentParser()
parser.add_argument("--input_coco_json_path", type=str, required=True)
parser.add_argument("--output_coco_json_path", type=str, required=True)
parser.add_argument("--query_image_path", type=str, required=True)
parser.add_argument("--patching_dir", type=str, required=True)


# Parse arguments
args = parser.parse_args()

input_coco_json_path = args.input_coco_json_path
output_coco_json_path = args.output_coco_json_path
patching_dir = args.patching_dir
query_image_path = args.query_image_path

current_slide_name = os.path.basename(input_coco_json_path).replace('.json', '')

coco_json_path = input_coco_json_path
coco_json_path_cleaned = output_coco_json_path
image_directory = patching_dir

os.makedirs(os.path.dirname(coco_json_path_cleaned), exist_ok=True)

# Define the side length of the square to extract
query_image = Image.open(query_image_path).convert("RGB")
print('Query image size:', query_image.size)
square_size = int( max(query_image.size) * 1.2 )
print("pad size:", square_size)
#square_size = 100  # e.g., 100x100 pixels - this can be inferred from one-shot example size 

# Load the original COCO JSON data then process
coco_data = load_coco_json(coco_json_path)
centroids_and_patches = get_centroids_and_patches( os.path.join(image_directory, current_slide_name)+'/', coco_data)
patches_all = pad_patches_all(centroids_and_patches, square_size)
filtered_indices = filtering_patches_all(patches_all)

print( 'Before:', len(coco_data['annotations']), len(coco_data['images']) )

# Filter the COCO data
filtered_coco_data = filter_annotations(coco_data, filtered_indices)
print( 'After:', len(filtered_coco_data['annotations']), len(filtered_coco_data['images']) )

# Reindex to have no gaps in ids -> important later on for dataloader !
reindexed_data = reindex_coco_data(filtered_coco_data)

# Save the cleaned COCO JSON data
save_coco_json(reindexed_data, coco_json_path_cleaned)

