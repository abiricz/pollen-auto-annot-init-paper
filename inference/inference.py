# Copyright 2025 András Biricz. Licensed under the Apache License, Version 2.0.

import os
import numpy as np
import torch
from torchvision.ops import nms
from tqdm import tqdm
from PIL import Image, ImageDraw, ImageFont
import json
from pycocotools.coco import COCO

# HELPER FUNCTIONS 

def process_results(results, tile_topleft_coords, confidence):
    """Filter detection results and prepare annotations."""
    annotations = []
    boxes = results["boxes"].tolist()
    labels = results["labels"].tolist()
    scores = results["scores"].tolist()
    #print(scores)
    
    for box, label, score in zip(boxes, labels, scores):
        if score > confidence:
            xmin, ymin, xmax, ymax = box
            annotations.append({
                "Tile_info": {"X": tile_topleft_coords[0], "Y": tile_topleft_coords[1]},
                "Bounding_boxes": [{
                    'xmin': int(np.round(xmin)),
                    'ymin': int(np.round(ymin)),
                    'xmax': int(np.round(xmax)),
                    'ymax': int(np.round(ymax)),
                    'label': int(label)-1,
                    'score': float(np.round(score, 3))  # include score as well
                }]
            })
            #print(annotations)

    return annotations


def inference(model, dataloader, device, confidence, debug=False, debug_folder=None, wsi_path=None):
    """Perform inference on preprocessed tiles, collect annotations, and optionally save debug images."""
    all_annotations = []

    if debug and debug_folder:
        os.makedirs(debug_folder, exist_ok=True)

    for batch in tqdm(dataloader, desc="Processing Tiles"):
        inputs = batch['tiles_tensors'].to(device)
        #inputs = {k: v.to(device) for k, v in inputs.items()}  # Move inputs to GPU if device is gpu
        coords = batch["coords"]

        with torch.no_grad():
            # Perform inference
            outputs = model(inputs)
            
            # Post-process the results
            results = outputs

        for idx, (result, coord) in enumerate(zip(results, coords)):
            annotations = process_results(result, coord, confidence )
            all_annotations.extend(annotations)

            # Debugging: Save annotated images
            if debug and debug_folder:
                save_debug_image(batch['tiles'][idx], annotations, coord, debug_folder)

    return all_annotations


def save_debug_image(tile, annotations, coord, debug_folder):
    """Save a single debug image with bounding boxes and annotations."""
    # Create a drawer for the tile
    tile = Image.fromarray(tile)
    draw_filt = ImageDraw.Draw(tile)
    font = ImageFont.truetype('/usr/share/fonts/truetype/freefont/FreeSansBold.ttf', 16)

    # Iterate over annotations
    for annotation in annotations:
        for bbox in annotation["Bounding_boxes"]:
            xmin, ymin, xmax, ymax = bbox['xmin'], bbox['ymin'], bbox['xmax'], bbox['ymax']
            
            # Draw the bounding box
            draw_filt.rectangle((xmin, ymin, xmax, ymax), outline="red", width=5)
            text_position = (xmin, ymin - 20)
            
            # Add optional confidence score (if available)
            #print( "score" in bbox )
            #if "score" in bbox:
            #    draw_filt.text(text_position, f"C: {np.round(score, 3)}", fill="black", font=font)

    # Save the debug image with coordinates in the filename
    x, y = coord
    debug_path = os.path.join(debug_folder, f"debug_{x}_{y}.jpg")
    tile.save(debug_path)


def process_annotations_in_memory(annotations):
    """
    Process annotations and map them to global WSI coordinates in memory.
    
    Args:
        annotations (list): List of annotation dictionaries containing 'Tile_info' and 'Bounding_boxes'.
    
    Returns:
        list: A list of annotations with global WSI coordinates.
    """
    global_annotations = []

    for annotation in annotations:
        # Extract tile information
        tile_info = annotation["Tile_info"]
        tile_x = tile_info["X"]
        tile_y = tile_info["Y"]

        # Extract bounding boxes and map to global coordinates
        for bbox in annotation.get("Bounding_boxes", []):
            global_bbox = {
                "xmin": int(bbox["xmin"] + tile_x),
                "ymin": int(bbox["ymin"] + tile_y),
                "xmax": int(bbox["xmax"] + tile_x),
                "ymax": int(bbox["ymax"] + tile_y),
                "label": int(bbox["label"]),
                "score": float(bbox["score"]) if "score" in bbox else None  # Include score if available
            }
            global_annotations.append(global_bbox)

    return global_annotations


def apply_nms(annotations, iou_threshold=0.5, score_threshold=0.0):
    """
    Apply Non-Maximum Suppression (NMS) to filter overlapping annotations with an optional score threshold.
    
    Args:
        annotations (list): List of annotations in the format:
                            [{'xmin': x1, 'ymin': y1, 'xmax': x2, 'ymax': y2, 'score': score}, ...]
        iou_threshold (float): IoU threshold for NMS.
        score_threshold (float): Minimum score required to keep an annotation.
    
    Returns:
        list: Filtered annotations after applying NMS and score thresholding.
    """
    # Filter annotations based on the score threshold
    annotations = [a for a in annotations if a['score'] >= score_threshold]
    if not annotations:
        return []  # Return empty list if no annotations meet the score threshold

    # Convert annotations to tensors
    boxes = torch.tensor([[a['xmin'], a['ymin'], a['xmax'], a['ymax']] for a in annotations], dtype=torch.float32)
    scores = torch.tensor([a['score'] for a in annotations], dtype=torch.float32)

    # Apply NMS
    keep_indices = nms(boxes, scores, iou_threshold)

    # Filter annotations based on NMS results
    filtered_annotations = [annotations[i] for i in keep_indices]

    return filtered_annotations


def convert_annotations(filtered_annotations, image_id, cats_trained, cats_eval):
    """
    Convert filtered annotations to COCO format with category ID remapping.
    
    Args:
        filtered_annotations (list): List of bounding box dictionaries.
        image_id (int): The image ID to assign.
        cats_trained (dict): Dictionary of trained categories with {id: {"name": "category_name"}}.
        cats_eval (dict): Dictionary of evaluation categories with {id: {"name": "category_name"}}.

    Returns:
        list: Formatted list of annotations in COCO format with category ID remapping.
    """
    converted_annotations = []

    # Step 1: Create mappings between trained and evaluation categories
    trained_name_to_id = {v["name"]: k for k, v in cats_trained.items()}
    eval_name_to_id = {v["name"]: k for k, v in cats_eval.items()}

    # Build the ID remapping dictionary
    id_remap = {}
    for name, trained_id in trained_name_to_id.items():
        if name in eval_name_to_id:
            eval_id = eval_name_to_id[name]
            id_remap[trained_id] = eval_id
        else:
            print(f"Warning: Category '{name}' not found in evaluation categories.")

    # Step 2: Convert filtered annotations to COCO format with remapped category IDs
    for annotation in filtered_annotations:
        xmin = annotation["xmin"]
        ymin = annotation["ymin"]
        xmax = annotation["xmax"]
        ymax = annotation["ymax"]
        category_id = annotation["label"]  # This is the trained category ID
        score = annotation["score"]

        # Remap category ID based on COCO evaluation categories
        remapped_category_id = id_remap.get(category_id, -1)  # Default to -1 if not found

        if remapped_category_id == -1:
            print(f"Warning: Label {category_id} not found in evaluation categories. Skipping this annotation.")
            continue  # Skip this annotation if no valid remapping exists

        # Convert bbox format to [x, y, width, height]
        bbox = [xmin, ymin, xmax - xmin, ymax - ymin]

        converted_annotations.append({
            "image_id": image_id,
            "category_id": remapped_category_id,
            "bbox": bbox,
            "score": score
        })

    return converted_annotations


def process_ground_truth_labels(coco_full, image_id_list, adjust_scale_list, target_width=7500, target_height=7500):
    """
    Process and concatenate ground truth labels for multiple images into a single COCO-style dataset.

    Args:
        coco_full (COCO): The full COCO dataset object.
        image_id_list (list): List of image IDs to process.
        adjust_scale_list (list): List of scaling factors for each image.
        target_width (int): Target width for bounding boxes (default: 7200).
        target_height (int): Target height for bounding boxes (default: 7200).

    Returns:
        dict: A COCO-style dictionary containing the concatenated images, annotations, and categories.
    """
    # Initialize combined COCO data
    combined_data = {
        "images": [],
        "annotations": [],
        "categories": coco_full.loadCats(coco_full.getCatIds())  # Categories remain the same
    }
    
    annotation_id = 1  # Unique annotation ID counter

    for e, current_img_id in enumerate(image_id_list):
        # Get annotations and image info for the current image
        ann_ids = coco_full.getAnnIds(imgIds=[current_img_id])
        annotations = coco_full.loadAnns(ann_ids)
        image_info = coco_full.loadImgs([current_img_id])[0]
        
        # Adjust scaling for test samples
        adjust_scale = adjust_scale_list[e]
        scaled_width = target_width * adjust_scale
        scaled_height = target_height * adjust_scale

        # Add the image entry
        image_entry = {
            "id": image_info["id"],
            "file_name": image_info["file_name"],
            "width": int(scaled_width),
            "height": int(scaled_height)
        }
        combined_data["images"].append(image_entry)

        # Process annotations
        for annotation in annotations:
            x_min, y_min, width, height = annotation["bbox"]

            if adjust_scale:
                x_min *= adjust_scale
                y_min *= adjust_scale
                width *= adjust_scale
                height *= adjust_scale

            x_max = x_min + width
            y_max = y_min + height

            # Clip bounding boxes to stay within target dimensions
            x_min_clipped = max(0, min(x_min, scaled_width - 1))
            y_min_clipped = max(0, min(y_min, scaled_height - 1))
            x_max_clipped = max(0, min(x_max, scaled_width))
            y_max_clipped = max(0, min(y_max, scaled_height))

            clipped_width = x_max_clipped - x_min_clipped
            clipped_height = y_max_clipped - y_min_clipped

            if clipped_width <= 0 or clipped_height <= 0:
                continue  # Skip annotations that are fully outside the image

            # Create a new annotation entry
            clipped_annotation = {
                "id": annotation_id,
                "image_id": image_info["id"],
                "category_id": annotation["category_id"],
                "bbox": [x_min_clipped, y_min_clipped, clipped_width, clipped_height],
                "area": clipped_width * clipped_height,
                "iscrowd": annotation.get("iscrowd", 0)
            }
            combined_data["annotations"].append(clipped_annotation)
            annotation_id += 1  # Increment the annotation ID

    # Save the combined COCO data to a temporary JSON file
    filtered_json_path = "temp_filtered_coco.json"
    with open(filtered_json_path, "w") as f:
        json.dump(combined_data, f, indent=4)

    # Load the combined COCO data into a new COCO object
    coco_filtered = COCO(filtered_json_path)

    return coco_filtered
