# Copyright 2025 András Biricz. Licensed under the Apache License, Version 2.0.

## IMPORTS

# System and I/O
import os
import sys
import io
import json
import random
import re
from contextlib import redirect_stdout
from collections import defaultdict, Counter

# Restrict CPU usage to 4 threads
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

# Add custom path
sys.path.append('../coco_eval_004/')

# Data handling and transformations
import numpy as np
import torch
torch.multiprocessing.set_sharing_strategy('file_system')
from torch import nn
from torch.utils.data import DataLoader, Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2
from PIL import Image

# COCO and evaluation tools
from pycocotools.coco import COCO
from coco_eval import CocoEvaluator, CocoEvaluatorCustom

# PyTorch and model-related
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2, FasterRCNN_ResNet50_FPN_V2_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.transform import GeneralizedRCNNTransform
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.backbone_utils import BackboneWithFPN
from torchvision.models.detection.anchor_utils import AnchorGenerator
import timm

# Stain normalization
from tiatoolbox.tools.stainnorm import MacenkoNormalizer

# Visualization
import matplotlib.pyplot as plt
from tqdm import tqdm

import supervision as sv

# Argument parsing
import argparse


## CLASSES AND FUNCTIONS

# Create the dataset
class CustomImageDataset(Dataset):
    def __init__(self, img_dir, normalizer, stainnorm=True):
        """
        Args:
            img_dir (string): Directory with all the images.
            transform (callable, optional): Optional transform to be applied
                on a sample.
        """
        self.img_dir = img_dir
        self.image_files = sorted([f for f in os.listdir(img_dir) if f.endswith('.jpg')])
        self.normalizer = normalizer
        self.stainnorm = stainnorm
        
    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.image_files[idx])
        #img_pil = Image.open(img_path).convert('RGB')
        
        with Image.open(img_path) as img_pil: # file closes 
            img_pil = img_pil.convert('RGB')
        
        if stainnorm:
            try:
                img_np = self.normalizer.transform(np.array(img_pil)) # stain norm applied, same as for training
            except:
                img_np = np.array(img_pil)
        else:
            img_np = np.array(img_pil)
            
        img_torch = torch.as_tensor(np.moveaxis( img_np, 2, 0  ) / 255, dtype=torch.float32)

        # Split the filename to isolate the parts containing 'x' and 'y' values
        parts = os.path.basename(img_path).replace("tile_x-", "").replace("_y-", " ").replace(".jpg", "").split()
        
        # Convert the split parts into integers
        x_topleft = int(parts[0])
        y_topleft = int(parts[1])
        
        #print(pixel_values.shape)
        return img_torch, x_topleft, y_topleft, img_np
    

def process_ground_truth_labels(coco_full, test_image_path, target_width=7200, target_height=7200, adjust_scale=0):
    
    # Filter for selected file
    filenames_with_annotations = np.array([os.path.basename(k['file_name']) for k in list(coco_full.imgs.values())])
    current_filename = os.path.basename(test_image_path)
    #print(current_filename)
    #print(filenames_with_annotations)
    image_id = np.argwhere(filenames_with_annotations == current_filename)[0][0]
    print("Image ID:", image_id)
    
    # Get all annotations for the specified image_id
    ann_ids = coco_full.getAnnIds(imgIds=[image_id])
    annotations = coco_full.loadAnns(ann_ids)

    # Get the image info for the specified image_id
    image_info = coco_full.loadImgs([image_id])
    
    # Adjust scaling for test samples if needed
    if adjust_scale:
        target_width, target_height = target_width*adjust_scale, target_height*adjust_scale       ### ADJUST TEST IMG

    # Process annotations to filter and clip bounding boxes to the 7200x7200 region # needed because input images are of size 7500x7500
    filtered_annotations = []
    for annotation in annotations:
        x_min, y_min, width, height = annotation['bbox']
        if adjust_scale:
            x_min, y_min, width, height = (x_min * adjust_scale, y_min * adjust_scale, width * adjust_scale, height * adjust_scale)
        
        x_max = x_min + width
        y_max = y_min + height

        # Check if the annotation is fully outside the target boundaries (7200x7200)
        if x_max <= 0 or y_max <= 0 or x_min >= target_width or y_min >= target_height:
            # Skip this annotation as it is fully outside
            continue

        # Clip bounding box to stay within target boundaries (7200x7200)
        x_min_clipped = max(0, min(x_min, target_width - 1))
        y_min_clipped = max(0, min(y_min, target_height - 1))
        x_max_clipped = max(0, min(x_max, target_width))
        y_max_clipped = max(0, min(y_max, target_height))

        # Calculate the clipped width and height
        clipped_width = x_max_clipped - x_min_clipped
        clipped_height = y_max_clipped - y_min_clipped

        # If the clipped width or height is zero, skip this annotation (it's fully outlying)
        if clipped_width <= 0 or clipped_height <= 0:
            continue

        # Add the clipped annotation
        clipped_annotation = annotation.copy()
        clipped_annotation['bbox'] = [x_min_clipped, y_min_clipped, clipped_width, clipped_height]
        clipped_annotation['area'] = clipped_width * clipped_height  # Update the area based on the clipped bbox
        filtered_annotations.append(clipped_annotation)

    # Prepare the COCO-format data with the filtered annotations
    filtered_data = {
        "images": [{
            "id": image_info[0]["id"],
            "file_name": image_info[0]["file_name"],
            "width": target_width,  # Set to 7200
            "height": target_height  # Set to 7200
        }],
        "annotations": filtered_annotations,
        "categories": coco_full.loadCats(coco_full.getCatIds())
    }

    # Save the filtered data to a new JSON file (temporary, for evaluation)
    filtered_json_path = 'temp_filtered_coco.json'
    with open(filtered_json_path, 'w') as f:
        json.dump(filtered_data, f, indent=4)

    # Load the filtered COCO data into a new COCO object
    coco_filtered = COCO(filtered_json_path)

    return coco_filtered, image_id
    

def filter_model_detections(predictions, score_threshold, device):
    all_boxes = []
    all_scores = []
    all_labels = []

    for prediction in predictions:
        boxes = prediction['boxes']
        scores = prediction['scores']
        labels = prediction['labels'] - 1 # HERE SHIFT BACK TO START FROM ZERO TO DO PROPER TEST WITH COCO

        # Apply the score threshold
        keep_indices = scores >= score_threshold

        filtered_boxes = boxes[keep_indices]
        filtered_scores = scores[keep_indices]
        filtered_labels = labels[keep_indices]

        all_boxes.append(filtered_boxes)
        all_scores.append(filtered_scores)
        all_labels.append(filtered_labels)

    # Concatenate results
    all_boxes = torch.cat(all_boxes, dim=0) if all_boxes else torch.empty((0, 4), device=device)
    all_scores = torch.cat(all_scores, dim=0) if all_scores else torch.empty((0,), device=device)
    all_labels = torch.cat(all_labels, dim=0) if all_labels else torch.empty((0,), device=device)

    filtered_predictions = {
        'boxes': all_boxes,
        'scores': all_scores,
        'labels': all_labels
    }

    return filtered_predictions


def convert_to_xywh(boxes):
    # Convert bounding box format from [xmin, ymin, xmax, ymax] to [x, y, width, height]
    xmin, ymin, xmax, ymax = boxes.unbind(1)
    return torch.stack((xmin, ymin, xmax - xmin, ymax - ymin), dim=1)


def tile_image(image, tile_size):
    """
    Tiles the input image into non-overlapping patches of size tile_size x tile_size.
    Args:
        image: Input tensor of shape (B, C, H, W).
        tile_size: Size of each tile.
    Returns:
        Tiled patches as a tensor of shape (B * num_tiles, C, tile_size, tile_size).
    """
    B, C, H, W = image.shape
    assert H % tile_size == 0 and W % tile_size == 0, "Image dimensions must be divisible by tile size."
    
    num_tiles_h = H // tile_size
    num_tiles_w = W // tile_size
    tiles = image.unfold(2, tile_size, tile_size).unfold(3, tile_size, tile_size)
    tiles = tiles.permute(0, 2, 3, 1, 4, 5).reshape(-1, C, tile_size, tile_size)
    return tiles, num_tiles_h, num_tiles_w


# Utility: Reconstruct Feature Map
def reconstruct_feature_map(tiles, num_tiles_h, num_tiles_w):
    """
    Reconstructs a unified feature map from tiled feature maps.
    Args:
        tiles: Tiled feature maps of shape (B * num_tiles, C, H, W).
        num_tiles_h: Number of tiles along the height.
        num_tiles_w: Number of tiles along the width.
    Returns:
        Reconstructed feature map of shape (B, C, H * num_tiles_h, W * num_tiles_w).
    """
    B_tiles, C, H, W = tiles.shape
    B = B_tiles // (num_tiles_h * num_tiles_w)
    tiles = tiles.view(B, num_tiles_h, num_tiles_w, C, H, W)
    return tiles.permute(0, 3, 1, 4, 2, 5).reshape(B, C, num_tiles_h * H, num_tiles_w * W)

class ViTBackbone(nn.Module):
    def __init__(self, backbone_model, 
                model_img_input_size, conv_reduce=False, output_channels=256):
        super().__init__()
        
        self.vit = backbone_model
        self.conv_reduce = conv_reduce
        self.model_img_input_size = model_img_input_size
        
        # Freeze all parameters in the ViT model
        for param in self.vit.parameters():
            param.requires_grad = False

        # 1x1 convolution to adjust output channels to the desired size
        if self.conv_reduce:
            self.feature_adjust = nn.Conv2d(1024, output_channels, kernel_size=1) # HERE 1024 is HARDCODED !

    def _process_single_tile(self, x):
        """
        Process a single tile or small input directly through the ViT model.
        """
        # Patchify and add positional embeddings
        patch_embed = self.vit.patch_embed(x)  # Patchify image
        cls_token = self.vit.cls_token.expand(x.shape[0], -1, -1)  # Expand CLS token
        pos_embed = self.vit.pos_embed  # Positional embeddings

        x = torch.cat((cls_token, patch_embed), dim=1)  # Concatenate CLS token
        x = x + pos_embed  # Add positional embeddings

        # Forward pass through transformer blocks
        for block in self.vit.blocks:
            x = block(x)

        # Normalize and extract patch tokens
        x = self.vit.norm(x)
        patch_tokens = x[:, 1:, :]  # Exclude CLS token

        # Reshape patch tokens into spatial grid
        B, T, C = patch_tokens.shape
        grid_size = int(T ** 0.5)
        spatial_tokens = patch_tokens.view(B, grid_size, grid_size, C).permute(0, 3, 1, 2)  # (B, C, H, W)

        return spatial_tokens

    
    def forward(self, x):
        """
        Processes an image or tiled images through the ViT backbone.
        Automatically handles tiling and reconstruction for larger inputs.
        """
        # Check if tiling is needed
        B, C, H, W = x.shape
        if H % self.model_img_input_size != 0 or W % self.model_img_input_size != 0:
            raise ValueError(f"Input height and width must be multiples of {self.model_img_input_size}.")
        
        if H > self.model_img_input_size or W > self.model_img_input_size:
            # Tile the input
            tiles, num_tiles_h, num_tiles_w = tile_image(x, tile_size=self.model_img_input_size) # note: this works with squares for now !

            # Process each tile through the ViT backbone
            features = []
            for tile in tiles:
                tile = tile.unsqueeze(0)  # Add batch dimension
                features.append(self._process_single_tile(tile))

            # Concatenate and reconstruct the feature map
            features = torch.cat(features, dim=0)
            unified_features = reconstruct_feature_map(features, num_tiles_h, num_tiles_w)
        else:
            # Process single input directly
            unified_features = self._process_single_tile(x)
            
        if self.conv_reduce:
            self.feature_adjust(unified_features)  # Apply 1x1 convolution
        else:
            return unified_features # Return ViT output as is

class NamedViTBackbone(nn.Module):
    def __init__(self, 
                backbone_model,
                model_img_input_size,
                conv_reduce=False,
                output_channels=256):
        super().__init__()
        self.body = ViTBackbone(backbone_model, model_img_input_size, conv_reduce, output_channels) # Add the ViT backbone as "body"
        self.out_channels = output_channels  # Specify the output channels

    def forward(self, x):
        # Forward pass through the backbone
        features = self.body(x)
        if isinstance(features, torch.Tensor):  # Ensure features is a tensor
            features = {"0": features}  # Wrap it into a dictionary
        return features

class FixedSizeTransform(GeneralizedRCNNTransform):
    def __init__(self, tile_size, image_mean, image_std):
        # Use min_size=max_size=518 to prevent resizing
        super().__init__(min_size=tile_size, max_size=tile_size, image_mean=image_mean, image_std=image_std)

    def resize(self, image, target):
        # Override to bypass resizing
        return image, target

    def batch_images(self, images, size_divisible=32):
        # Override this to stop padding to multiples of 32
        max_size = tuple(max(s) for s in zip(*[img.shape[-2:] for img in images]))
        batch_shape = (len(images), 3, max_size[0], max_size[1])  # Do not pad to 32-multiples
        batched_imgs = images[0].new_full(batch_shape, 0)  # Keep original size
        for img, pad_img in zip(images, batched_imgs):
            pad_img[..., : img.shape[-2], : img.shape[-1]].copy_(img)
        return batched_imgs

def model_selection(config):
    """
    Select and return a pre-trained ViT model based on the input name or index.

    Parameters:
        config (str | int):
            If str, the name of the model to load.
            If int, the index of the model in the predefined list.

    Returns:
        timm.models.VisionTransformer: A Vision Transformer model.
    """
    # List of all possible model names
    model_names_vit = [
        "vit_large_patch16_224",
        "vit_small_patch14_dinov2.lvd142m",
        "vit_base_patch14_dinov2.lvd142m",
        "vit_large_patch14_dinov2.lvd142m"
    ]

    if isinstance(config, int):
        if config < 0 or config >= len(model_names_vit):
            raise ValueError(f"Index out of range. Valid indices: 0 to {len(model_names_vit) - 1}.")
        model_name = model_names_vit[config]
    elif isinstance(config, str):
        if config not in model_names_vit:
            raise ValueError(f"Model name not recognized. Choose from: {model_names_vit}.")
        model_name = config
    else:
        raise TypeError("Config must be a str or int.")

    # Load the model
    vit_backbone = timm.create_model(
        model_name,
        pretrained=True if "patch14" in model_name else False, # True,
        img_size=518 if "patch14" in model_name else 224,
        init_values=1e-5,
        num_classes=0  # Remove classifier nn.Linear
    )

    # Load pre-trained weights for specific models, if necessary
    if model_name == "vit_large_patch16_224":
        print('Loading uni weights..')
        vit_backbone.load_state_dict(
            torch.load("../training/vit_large_patch16_224.dinov2_uni_mass100k.pth", map_location="cpu"), strict=True
        )
    model_img_input_size = 518 if "patch14" in model_name else 224
    
    return vit_backbone, model_img_input_size




def detection_loop(DATALOADER, MODEL, DEVICE, score_threshold, nms_threshold):
    ## Detection loop: going through overlapping image patches then assembly final predictions

    # Initialize an empty dictionary to accumulate results
    accumulated_results = {
        'scores': [],
        'labels': [],
        'boxes': []
    }

    imgs = []
    print("Detection loop..")
    for images, x_coords, y_coords, img in tqdm(DATALOADER):
        images = images.to(DEVICE)  # Move images to the GPU
        x_coords = x_coords.to(DEVICE)
        y_coords = y_coords.to(DEVICE)

        # Forward pass (ensure to wrap it with 'torch.no_grad()' during inference to save memory and computations)
        with torch.no_grad():
            outputs = MODEL(images)
            results = filter_model_detections(outputs, score_threshold, DEVICE)
            
            # shift coordinates of bboxes !
            results['boxes'][:, 0] += x_coords  # xmin
            results['boxes'][:, 1] += y_coords  # ymin
            results['boxes'][:, 2] += x_coords  # xmax
            results['boxes'][:, 3] += y_coords  # ymax

            # save results into a huge list
            for key in accumulated_results:
                accumulated_results[key].append(results[key])

            imgs.append(img)
    
    # Concatenate all lists into single tensors - might fail if there are empty lists for boxes, so try numpy concat instead
    #for key in accumulated_results:
    #    accumulated_results[key] = torch.cat(accumulated_results[key], dim=0)

    accumulated_results['scores'] = torch.from_numpy( np.concatenate([ k.cpu().numpy() for k in accumulated_results['scores'] ]) )
    accumulated_results['labels'] = torch.from_numpy( np.concatenate([ k.cpu().numpy() for k in accumulated_results['labels'] ]) )
    accumulated_results['boxes'] = torch.from_numpy( np.concatenate([ k.cpu().numpy() for k in accumulated_results['boxes'] ]) )

    # shift back to proper origin ! ONLY IF NEEDED ! 
    accumulated_results['boxes'][:, 0] -= 0  # xmin
    accumulated_results['boxes'][:, 1] -= 0  # ymin
    accumulated_results['boxes'][:, 2] -= 0  # xmax
    accumulated_results['boxes'][:, 3] -= 0  # ymax

    detections = sv.Detections.from_transformers(transformers_results=accumulated_results).with_nms(threshold=nms_threshold)
    return detections


def prepare_detections_for_coco_evaluation(detections, image_id, cats_trained, cats_eval): #, fix_alnus_naming=False):
    """
    Prepare model predictions in COCO format with remapped category IDs for evaluation.
    
    Parameters:
    - predictions: Dictionary of predictions with image IDs and associated bounding boxes, scores, and labels.
    - cats_trained: Dictionary of trained categories as provided by the COCO annotations during training.
    - cats_eval: Dictionary of evaluation categories as provided by the COCO annotations for evaluation.
    
    Returns:
    - coco_formatted_predictions: List of predictions formatted for COCO evaluation with remapped category IDs.
    """
    
    # Step 0: Reorganize detections
    predictions = {
        image_id: {
            "boxes": torch.from_numpy(detections.xyxy),
            "scores": torch.from_numpy(detections.confidence),
            "labels": torch.from_numpy(detections.class_id)
        }
    }
    
    # Step 1: Create a mapping from trained category names to eval category IDs
    trained_name_to_id = {v["name"]: v["id"] for v in cats_trained.values()}
        
    # fix alnus glutinosa and incana as one
    #if fix_alnus_naming:
    #    trained_name_to_id['alnus_glutinosa'] = trained_name_to_id.pop('alnus_glu_inc')
    
    print(trained_name_to_id)
    eval_name_to_id = {v["name"]: v["id"] for v in cats_eval.values()}
    print(eval_name_to_id)

    # Build the mapping of trained category IDs to evaluation category IDs
    id_remap = {}
    for name, trained_id in trained_name_to_id.items():
        if name in eval_name_to_id:
            eval_id = eval_name_to_id[name]
            id_remap[trained_id] = eval_id
        else:
            print(f"Warning: Category '{name}' not found in eval categories.")

    # Step 2: Convert predictions to COCO format with remapped category IDs
    coco_formatted_predictions = []
    for img_id, prediction in predictions.items():
        boxes = prediction["boxes"].numpy()  # Bounding boxes in [x_min, y_min, x_max, y_max] format
        scores = prediction["scores"].numpy()  # Confidence scores
        labels = prediction["labels"].numpy()  # Original labels from training categories

        for box, score, label in zip(boxes, scores, labels):
            # Remap the label to match the eval categories
            remapped_label = id_remap.get(label, -1)  # Default to -1 if no matching category

            if remapped_label == -1:
                print(f"Warning: Label {label} not found in evaluation categories. Skipping this prediction.")
                continue  # Skip predictions without a valid remapping

            # Convert the box to COCO format [x_min, y_min, width, height]
            x_min, y_min, x_max, y_max = box
            width = x_max - x_min
            height = y_max - y_min

            # Append the COCO-formatted prediction
            coco_formatted_predictions.append({
                "image_id": img_id,
                "category_id": remapped_label,
                "bbox": [float(x_min), float(y_min), float(width), float(height)],
                "score": float(score)
            })

    return coco_formatted_predictions



## MAIN
if __name__ == "__main__":
    
    ## ARG handling
    
    # define arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_root_dir", type=str, required=True)
    parser.add_argument("--dataset_name", type=str, required=True) # sweden or hungary or mediterranean: dataset originally trained on 
    parser.add_argument("--img_x_size", type=int, required=True)
    parser.add_argument("--img_y_size", type=int, required=True)

    parser.add_argument("--test_dataset_name", type=str, required=True) # sweden or hungary or mediterranean: dataset tested on
    parser.add_argument("--test_image_path", type=str, required=True)
    
    parser.add_argument("--output_channels", type=int, required=True)
    parser.add_argument("--stainnorm_ref_img_path", type=str, required=False, default='')
    parser.add_argument("--score_threshold", type=float, required=False, default=0.75)
    parser.add_argument("--nms_threshold", type=float, required=False, default=0.3)
    parser.add_argument("--cuda_num", type=str, required=False, default='0')
    parser.add_argument("--num_classes", type=int, required=True)
    parser.add_argument("--test_json_path", type=str, required=True)
    parser.add_argument("--adjust_scale", type=int, required=False, default=0)

    model_names = [
                    "vit_large_patch16_224",  # uni
                    "vit_small_patch14_dinov2.lvd142m", # lvd
                    "vit_base_patch14_dinov2.lvd142m",  # lvd
                    "vit_large_patch14_dinov2.lvd142m", # lvd
                    "pytorch_FasterRCNN_coco_pretrained" # coco default model
                ]
    parser.add_argument("--model_num", type=int, choices=range(len(model_names)), required=True, 
                    help=f"Select model by index: {', '.join(f'{i}: {name}' for i, name in enumerate(model_names))}")

    # Parse arguments
    args = parser.parse_args()

    project_root_dir = args.project_root_dir
    dataset_name = args.dataset_name

    img_x_size = args.img_x_size
    img_y_size = args.img_y_size    

    test_dataset_name = args.test_dataset_name
    test_image_path = args.test_image_path
    
    output_channels = args.output_channels
    stainnorm_ref_img_path = args.stainnorm_ref_img_path
    score_threshold = args.score_threshold
    nms_threshold = args.nms_threshold
    
    cuda_num = args.cuda_num
    
    num_classes = args.num_classes # 2+1 or 11+1  or 8 + 1  # number of classes + background
    
    test_json_path = args.test_json_path

    model_num = args.model_num
    
    adjust_scale = args.adjust_scale

    # Define variables for inference
    device = torch.device(f'cuda:{cuda_num}') if torch.cuda.is_available() else torch.device('cpu')

    patching_root_dir = project_root_dir + f'patching_{test_dataset_name}_test/'
    patching_dir = patching_root_dir + os.path.basename(test_image_path).replace('_testregion.png', f'_x-{img_x_size}_y-{img_y_size}/')
    print('Patching directory:', patching_dir)
    files = np.array(sorted(os.listdir(patching_dir)))
    print('Patch files found:', len(files) )
    train_json_path = project_root_dir + f'cv_splits_{dataset_name}_x-{img_x_size}_y-{img_y_size}/cv_0/train.json'
    
    stainnorm = False
    # apply stainnorm
    if len(stainnorm_ref_img_path):
        median_image = np.load(stainnorm_ref_img_path)
        normalizer = MacenkoNormalizer() # Initialize the Macenko Normalizer
        normalizer.fit(np.array(median_image))
        stainnorm = True
    
    print('Doing stainnorm:', stainnorm)
    
    ## Model selection
    print('Selected model:', model_names[model_num])
    if model_num < 4:
    
        backbone_model, model_img_input_size = model_selection(model_num)
               
        # General model settings
                
        ## Directly use NamedViTBackbone without FPN
        vit_backbone = NamedViTBackbone(
                                        backbone_model=backbone_model,
                                        model_img_input_size=model_img_input_size,
                                        conv_reduce = False, # if needed, give an argument for it to be true
                                        output_channels=output_channels
                                        )

        # Define anchor sizes and aspect ratios for each feature map
        anchor_sizes = ((192,))  # Match the scale of feature maps '0' and 'pool'
        aspect_ratios = ((0.5, 1.0, 2.0),) * len(anchor_sizes)  # Same aspect ratios for both
        
        # Create a custom AnchorGenerator
        custom_anchor_generator = AnchorGenerator(sizes=anchor_sizes, aspect_ratios=aspect_ratios)

        # Initialize Faster R-CNN with the custom AnchorGenerator
        model = FasterRCNN(
            backbone=vit_backbone, # vit_fpn_backbone
            num_classes=num_classes, #len(TEST_DATASET.catIds) + 1,  # Example: number of classes + background,
            rpn_anchor_generator=custom_anchor_generator,
            #rpn_nms_thresh=rpn_nms_thresh, # may be set to other value !
        )
        #model.transform = FixedSizeTransform(tile_size=img_x_size, image_mean=image_mean, image_std=image_std) # override transform ! 
    
    elif model_num == 4:
        # Load a pre-trained Faster R-CNN model and adapt to current task
        model = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1)

        # Replace the classifier head with a new one
        num_classes = num_classes #len(TEST_DATASET.catIds) + 1  # number of classes + background
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

        model_img_input_size = img_x_size # this is the backbone input for this branch
    
    ## Locate data and define dataset and dataloader
    
    # Create the dataset
    dataset = CustomImageDataset(img_dir=patching_dir, normalizer=normalizer)

    # Create the DataLoader
    TEST_DATALOADER = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=2) # for now only supports batch size 1
    
    coco_train = COCO(train_json_path) # this contains info on how the model was trained
    
    ## Test ground truth processing

    # Load JSON data
    coco_full = COCO(test_json_path) # this contains every hand annotated image for the whole project !
    coco_filtered, image_id = process_ground_truth_labels(coco_full, test_image_path, adjust_scale=adjust_scale)
    
    ## CV aggregation loop
    accumulated_5fold = []
    for CURRENT_CV in range(5): # 5 folds
        
        if model_num < 4:
            # load normalizing factors to redefine imagenet weights - taken from backbone linear probing
            img_x_size_backbone = 896 # HARDCODED !
            img_y_size_backbone = 896 # HARDCODED !
            training_norm_calc_path = project_root_dir +\
                f'training_backbone_classifier_{dataset_name}/' +\
                f'normalization-mean-std_model-{model_names[model_num]}_size-{model_img_input_size}_tiles-x-{img_x_size_backbone}_y-{img_x_size_backbone}_{dataset_name}_cv-{CURRENT_CV}.npy'
            training_statistics = np.load(training_norm_calc_path)
            training_mean_norm = training_statistics[:3] / 255
            training_std_norm = training_statistics[3:] / 255
            print('Loaded training set statistics:', training_mean_norm, training_std_norm)
        
            model.transform = FixedSizeTransform(tile_size=img_x_size, image_mean=training_mean_norm, image_std=training_std_norm) # override transform ! 
        
        weights_full_path = project_root_dir + f'training_{dataset_name}/best_model-{model_names[model_num]}_size-{model_img_input_size}_tiles-x-{img_x_size}_y-{img_y_size}_{dataset_name}_cv-{CURRENT_CV}.pth'
        print(weights_full_path)
        model.load_state_dict(torch.load(weights_full_path, map_location='cpu'))
        model.to(device);
        model.eval();
        
        print('Test dataset size:', len(TEST_DATALOADER))
        detections = detection_loop(TEST_DATALOADER, model, device, score_threshold, nms_threshold)
        print(f'Found {len(detections)} of detections!')
        print('Predicted class distribution:', np.unique( detections.class_id, return_counts=True ))

        # prepare detections to do eval
        coco_formatted_detections = prepare_detections_for_coco_evaluation(detections, 
                                                                           image_id,
                                                                           coco_train.cats,
                                                                           coco_full.cats, 
                                                                           )
        print(coco_formatted_detections[:2])

        ## COCO JSON BBOX Evaluator

        # Load your COCO formatted ground truth data
        evaluator = CocoEvaluatorCustom(coco_gt=coco_filtered, iou_types=["bbox"])
        evaluator.coco_eval["bbox"].params.maxDets = [1, 10, 1000]

        # Update the evaluator
        evaluator.update(coco_formatted_detections)

        # Synchronize data (useful in distributed settings, safe to call in a single-process setup)
        evaluator.synchronize_between_processes()

        # Accumulate results
        evaluator.accumulate()

        # Summarize the results
        evaluator.summarize()

        accumulated_5fold.append(evaluator.coco_eval["bbox"].stats)
        print('\n\n', evaluator.coco_eval["bbox"].stats, '\n\n')

## Calculate statistics over 5 folds
results = np.array(accumulated_5fold)

# Calculate means and standard deviations across folds
mean_scores = results.mean(axis=0)
std_devs = results.std(axis=0)
standard_errors = std_devs / np.sqrt(len(accumulated_5fold))

# Calculate 95% confidence intervals
confidence_intervals = 1.96 * standard_errors

# Display results
for i, metric in enumerate(["AP @ IoU=0.50:0.95", "AP @ IoU=0.50", "AP @ IoU=0.75",
                            "AR @ IoU=0.50:0.95", "AR @ IoU=0.50", "AR @ IoU=0.75"]):
    print(f"{metric}: Mean = {mean_scores[i]:.3f}, SE = {standard_errors[i]:.3f}, "
          f"95% CI = [{mean_scores[i] - confidence_intervals[i]:.3f}, "
          f"{mean_scores[i] + confidence_intervals[i]:.3f}]")
    
    
print("\n")
# Headers and data for metrics
headers = [
    "AP @ IoU=0.50:0.95", "AP @ IoU=0.50", "AP @ IoU=0.75",
    "AR @ IoU=0.50:0.95", "AR @ IoU=0.50", "AR @ IoU=0.75"
]
mean_se_row = [f"{mean_scores[i]:.3f} ± {standard_errors[i]:.3f}" for i in range(len(headers))]
ci_row = [f"[{mean_scores[i] - confidence_intervals[i]:.3f}, {mean_scores[i] + confidence_intervals[i]:.3f}]" for i in range(len(headers))]

# Print formatted table
print(f"{'':<16}", '  '.join([f"{header:<20}" for header in headers]))
print(f"{'Mean ± SE':<16}", '  '.join([f"{value:<20}" for value in mean_se_row]))
print(f"{'95% CI':<16}", '  '.join([f"{ci:<20}" for ci in ci_row]))