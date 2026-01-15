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

# Argument parsing
import argparse



## CLASSES AND FUNCTIONS


# IMBALANCED LOADER !
class CocoDetection_data():
    
    def __init__(
        self, 
        raw_data_root_path: str,
        annotation_file_path: str,
        img_size_x: int,
        img_size_y: int,
        stainnorm: bool,
        transform = False,
    ):
        self.raw_data_root_path = raw_data_root_path
        self.annotation_file_path = annotation_file_path
        self.img_size_x = img_size_x
        self.img_size_y = img_size_y
        self.stainnorm = stainnorm

        # init coco object
        self.coco = COCO(self.annotation_file_path)

        # Print categories
        self.categories = self.coco.loadCats(self.coco.getCatIds())
        self.catIds = self.coco.getCatIds()
        print("Categories:", self.categories)
        
        # Print images
        self.images = self.coco.loadImgs(self.coco.getImgIds())
        self.num_images = len(self.images)
        print("Images:", self.num_images)
        
        # Print annotations
        self.annotations = self.coco.loadAnns(self.coco.getAnnIds())
        print("Annotations:", len(self.annotations))

        # Define augmentation pipeline
        self.augmentations = A.Compose([
            A.RandomResizedCrop(height=self.img_size_y, width=self.img_size_x, scale=(0.8, 1.0), p=0.25),
            A.HorizontalFlip(p=0.25),
            A.VerticalFlip(p=0.25),
            A.Affine(translate_percent=(0.1, 0.1), p=0.25),
            A.ElasticTransform(alpha=1, sigma=50, alpha_affine=50, p=0.1),
            A.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.1, p=0.25),
            A.RandomBrightnessContrast(p=0.25),
            A.CLAHE(p=0.1),
            A.Equalize(p=0.1),
            A.Sharpen(alpha=(0.0, 1.0), lightness=(0.5, 1.0), p=0.25),
            A.GaussianBlur(blur_limit=(5, 9), sigma_limit=(0.1, 3.0), p=0.25),
            A.ToGray(p=0.1),
            A.ISONoise(p=0.1),
            #A.Rotate(limit=10, p=0.25),
            ToTensorV2()
        ], bbox_params=A.BboxParams(format='coco', label_fields=['category_ids']))

        # Define augmentation pipeline
        self.no_augmentations = A.Compose([
            ToTensorV2()
        ], bbox_params=A.BboxParams(format='coco', label_fields=['category_ids']))
        
        self.transform = transform

        # Calculate the distribution of annotations per image
        self.annotation_counts = self._calculate_annotation_distribution()

        # Calculate the distribution of classes
        self.class_distribution = self._calculate_class_distribution()

    def _calculate_annotation_distribution(self):
        annotation_counts = []
        for img in self.images:
            annIds = self.coco.getAnnIds(imgIds=img['id'], catIds=self.catIds)
            annotation_counts.append(len(self.coco.loadAnns(annIds)))
        return annotation_counts

    def plot_annotation_distribution(self):
        plt.figure(figsize=(10, 6))
        plt.hist(self.annotation_counts, bins=range(max(self.annotation_counts) + 1), edgecolor='black')
        plt.title("Distribution of Number of Annotations per Image")
        plt.xlabel("Number of Annotations")
        plt.ylabel("Number of Images")
        plt.show()

    def _calculate_class_distribution(self):
        class_counter = Counter()
        for ann in self.annotations:
            class_counter[ann['category_id']] += 1
        return class_counter

    def plot_class_distribution(self):
        classes = [self.coco.cats[cat_id]['name'] for cat_id in self.class_distribution.keys()]
        counts = [self.class_distribution[cat_id] for cat_id in self.class_distribution.keys()]
        
        plt.figure(figsize=(12, 8))
        plt.bar(classes, counts, edgecolor='black')
        plt.title("Distribution of Classes")
        plt.xlabel("Class")
        plt.ylabel("Number of Annotations")
        plt.xticks(rotation=45)
        plt.show()
    
    def __len__(self):
        return self.num_images

    
    def __getitem__(self, idx):
        # query the image json part for current image
        img_json = self.coco.loadImgs(idx)[0]
        
        # assembly full path to load image
        current_img_abspath = os.path.join( self.raw_data_root_path, 
                                            img_json['Tile_info']['Scan_name'], 
                                            '_'.join(img_json['file_name'].split('_')[-3:]) )
        
        # here read image from disk as PIL then convert to numpy
        img = np.array(Image.open(current_img_abspath).convert('RGB'))

        # stainnorm
        if self.stainnorm:
            img = normalizer.transform(img)
        
        # get annotations assigned to the current image
        annIds = self.coco.getAnnIds(imgIds=img_json['id'], catIds=self.catIds)
        anns = self.coco.loadAnns(annIds)

        # prepare the bounding boxes, clip outlying boxes
        bboxes = []
        category_ids = []
        for ann in anns:
            x_min, y_min, width, height = ann['bbox']
            # Correct invalid bounding box values
            x_min = max(0, x_min)
            y_min = max(0, y_min)
            if (x_min + width) > img.shape[1]:
                width = img.shape[1] - x_min
            if (y_min + height) > img.shape[0]:
                height = img.shape[0] - y_min
            bboxes.append([x_min, y_min, width, height])
            category_ids.append(ann['category_id'] + 1 ) ## HERE SHIFT SINCE CLASS NUM SHOULD START FROM 1
        
        # prepare the annotations dictionary with transformed bboxes
        if self.transform:
            transforms_to_do = self.augmentations
        else:
            transforms_to_do = self.no_augmentations
        
        # apply augmentations or just normalize the image
        augmented = transforms_to_do(image=img, bboxes=bboxes, category_ids=category_ids)
        bboxes = augmented['bboxes']
        category_ids = augmented['category_ids']

        img_augmented =  torch.as_tensor(augmented['image'] / 255, dtype=torch.float32)

        # update annotations with transformed bounding boxes
        boxes_all = []
        labels_all = []
        for cat_id, bbox in zip(category_ids, bboxes):
            x_min, y_min, width, height = np.array(bbox).astype(int)

            boxes_all.append([x_min, y_min, x_min+width, y_min+height])
            labels_all.append(cat_id)

        # Convert bounding boxes to tensors and ensure they are in the correct format
        boxes_all = torch.as_tensor(boxes_all, dtype=torch.float32)
        labels_all = torch.as_tensor(labels_all, dtype=torch.int64)
        
        target = {
            'boxes': boxes_all,
            'labels': labels_all
        }
        
        return img_augmented, target


# BALANCED LOADER 
class CocoDetection_data_balanced():
    
    def __init__(self, 
                raw_data_root_path, 
                annotation_file_path,
                img_size_x: int,
                img_size_y: int,
                stainnorm: bool,
                transform=False,
                balance_classes=True,
                factor=1,
                seed=42):
        self.raw_data_root_path = raw_data_root_path
        self.annotation_file_path = annotation_file_path
        self.img_size_x = img_size_x
        self.img_size_y = img_size_y
        self.stainnorm = stainnorm
        
        self.transform = transform
        self.balance_classes = balance_classes
        self.seed = seed  # New seed argument
        self.factor = factor
        
        if seed is not None:
            self._set_seed(seed)
        
        self.coco = COCO(self.annotation_file_path)
        
        self.categories = self.coco.loadCats(self.coco.getCatIds())
        self.catIds = self.coco.getCatIds()
        self.images = self.coco.loadImgs(self.coco.getImgIds())
        self.annotations = self.coco.loadAnns(self.coco.getAnnIds())
        self.image_ids = self.coco.getImgIds()

        # Calculate class distribution and annotation counts before balancing
        self.annotation_counts = self._calculate_annotation_distribution()
        self.class_distribution = self._calculate_class_distribution()

        # Balance dataset
        if self.balance_classes:
            self._balance_dataset()

        # Recalculate for the balanced dataset
        self.balanced_annotation_counts = self._calculate_annotation_distribution()
        self.balanced_class_distribution = self._calculate_class_distribution()

        # Define augmentation pipeline
        self.augmentations = A.Compose([
            A.RandomResizedCrop(height=self.img_size_y, width=self.img_size_x, scale=(0.8, 1.0), p=0.25),
            A.HorizontalFlip(p=0.25),
            A.VerticalFlip(p=0.25),
            A.Affine(translate_percent=(0.1, 0.1), p=0.25),
            A.ElasticTransform(alpha=1, sigma=50, alpha_affine=50, p=0.1),
            A.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.1, p=0.25),
            A.RandomBrightnessContrast(p=0.25),
            A.CLAHE(p=0.1),
            A.Equalize(p=0.1),
            A.Sharpen(alpha=(0.0, 1.0), lightness=(0.5, 1.0), p=0.25),
            A.GaussianBlur(blur_limit=(5, 9), sigma_limit=(0.1, 3.0), p=0.25),
            A.ToGray(p=0.1),
            A.ISONoise(p=0.1),
            #A.Rotate(limit=10, p=0.25),
            ToTensorV2()
        ], bbox_params=A.BboxParams(format='coco', label_fields=['category_ids']))

        # Define augmentation pipeline
        self.no_augmentations = A.Compose([
            ToTensorV2()
        ], bbox_params=A.BboxParams(format='coco', label_fields=['category_ids']))
        
        self.transform = transform

    def _set_seed(self, seed):
        """Set random seed for reproducibility."""
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        print(f"Random seed set to {seed}")
        

    def _calculate_annotation_distribution(self):
        """Calculate the number of annotations per image."""
        annotation_counts = []
        for img_id in self.image_ids:
            annIds = self.coco.getAnnIds(imgIds=img_id, catIds=self.catIds)
            annotation_counts.append(len(self.coco.loadAnns(annIds)))
        return annotation_counts

    
    def plot_annotation_distribution(self, balanced=False):
        """Plot the distribution of the number of annotations per image."""
        data = self.balanced_annotation_counts if balanced else self.annotation_counts
        title_suffix = " (Balanced)" if balanced else " (Original)"
        
        plt.figure(figsize=(10, 6))
        plt.hist(data, bins=range(max(data) + 1), edgecolor='black')
        plt.title(f"Distribution of Number of Annotations per Image{title_suffix}")
        plt.xlabel("Number of Annotations")
        plt.ylabel("Number of Images")
        plt.show()

    
    def _calculate_class_distribution(self):
        """Calculate the class distribution across all annotations."""
        class_counter = Counter()
        for img_id in self.image_ids:
            annIds = self.coco.getAnnIds(imgIds=img_id, catIds=self.catIds)
            anns = self.coco.loadAnns(annIds)
            for ann in anns:
                class_counter[ann['category_id']] += 1
        return class_counter

    
    def plot_class_distribution(self, balanced=False):
        """Plot the distribution of class occurrences in annotations."""
        data = self.balanced_class_distribution if balanced else self.class_distribution
        title_suffix = " (Balanced)" if balanced else " (Original)"

        classes = [self.coco.cats[cat_id]['name'] for cat_id in data.keys()]
        counts = [data[cat_id] for cat_id in data.keys()]
        
        plt.figure(figsize=(12, 8))
        plt.bar(classes, counts, edgecolor='black')
        plt.title(f"Distribution of Classes in Annotations{title_suffix}")
        plt.xlabel("Class")
        plt.ylabel("Number of Annotations")
        plt.xticks(rotation=45)
        plt.show()

    
    def _balance_dataset(self):
        """
        Strictly balance the dataset by ensuring each class contributes an equal number
        of images and annotations.
        
        Args:
            factor (int): Multiplier for the smallest class size.
        """
        factor=self.factor
        class_to_images = defaultdict(list)
        class_to_annotations = defaultdict(list)
        
        for ann in self.annotations:
            class_to_images[ann['category_id']].append(ann['image_id'])
            class_to_annotations[ann['category_id']].append(ann)
        
        # Determine the minimum number of images available for any class
        min_class_size = min(len(imgs) for imgs in class_to_images.values())
        target_class_size = int(factor * min_class_size)
        
        balanced_annotations = []
        balanced_image_ids = set()

        for class_id, annotations in class_to_annotations.items():
            image_ids_for_class = class_to_images[class_id]

            # Strictly limit the number of images for each class
            if len(image_ids_for_class) > target_class_size:
                sampled_image_ids = random.sample(image_ids_for_class, target_class_size)
            else:
                sampled_image_ids = image_ids_for_class
            
            # Collect only annotations belonging to the selected images
            filtered_annotations = [
                ann for ann in annotations if ann['image_id'] in sampled_image_ids
            ]
            
            # Update balanced lists
            balanced_annotations.extend(filtered_annotations)
            balanced_image_ids.update(sampled_image_ids)
        
        # Update internal state
        self.image_ids = list(balanced_image_ids)
        self.annotations = balanced_annotations
        self.num_images = len(self.image_ids)
        
        print(f"Balanced Dataset: {self.num_images} images, {len(self.annotations)} annotations (factor={factor})")


    def __len__(self):
        return self.num_images

    def __getitem__(self, idx):
        # Load image and annotations logic
        img_id = self.image_ids[idx]
        img_json = self.coco.loadImgs(img_id)[0]
        
        current_img_abspath = os.path.join(
            self.raw_data_root_path, 
            img_json['Tile_info']['Scan_name'], 
            '_'.join(img_json['file_name'].split('_')[-3:])
        )

        # here read image from disk as PIL then convert to numpy
        img = np.array(Image.open(current_img_abspath).convert('RGB'))

        # stainnorm
        if self.stainnorm:
            img = normalizer.transform(img)

        annIds = self.coco.getAnnIds(imgIds=img_id, catIds=self.catIds)
        anns = self.coco.loadAnns(annIds)
        
        bboxes = []
        category_ids = []
        for ann in anns:
            x_min, y_min, width, height = ann['bbox']
            x_min = max(0, x_min)
            y_min = max(0, y_min)
            width = min(img.shape[1] - x_min, width)
            height = min(img.shape[0] - y_min, height)
            bboxes.append([x_min, y_min, width, height])
            category_ids.append(ann['category_id'] + 1)  # Shift category IDs

        transforms_to_do = self.augmentations if self.transform else self.no_augmentations
        augmented = transforms_to_do(image=img, bboxes=bboxes, category_ids=category_ids)

        img_augmented = torch.as_tensor(augmented['image'] / 255, dtype=torch.float32)
        boxes_all = torch.as_tensor(
            [[x, y, x + w, y + h] for x, y, w, h in augmented['bboxes']], dtype=torch.float32
        )
        labels_all = torch.as_tensor(augmented['category_ids'], dtype=torch.int64)

        target = {'boxes': boxes_all, 'labels': labels_all}
        return img_augmented, target


def collate_fn(batch):
    return tuple(zip(*batch))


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
            torch.load("vit_large_patch16_224.dinov2_uni_mass100k.pth", map_location="cpu"), strict=True
        )

    model_img_input_size = 518 if "patch14" in model_name else 224
    
    return vit_backbone, model_img_input_size


## MAIN
if __name__ == "__main__":
    
    ## ARG handling
    
    # define arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_root_dir", type=str, required=True)
    parser.add_argument("--dataset_name", type=str, required=True) # sweden or hungary or mediterranean
    parser.add_argument("--img_x_size", type=int, required=True)
    parser.add_argument("--img_y_size", type=int, required=True)
    parser.add_argument("--cuda_num", type=str, required=False, default='0')
    parser.add_argument("--cv", type=str, required=False, default='0')
    parser.add_argument("--lr", type=float, required=False, default=1e-4)
    parser.add_argument("--num_epochs", type=int, required=False, default=25)
    parser.add_argument("--batch_size", type=int, required=False, default=16)
    parser.add_argument("--output_channels", type=int, required=True)
    parser.add_argument("--stainnorm_ref_img_path", type=str, required=False, default='')
    parser.add_argument("--factor", type=float, required=False, default=1)
    
    parser.add_argument("--rpn_nms_thresh", type=float, required=False, default=0.7) # comes from pytorch implementation
    parser.add_argument("--rpn_fg_iou_thresh", type=float, required=False, default=0.7) # comes from pytorch implementation
    parser.add_argument("--save_intermediate_ckps", type=int, required=False, default=0) # use this int as a frequency of saving
    parser.add_argument("--anchor_size_vit_backbone", type=int, required=False, default=192)
    
    # hyperparam search args
    parser.add_argument("--experiment_id", type=str, required=False)
    parser.add_argument("--hyperparam_search", type=bool, required=False, default=False)    
    # end of hyperparam search args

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
    
    patching_root_dir = project_root_dir + f'patching_{dataset_name}/'
    annotation_root_dir = project_root_dir + f'cv_splits_curated_{dataset_name}_x-{img_x_size}_y-{img_y_size}/' ### HARCODED CURATED !!! 
    
    cuda_num = args.cuda_num
    current_cv = args.cv
    lr = args.lr
    num_epochs = args.num_epochs
    batch_size = args.batch_size
    output_channels = args.output_channels
    factor = args.factor
    
    model_num = args.model_num
    
    rpn_nms_thresh = args.rpn_nms_thresh
    rpn_fg_iou_thresh = args.rpn_fg_iou_thresh

    stainnorm_ref_img_path = args.stainnorm_ref_img_path
    
    save_intermediate_ckps = args.save_intermediate_ckps
    anchor_size_vit_backbone = args.anchor_size_vit_backbone
    experiment_id = args.experiment_id
    hyperparam_search = args.hyperparam_search
    
    if hyperparam_search:
        output_folder = project_root_dir + f'training_hyperparameter_seach_{dataset_name}/{experiment_id}/'
    else:
        output_folder = project_root_dir + f'training_curated_{dataset_name}/' ### HARCODED CURATED !!! 
        
    os.makedirs(output_folder, exist_ok=True)

    annotation_location = annotation_root_dir+f'cv_{current_cv}/'
    print('Reading annotations from:', annotation_location)
    print('Output folder:', output_folder)

    device = torch.device(f'cuda:{cuda_num}') if torch.cuda.is_available() else torch.device('cpu')

    stainnorm = False
    # apply stainnorm
    if len(stainnorm_ref_img_path):
        median_image = np.load(stainnorm_ref_img_path)
        normalizer = MacenkoNormalizer() # Initialize the Macenko Normalizer
        normalizer.fit(np.array(median_image))
        stainnorm = True
        
    print('Doing stainnorm:', stainnorm)
    
    ## Locate data and define dataset and dataloader
    print('\n\nValidation dataset:')
    VAL_DATASET = CocoDetection_data(
        raw_data_root_path=patching_root_dir,
        annotation_file_path=annotation_location+'val.json',
        img_size_x=img_x_size,
        img_size_y=img_y_size,
        stainnorm=stainnorm,
        transform=False)

    # load normalizing factors to redefine imagenet weights - taken from calculation on the training set
    training_norm_calc_path = project_root_dir +\
        f'training_objdet_normalization_{dataset_name}/' +\
        f'normalization-mean-std_model_tiles-x-{img_x_size}_y-{img_y_size}_{dataset_name}.npy'
    training_statistics = np.load(training_norm_calc_path)
    training_mean_norm = training_statistics[:3] / 255
    training_std_norm = training_statistics[3:] / 255
    print('Loaded training set statistics:', training_mean_norm, training_std_norm)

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
        anchor_sizes = ((anchor_size_vit_backbone,))  # Match the scale of feature maps '0' and 'pool'
        aspect_ratios = ((0.5, 1.0, 2.0),) * len(anchor_sizes)  # Same aspect ratios for both
        
        # Create a custom AnchorGenerator
        custom_anchor_generator = AnchorGenerator(sizes=anchor_sizes, aspect_ratios=aspect_ratios)

        # Initialize Faster R-CNN with the custom AnchorGenerator
        model = FasterRCNN(
            backbone=vit_backbone, # vit_fpn_backbone, 
            num_classes=len(VAL_DATASET.catIds) + 1,  # Example: number of classes + background,
            rpn_anchor_generator=custom_anchor_generator,
            rpn_nms_thresh=rpn_nms_thresh,
        )
    
    elif model_num == 4:
        # Load a pre-trained Faster R-CNN model and adapt to current task
        model = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1, trainable_backbone_layers=0)

        # Replace the classifier head with a new one
        num_classes = len(VAL_DATASET.catIds) + 1  # number of classes + background
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
        
        # Modify parameters
        model.rpn.nms_thresh = rpn_nms_thresh  # Adjust NMS threshold for RPN
        model.rpn.proposal_matcher.high_threshold = rpn_fg_iou_thresh  # Adjust IoU threshold for foreground proposals

        model_img_input_size = img_x_size # this is the backbone input for this branch
    
    # change normalization for both ViT and ResNet50 bacbkones
    model.rpn.proposal_matcher.high_threshold = rpn_fg_iou_thresh
    model.transform = FixedSizeTransform(tile_size=img_x_size, image_mean=training_mean_norm, image_std=training_std_norm) # override transform ! 
    model.to(device);

    # Define the optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    ## Training loop

    VAL_DATALOADER = DataLoader(VAL_DATASET, batch_size=batch_size, shuffle=False, collate_fn=collate_fn, num_workers=8)

    best_val_metric = float("-inf")  # Track the best validation metric (e.g., mAP or recall)
    val_metric_all = []
    stats_all = []
    best_model_wts = None

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0

        # Training step
        print("\n\nCurrent training dataset:")
        TRAIN_DATASET = CocoDetection_data_balanced(
            raw_data_root_path=patching_root_dir,
            annotation_file_path=annotation_location+'train.json',
            img_size_x=img_x_size,
            img_size_y=img_y_size,
            stainnorm=stainnorm, # stain normalization
            transform=True, # augmentations
            factor=factor, # downscale for smaller epochs
            seed=int(np.pi*np.e*epoch//2+1)) # randomize
        TRAIN_DATALOADER = DataLoader(TRAIN_DATASET, batch_size=batch_size, shuffle=True, collate_fn=collate_fn, num_workers=8)
        
        for imgs, ts in tqdm(TRAIN_DATALOADER, desc=f"Training Epoch {epoch+1}/{num_epochs}"):
            imgs_device = [img.to(device) for img in imgs]
            ts_device = [{k: v.to(device) for k, v in t.items()} for t in ts]
            
            optimizer.zero_grad()
            
            try:
                # Forward pass
                loss_dict = model(imgs_device, ts_device)
                losses = sum(loss for loss in loss_dict.values())
                losses.backward()
                optimizer.step()
                running_loss += losses.item()
            except AssertionError as e:
                print('Error in training loop:', e)
                continue

        train_loss = running_loss / len(TRAIN_DATALOADER)
        print(f"Epoch [{epoch+1}/{num_epochs}], Training Loss: {train_loss:.4f}")


        ## Validation step
        model.eval()

        # containers for eval
        true_data = {
            "images": [],
            "annotations": [],
            "categories": VAL_DATASET.categories  # [{"id": 1, "name": "object"}]
        }
        predicted_data = []

        # variables for coco json
        image_id_counter = 0  # Unique ID counter for images across all batches
        annotation_id_counter = 0  # Unique ID counter for annotations
        
        with torch.no_grad():
            for imgs, ts in tqdm(VAL_DATALOADER, desc="Validation"):
                imgs_device = [img.to(device) for img in imgs]
        
                # Assign unique IDs for each image (patch) in the batch
                image_ids_batch = list(range(image_id_counter, image_id_counter + len(imgs)))
                image_id_counter += len(imgs)
                
                # Populate image info for true_data and predicted_data
                for img_id in image_ids_batch:
                    true_data["images"].append({"id": img_id, "width": img_x_size, "height": img_y_size})
        
                # Ground truth annotations collection
                for img_id, target in zip(image_ids_batch, ts):
                    boxes = target["boxes"].cpu().numpy()  # Ground truth boxes
                    labels = target["labels"].cpu().numpy()  # Ground truth labels
        
                    for box, label in zip(boxes, labels):
                        true_data["annotations"].append({
                            "id": annotation_id_counter,
                            "image_id": img_id,
                            "category_id": int(label),
                            "bbox": [
                                float(box[0]),
                                float(box[1]),
                                float(box[2] - box[0]),  # width
                                float(box[3] - box[1])   # height
                            ],
                            "area": float((box[2] - box[0]) * (box[3] - box[1])),
                            "iscrowd": 0
                        })
                        annotation_id_counter += 1
        
                # Model predictions collection
                outputs = model(imgs_device)
        
                for img_id, output in zip(image_ids_batch, outputs):
                    pred_boxes = output["boxes"].cpu().numpy()  # Predicted bounding boxes
                    pred_scores = output["scores"].cpu().numpy()  # Confidence scores
                    pred_labels = output["labels"].cpu().numpy()  # Predicted labels
                                    
                    # Apply confidence threshold filtering
                    if epoch < 5:
                        high_conf_indices = pred_scores >= 0.05 # confidence_threshold for warmup
                    else:
                        high_conf_indices = pred_scores >= 0.5 # confidence_threshold
                
                    # Filter predictions
                    filtered_boxes = pred_boxes[high_conf_indices]
                    filtered_scores = pred_scores[high_conf_indices]
                    filtered_labels = pred_labels[high_conf_indices]
                
                    for box, score, label in zip(filtered_boxes, filtered_scores, filtered_labels):
                        predicted_data.append({
                            "image_id": img_id,
                            "category_id": int(label),  # Assuming category is single-class; change if needed
                            "bbox": [
                                float(box[0]),             # x_min
                                float(box[1]),             # y_min
                                float(box[2] - box[0]),    # width
                                float(box[3] - box[1])     # height
                            ],
                            "score": float(score)
                        })
        
            # COCO evaluation
            # Suppress output from init and eval
            with io.StringIO() as buf, redirect_stdout(buf):
                # parse true into coco json
                coco_gt = COCO()
                coco_gt.dataset = true_data
                coco_gt.createIndex()

                # init evaluator with true boxes and labels
                #evaluator = CocoEvaluator(coco_gt=coco_gt, iou_types=["bbox"])
                evaluator = CocoEvaluatorCustom(coco_gt=coco_gt, iou_types=["bbox"])
                
                # update with predicted boxes and labels
                evaluator.update(predicted_data)
                evaluator.synchronize_between_processes()
                evaluator.accumulate()
                evaluator.summarize()
            
            # access metrics from the `coco_eval` attribute for bounding boxes
            if "bbox" in evaluator.coco_eval:
                bbox_eval = evaluator.coco_eval["bbox"]
                stats = bbox_eval.stats  # stats should now be available
                mAP_50_95 = stats[0]
        
                val_metric = mAP_50_95 # validation metric to track
                val_metric_all.append(val_metric)
                stats_all.append(stats)
            else:
                print('ERROR!')
                break
            
            # save model after each epoch:
            print(f"Epoch [{epoch+1}/{num_epochs}], Validation mAP: {val_metric:.4f}")
            if save_intermediate_ckps and ((epoch+1) % save_intermediate_ckps == 0):
                torch.save(model.state_dict(), output_folder+\
                    f"epoch-{epoch:03}_model-{model_names[model_num]}_size-{model_img_input_size}_tiles-x-{img_x_size}_y-{img_y_size}_{dataset_name}_cv-{current_cv}_valmap-{val_metric:.4f}.pth")
            
            # Save the best model based on mAP
            if val_metric > best_val_metric:
                best_val_metric = val_metric
                best_model_wts = model.state_dict()
        
    # Load and save the best model after training, summarize validation stats
    model.load_state_dict(best_model_wts)
    stats_all = np.array(stats_all)

    torch.save(best_model_wts, f"{output_folder}best_model-{model_names[model_num]}_size-{model_img_input_size}_tiles-x-{img_x_size}_y-{img_y_size}_{dataset_name}_cv-{current_cv}.pth")
    np.save(f"{output_folder}validation_stats_model-{model_names[model_num]}_size-{model_img_input_size}_tiles-x-{img_x_size}_y-{img_y_size}_{dataset_name}_cv-{current_cv}.npy", stats_all)
    print("Training complete. Best model saved based on validation mAP.")