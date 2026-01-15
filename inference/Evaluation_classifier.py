# Copyright 2025 András Biricz. Licensed under the Apache License, Version 2.0.

# Restrict CPU usage to specific threads
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

# System and I/O
import sys
import io
import json
import argparse  # Argument parsing
import warnings
from collections import defaultdict, Counter
from contextlib import redirect_stdout

# Add custom path
sys.path.append('../coco_eval_004/')

# Data handling and processing
import random
import re
import numpy as np
import pickle
import pandas as pd
from sklearn.preprocessing import LabelBinarizer, LabelEncoder
from sklearn.metrics import f1_score, precision_recall_curve, classification_report

# PyTorch and deep learning
import torch
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision import transforms
#from torchvision.io import read_image
#from torchvision.models import resnet50, ResNet50_Weights
#from torchvision import models as torchvision_models
#from torch.optim import lr_scheduler
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FasterRCNN_ResNet50_FPN_V2_Weights

# Visualization
import matplotlib.pyplot as plt
from PIL import Image
from tqdm import tqdm
import cv2
import skimage.io as skio
import albumentations as A
#from albumentations.pytorch import ToTensorV2

# COCO and evaluation tools
from pycocotools.coco import COCO
#from coco_eval import CocoEvaluator, CocoEvaluatorCustom

# Stain normalization
from tiatoolbox.tools.stainnorm import MacenkoNormalizer

# Transformers and pretrained models
import timm
#from transformers import AutoModel, AutoImageProcessor

from sklearn.metrics import classification_report
import numpy as np

# Custom path for external modules
sys.path.append('../coco_eval_004/')

# Configuration
Image.MAX_IMAGE_PIXELS = None  # Disable PIL image size restrictions
warnings.filterwarnings("ignore")  # Ignore warnings


## CLASSES AND FUNCTIONS
### DATASET ASSEMBLY RELATED FUNCTIONS 

def collect_centroids_and_patches(image_directory, coco_data):

    centroids_and_patches = []
    
    # Define the maximum side length of the square to extract
    square_size = 224  # e.g., 100x100 pixels
    
    for annotation in tqdm(coco_data['annotations']):
        image_id = annotation['image_id']
        category_id = annotation['category_id']
        
        x_min, y_min, width, height = annotation['bbox']
        x_center = x_min + width / 2
        y_center = y_min + height / 2
        
        # Load the image associated with this annotation
        image_path = f"{image_directory}{coco_data['images'][image_id]['Tile_info']['Scan_name']}/{'_'.join( (coco_data['images'][image_id]['file_name']).split('_')[-3:] ) }"  # Adjust format as needed
        image = Image.open(image_path)
        
        # Calculate top-left corner of the square
        if width < square_size:
            left = int(x_center - width / 2)
        else:
            left = int(x_center - square_size / 2)
            width = square_size
    
        if height < square_size:
            top = int(y_center - height / 2)
        else:
            top = int(y_center - square_size / 2) 
            height = square_size
        
        # Correct coordinates to stay within the image boundaries
        left = max(0, left)
        top = max(0, top)
        right = min(image.width, left + width)
        bottom = min(image.height, top + height)
        
        # Extract the region
        patch = image.crop((left, top, right, bottom))
    
        if patch.width > square_size:
            print(patch.width)
        if patch.height > square_size:
            print(patch.height)
                
        # Store centroid and patch info
        centroids_and_patches.append({
            'image_id': image_id,
            'category_id': category_id,
            'annotation_id': annotation['id'],
            'centroid': (x_center, y_center),
            'patch':  patch #f"patches/{image_id}_{annotation['id']}_patch.jpg"
        })
    
    return centroids_and_patches


def collect_centroids_and_patches_ext_test(images_all, coco_data, selected_img=0, upscaling=1, square_size=224):
    
    centroids_and_patches = []
    
    print('Ext test processing..')
    for annotation in tqdm(coco_data['annotations']):
        image_id = annotation['image_id']

        if image_id == selected_img:
            category_id = annotation['category_id']
            
            x_min, y_min, width, height = annotation['bbox']
            x_min, y_min, width, height = upscaling*x_min, upscaling*y_min, upscaling*width, upscaling*height
            
            x_center = x_min + width / 2
            y_center = y_min + height / 2
            
            image = images_all[image_id]
            image_width = image.width * upscaling
            image_height = image.height * upscaling
            
            # Calculate top-left corner of the square
            if width < square_size:
                left = int(x_center - width / 2)
            else:
                #print('w:', width)
                left = int(x_center - square_size / 2)
                width = square_size
        
            if height < square_size:
                top = int(y_center - height / 2)
            else:
                #print('h:', height)
                top = int(y_center - square_size / 2) 
                height = square_size
            
            # Correct coordinates to stay within the image boundaries
            left = max(0, left)
            top = max(0, top)
            right = min(image_width, left + width)
            bottom = min(image_height, top + height)
            
            # Extract the region
            patch = image.crop((left, top, right, bottom))
        
            if patch.width > square_size:
                print(patch.width)
            if patch.height > square_size:
                print(patch.height)
            
            # Store centroid and patch info
            centroids_and_patches.append({
                'image_id': image_id,
                'category_id': category_id,
                'annotation_id': annotation['id'],
                'centroid': (x_center, y_center),
                'patch':  patch
            })
            
    return centroids_and_patches


def pad_image_to_size(img, target_width=224, target_height=224, background_color=(255, 255, 255)):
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

def give_back_padded_dataset(centroids_and_patches, max_width=224, max_height=224, stainnorm=True):
    # Assuming centroids_and_patches is already defined and contains paths to the images
    patches_all = []
    labels_all = []
    print('Padding and stainnorming patches..')
    for item in tqdm(centroids_and_patches):
        # Load the image
        img = item['patch']
        label = item['category_id']
        # Pad the image if it is smaller than 100x100
        if img.width < max_width or img.height < max_height:
            img = pad_image_to_size(img, target_height=max_height, target_width=max_width)
        # Convert the image to a numpy array and append to the list

        if stainnorm:
            # stainnorm every image
            try:
                img = normalizer.transform(np.array(img))
            except ValueError and RuntimeWarning and NameError:
                img = img  # Skip in case of ValueError (overflow)
        
        patches_all.append(np.array(img))
        labels_all.append(label)
    
    # Convert list of arrays to a single numpy array
    patches_all = np.array(patches_all)
    labels_all = np.array(labels_all)
    
    return patches_all, labels_all


### TRAINING RELATED FUNCTIONS 

def create_subset(labels, minority_class_ratio=1.0, rnd_seed=38, sampling='balanced'):
    # set random seed as given
    np.random.seed(rnd_seed)
    test_local_idx = []
    class_occurence = np.array(list(dict( Counter(labels) ).values()))[ np.argsort(list(dict( Counter(labels) ).keys()))]
    
    # calc class weights
    
    if sampling == 'sqrt': 
        sqrt_class_occurence = np.sqrt(class_occurence)
        class_weights = (sqrt_class_occurence / sqrt_class_occurence.sum()).astype(np.float32)
    
    elif sampling == 'balanced':
        class_weights = ( class_occurence / class_occurence.sum() ).astype(np.float32)
    
    else:
        print('Choose valid sampling method to deal with class imbalance!')
    
    #class_weights_dict = dict( zip( np.arange(class_weights.shape[0]), class_weights ))
   
    nr_class_test = int(labels.shape[0]*np.min(class_weights)*minority_class_ratio)

    for s in np.unique(labels): #loop over labels
        s_idx = np.arange(labels.shape[0])[labels == s]
        rnd_idx = np.random.permutation(s_idx.shape[0])
        test_local_idx.append(s_idx[rnd_idx[:nr_class_test]])

    # aggregate all the balanced subset's indices
    test_idx = np.concatenate(test_local_idx)
    
    random.Random(23).shuffle(test_idx) # shuffle otherwise lables are ordered
    
    # other indices not in balanced set will be the rest
    train_idx = np.arange(labels.shape[0])[~np.in1d(np.arange(labels.shape[0]), test_idx)]
    
    return train_idx, test_idx

class CollectionsDataset(Dataset):
    def __init__(self,
                 data,
                 labels,
                 num_classes, 
                 transform=None):
        self.data = data
        self.labels = labels
        self.transform = transform
        self.num_classes = num_classes

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        image = self.data[idx]
        label = self.labels[idx]
        
        if self.transform:
            image = self.transform(image)

        return {'image': image,
                'label': label
                }

def map_coco_categories(training_cats, test_cats):
    """
    Maps category IDs from the training dataset to the external test dataset based on category names.
    
    Args:
    - training_cats (dict): COCO training dataset categories (training.cats).
    - test_cats (dict): COCO external test dataset categories (ext_test.cats).
    
    Returns:
    - dict: A mapping from training category IDs to test category IDs.
    """
    eval_map = {}

    for train_id, train_cat in training_cats.items():
        train_name = train_cat['name']
        # Find corresponding category in test cats
        test_id = next((test_id for test_id, test_cat in test_cats.items() if test_cat['name'] == train_name), None)
        eval_map[train_id] = test_id  # Map training ID to test ID (or None if no match found)
    
    return eval_map

    # Function to evaluate metrics for a dataset
def evaluate(loader, model, data_size, eval_map=None):
    total = 0
    correct = 0
    running_loss = 0
    all_labels = []
    all_predictions = []
    
    with torch.no_grad():
        for d in tqdm(loader):
            inputs = d["image"]
            labels = d["label"]
            
            if eval_map:
                labels = torch.tensor([eval_map[label.item()] for label in labels], device=device)
            
            inputs = inputs.to(device, dtype=torch.float)
            labels = labels.to(device, dtype=torch.long)
            
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            running_loss += criterion(outputs, labels).item() * inputs.size(0)
            
            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predicted.cpu().numpy())
    
    accuracy = 100 * correct / total
    loss = running_loss / data_size
    #print(all_predictions)
    class_report = classification_report(all_labels, all_predictions, output_dict=True)
    #print(classification_report(all_labels, all_predictions))
    
    return loss, accuracy, class_report, all_predictions, all_labels

def eval_model(x_test, y_test,
               x_ext_test, y_ext_test,
               model,
               val_transform,
               NUM_CLASSES,
               eval_map_reverse,
               batch_size):
    metrics = {}
    
    # Prepare test dataset and loader
    test_dataset = CollectionsDataset(data=x_test,
                                      labels=y_test,
                                      num_classes=NUM_CLASSES,
                                      transform=val_transform)
    test_dataset_loader = torch.utils.data.DataLoader(test_dataset,
                                                      batch_size=batch_size,
                                                      shuffle=True,
                                                      num_workers=4)
    
    # Prepare external test dataset and loader
    ext_test_dataset = CollectionsDataset(data=x_ext_test,
                                          labels=y_ext_test,
                                          num_classes=NUM_CLASSES,
                                          transform=val_transform)
    ext_test_dataset_loader = torch.utils.data.DataLoader(ext_test_dataset,
                                                          batch_size=batch_size,
                                                          shuffle=True,
                                                          num_workers=4)
    
    # Evaluate on test set
    print("Evaluating on Test Set...")
    loss_test, acc_test, report_test, predictions_, labels_ = evaluate(test_dataset_loader, model, len(x_test))
    metrics["test"] = {
        "loss": loss_test,
        "accuracy": acc_test,
        "precision": report_test["weighted avg"]["precision"],
        "recall": report_test["weighted avg"]["recall"],
        "f1_score": report_test["weighted avg"]["f1-score"],
        "labels": labels_,
        "predictions": predictions_
    }
    
    # Evaluate on external test set
    print("Evaluating on External Test Set...")
    loss_ext_test, acc_ext_test, report_ext_test, predictions_ext_, labels_ext_ = evaluate(ext_test_dataset_loader, model, len(x_ext_test), eval_map_reverse)
    metrics["external_test"] = {
        "loss": loss_ext_test,
        "accuracy": acc_ext_test,
        "precision": report_ext_test["weighted avg"]["precision"],
        "recall": report_ext_test["weighted avg"]["recall"],
        "f1_score": report_ext_test["weighted avg"]["f1-score"],
        "labels": labels_ext_,
        "predictions": predictions_ext_
    }
    
    # Print results
    print(f"Test Set Metrics: Loss = {metrics['test']['loss']:.4f}, Accuracy = {metrics['test']['accuracy']:.2f}%, "
          f"Precision = {metrics['test']['precision']:.4f}, Recall = {metrics['test']['recall']:.4f}, "
          f"F1-Score = {metrics['test']['f1_score']:.4f}")
    
    print(f"External Test Set Metrics: Loss = {metrics['external_test']['loss']:.4f}, Accuracy = {metrics['external_test']['accuracy']:.2f}%, "
          f"Precision = {metrics['external_test']['precision']:.4f}, Recall = {metrics['external_test']['recall']:.4f}, "
          f"F1-Score = {metrics['external_test']['f1_score']:.4f}")
    
    return metrics


def model_selection(config, num_classes, model_names):
    """
    Select and return a pre-trained model based on the input name or index.

    Parameters:
        config (str | int):
            If str, the name of the model to load.
            If int, the index of the model in the predefined list.
        num_classes (int):
            The number of output classes for the model.

    Returns:
        model (torch.nn.Module): The selected model.
        model_img_input_size (int): The input image size for the model.
    """

    model_num_classes = num_classes+1 # include Unknown class as well !
    print('Model head size:', model_num_classes)

    # Validate and determine the model name
    if isinstance(config, int):
        if config < 0 or config >= len(model_names):
            raise ValueError(f"Index out of range. Valid indices: 0 to {len(model_names) - 1}.")
        model_name = model_names[config]
    elif isinstance(config, str):
        if config not in model_names:
            raise ValueError(f"Model name not recognized. Choose from: {model_names}.")
        model_name = config
    else:
        raise TypeError("Config must be a str or int.")

    # Model selection and configuration
    if "lvd142m" in model_name:
        model = timm.create_model(
            model_name,
            pretrained=True,
            img_size=518,
            init_values=1e-5,
            num_classes=0,  # Remove classifier nn.Linear
        )
        
        if 'small' in model_name:
            in_features_dim = 384
        elif 'base' in model_name:
            in_features_dim = 768
        elif 'large' in model_name:
            in_features_dim = 1024
        
        model.head = nn.Linear(in_features=in_features_dim, out_features=model_num_classes)
        model_img_input_size = 518

    elif model_name == "vit_large_patch16_224":
        model = timm.create_model(
            model_name,
            pretrained=False, # does not need to load !!
            img_size=224,
            init_values=1e-5,
            num_classes=0,  # Remove classifier nn.Linear
        )
        print("Loading pre-trained weights...")
        model.load_state_dict(
            torch.load("../training/vit_large_patch16_224.dinov2_uni_mass100k.pth", map_location="cpu"), strict=True
        )
        model.head = nn.Linear(in_features=1024, out_features=model_num_classes)
        model_img_input_size = 224

    elif model_name == "vit_huge_patch14_224": # "hf-hub:MahmoodLab/UNI2-h":
        # Define the model configuration
        timm_kwargs = {
            'img_size': 224,
            'patch_size': 14,
            'depth': 24,
            'num_heads': 24,
            'init_values': 1e-5,
            'embed_dim': 1536,
            'mlp_ratio': 2.66667 * 2,
            'num_classes': 0,
            'no_embed_class': True,
            'mlp_layer': timm.layers.SwiGLUPacked,
            'act_layer': torch.nn.SiLU,
            'reg_tokens': 8,
            'dynamic_img_size': True
        }
        # Create the model without loading weights from the Hub
        model = timm.create_model("hf-hub:MahmoodLab/UNI2-h", pretrained=False, **timm_kwargs)
        # Load the saved weights
        model.load_state_dict(
            torch.load('..training/vit_huge_patch14_224.dinov2_uni_mass200k.pth', map_location="cpu"), 
            strict=True
        )
        model.head = nn.Linear(in_features=1536, out_features=model_num_classes)
        model_img_input_size = 224

    elif model_name == "dino_resnet50":
        model = torch.hub.load('facebookresearch/dino:main', 'dino_resnet50', pretrained=True)
        model.fc = nn.Linear(in_features=2048, out_features=model_num_classes)
        model_img_input_size = 224

    elif model_name == "resnet50_coco_pretrained_from_FasterRCNN":
        detection_model = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1)
        backbone = detection_model.backbone

        class CustomModel(nn.Module):
            def __init__(self, backbone, num_classes):
                super(CustomModel, self).__init__()
                self.backbone = backbone
                self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))  # Global average pooling
                self.head = nn.Linear(backbone.out_channels, model_num_classes)  # Single linear layer

            def forward(self, x):
                x = self.backbone(x)["0"]  # Forward pass through backbone (assumes single tensor output)
                x = self.global_avg_pool(x)  # Global average pooling
                x = torch.flatten(x, 1)  # Flatten to 1D
                x = self.head(x)  # Linear classification layer
                return x

        model = CustomModel(backbone=backbone, num_classes=model_num_classes)
        model_img_input_size = 224

    else:
        raise ValueError(f"Unsupported model: {model_name}")

    # Freeze parameters except the classifier head
    for param in model.parameters():
        param.requires_grad = False

    if hasattr(model, 'head'):
        for param in model.head.parameters():
            param.requires_grad = True
    elif hasattr(model, 'fc'):
        for param in model.fc.parameters():
            param.requires_grad = True

    print('Model input image size:', model_img_input_size)
    return model, model_img_input_size

def calculate_stats_batched(images, batch_size=128, device='cuda'):
    """
    Calculate mean and standard deviation for a NumPy dataset in batches using PyTorch,
    avoiding extra CPU memory allocation.
    
    Args:
        images (np.ndarray): Dataset array of shape (N, H, W, C), where N is the number of images.
        batch_size (int): Number of images to process per batch.
        device (str): Device to perform the calculations on ('cuda' or 'cpu').
    
    Returns:
        tuple: (mean, std) for each channel (R, G, B).
    """
    # Ensure the input is a NumPy array
    if not isinstance(images, np.ndarray):
        raise TypeError("Input images must be a NumPy array")
    
    # Validate input dimensions
    if images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError("Input array must have shape (N, H, W, C) with C=3 (RGB) channels")

    # Initialize variables for aggregation
    num_images, height, width, channels = images.shape
    total_sum = torch.zeros(channels, dtype=torch.float64, device=device)
    total_sum_sq = torch.zeros(channels, dtype=torch.float64, device=device)
    total_pixels = 0
    
    # Process in batches
    for i in range(0, num_images, batch_size):
        # Load a batch from NumPy and move it directly to GPU
        batch = torch.as_tensor(images[i:i + batch_size], device=device, dtype=torch.float32)  # Shape: (B, H, W, C)
        
        # Compute batch statistics along the spatial dimensions (H, W)
        batch_pixels = batch.size(0) * batch.size(1) * batch.size(2)  # B * H * W
        total_pixels += batch_pixels
        total_sum += batch.sum(dim=(0, 1, 2))  # Sum over (B, H, W)
        total_sum_sq += (batch ** 2).sum(dim=(0, 1, 2))  # Sum of squares over (B, H, W)
    
    # Calculate global mean and variance
    mean = total_sum / total_pixels
    variance = (total_sum_sq / total_pixels) - (mean ** 2)
    variance = torch.clamp(variance, min=0)  # Avoid negative variance due to precision issues
    std = torch.sqrt(variance)
    
    # Return results as NumPy arrays
    return mean.cpu().numpy(), std.cpu().numpy()

def mean_variance_match(content_images, train_mean, train_std, alpha=1.0):
    """
    Match the mean and variance of content images to the training dataset statistics.

    Args:
        content_images (np.ndarray): Input images, shape (H, W, C) or (N, H, W, C).
        train_mean (list): Mean of the training dataset for R, G, B.
        train_std (list): Standard deviation of the training dataset for R, G, B.
        alpha (float): Degree of alignment (0 = no adjustment, 1 = full alignment).

    Returns:
        np.ndarray: Aligned images with values clamped to 0-255.
    """
    is_batch = len(content_images.shape) == 4  # Check if input is a batch

    if not is_batch:
        content_images = np.expand_dims(content_images, axis=0)

    # Calculate content statistics
    content_mean = content_images.mean(axis=(1, 2), keepdims=True)
    content_std = content_images.std(axis=(1, 2), keepdims=True)

    # Adjust mean and variance
    adjusted_images = (content_images - content_mean) / (content_std + 1e-8)
    adjusted_images = adjusted_images * np.array(train_std).reshape(1, 1, 1, -1) + \
                      np.array(train_mean).reshape(1, 1, 1, -1)

    # Blend with the original images
    blended_images = alpha * adjusted_images + (1 - alpha) * content_images

    # Clamp values to the valid range [0, 255]
    blended_images = np.clip(blended_images, 0, 255)

    if not is_batch:
        blended_images = blended_images[0]

    return blended_images.astype(np.uint8)

def mean_variance_match_torch(content_images, train_mean, train_std, alpha=1.0, device='cuda'):
    """
    Match the mean and variance of content images to training statistics using PyTorch.

    Args:
        content_images (np.ndarray): Input images (N, H, W, C).
        train_mean (list): Mean of the training dataset for R, G, B.
        train_std (list): Standard deviation of the training dataset for R, G, B.
        alpha (float): Degree of alignment (0 = no adjustment, 1 = full alignment).
        device (str): Device to run the computation (e.g., 'cuda', 'cpu').

    Returns:
        np.ndarray: Aligned images with values clamped to 0-255.
    """
    try:
        # Convert input to PyTorch tensor
        content_images = torch.tensor(content_images, dtype=torch.float32, device=device)

        # Calculate content statistics
        content_mean = content_images.mean(dim=(1, 2), keepdim=True)
        content_std = content_images.std(dim=(1, 2), keepdim=True)

        # Convert train_mean and train_std to PyTorch tensors
        train_mean = torch.tensor(train_mean, dtype=torch.float32, device=device).view(1, 1, 1, -1)
        train_std = torch.tensor(train_std, dtype=torch.float32, device=device).view(1, 1, 1, -1)

        # Adjust mean and variance
        adjusted_images = (content_images - content_mean) / (content_std + 1e-8)
        adjusted_images = adjusted_images * train_std + train_mean

        # Blend with the original images
        blended_images = alpha * adjusted_images + (1 - alpha) * content_images

        # Clamp values and convert back to NumPy
        blended_images = blended_images.clamp(0, 255).byte().cpu().numpy()
        
    finally:
        # Clean up PyTorch tensors to free memory
        del content_images, content_mean, content_std, train_mean, train_std, adjusted_images
        torch.cuda.empty_cache()
        
    return blended_images

## MAIN
if __name__ == "__main__":
    
    ## ARG handling
    print('Argument handling..')
    
    # define arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_root_dir", type=str, required=True)
    parser.add_argument("--dataset_name", type=str, required=True) # sweden or hungary or mediterranean
    parser.add_argument("--img_x_size", type=int, required=True)
    parser.add_argument("--img_y_size", type=int, required=True)
    parser.add_argument("--cuda_num", type=str, required=False, default='0')
    parser.add_argument("--batch_size", type=int, required=False, default=32)
    parser.add_argument("--stainnorm_ref_img_path", type=str, required=False, default='')
    parser.add_argument("--num_classes", type=int, required=True)
    parser.add_argument("--test_json_path", type=str, required=True)
    parser.add_argument("--adjust_scale", type=float, required=False, default=0)
    parser.add_argument("--selected_img_ext_test", type=str, required=False, default='[1]') # give multiple images in list format as string

    # List of all possible model names
    model_names = [
        "vit_large_patch16_224",
        "vit_small_patch14_dinov2.lvd142m",
        "vit_base_patch14_dinov2.lvd142m",
        "vit_large_patch14_dinov2.lvd142m",
        "dino_resnet50",
        "resnet50_coco_pretrained_from_FasterRCNN",
        "vit_huge_patch14_224"
    ]
    parser.add_argument("--model_num", type=int, choices=range(len(model_names)), required=True, 
                    help=f"Select model by index: {', '.join(f'{i}: {name}' for i, name in enumerate(model_names))}")
    
    # Parse arguments
    print('Parsing arguments..')
    args = parser.parse_args()

    project_root_dir = args.project_root_dir
    dataset_name = args.dataset_name
    
    img_x_size = args.img_x_size
    img_y_size = args.img_y_size
    
    patching_root_dir = project_root_dir + f'patching_{dataset_name}/'
    annotation_root_dir = project_root_dir + f'cv_splits_{dataset_name}_x-{img_x_size}_y-{img_y_size}/'
    weights_folder = project_root_dir + f'training_backbone_classifier_{dataset_name}/'
    metrics_output_folder = project_root_dir + f'evaluate_backbone_classifier_{dataset_name}/'
    
    test_json_path = args.test_json_path
    adjust_scale = args.adjust_scale
        
    cuda_num = args.cuda_num
    batch_size = args.batch_size
    model_num = args.model_num
    stainnorm_ref_img_path = args.stainnorm_ref_img_path
    num_classes = args.num_classes
    selected_img_ext_test_list = eval(args.selected_img_ext_test) # parse into list
    print('Selected images to perform external test on:', selected_img_ext_test_list, 'list length:', len(selected_img_ext_test_list))
    
    print('Weights folder:', weights_folder)

    device = torch.device(f'cuda:{cuda_num}') if torch.cuda.is_available() else torch.device('cpu')

    print('Stainnorm handling..')
    stainnorm = False
    # apply stainnorm
    if len(stainnorm_ref_img_path):
        median_image = np.load(stainnorm_ref_img_path)
        normalizer = MacenkoNormalizer() # Initialize the Macenko Normalizer
        normalizer.fit(np.array(median_image))
        stainnorm = True
        
    print('Doing stainnorm:', stainnorm)
    
    # Load JSON data for test and external datasets
    print('External test dataset handling..')
    coco_json_path_external_test = test_json_path

    with open(coco_json_path_external_test, 'r') as file:
        coco_data_ext_test = json.load(file)
    
    coco_ext_test = COCO(coco_json_path_external_test)

    # Load all images and convert to RGB
    images_all_ext_test = [
        Image.open(coco_data_ext_test['images'][image_id]['file_name']).convert('RGB')
        for image_id in range(len(coco_data_ext_test['images']))
    ]

    # Indices of elements to resize
    indices_to_resize = [1, 6, 9, 10, 16, 17, 18, 19, 20]  # these are samples at 20x, THIS IS HARDCODED !!

    # Target size
    resize_size = ( int(adjust_scale * 7500), int(adjust_scale * 7500) )  # target size

    # Resize the selected elements
    print('Test dataset rescaling..')
    for idx in tqdm(indices_to_resize):
        if idx < len(images_all_ext_test):  # Ensure index is within bounds
            images_all_ext_test[idx] = images_all_ext_test[idx].convert('RGB').resize(resize_size, Image.LANCZOS)
    
    
    ## MODEL SELECTION
    print('Selected model:', model_names[model_num])
    classifier_model, model_img_input_size = model_selection(model_num, num_classes, model_names)
    classifier_model.to(device);
    
    criterion = nn.CrossEntropyLoss()
    device = torch.device(f'cuda:{cuda_num}' if torch.cuda.is_available() else 'cpu') #device config
    
    ## Dataset loading and preparation
    
    # DATASET PREPARATIONS - load test sets in processed crops
    print('Test dataset handling..')
    coco_json_path_test = annotation_root_dir + 'test.json'        
    coco_test = COCO(coco_json_path_test)
    with open(coco_json_path_test, 'r') as file:
        coco_data_test = json.load(file)

    # Create the mapping from training to test categories
    eval_map = map_coco_categories(coco_test.cats, coco_ext_test.cats)  # Ensure training_cats and test_cats are defined
    # Reverse the mapping (since your labels come from test_cats)
    print('eval_map:', eval_map)
    eval_map_reverse = {v: k for k, v in eval_map.items() if v is not None}
    print('eval_map_reverse:', eval_map_reverse)
    
    centroids_and_patches_test = collect_centroids_and_patches(patching_root_dir, coco_data_test)
    
    x_test, y_test = give_back_padded_dataset(centroids_and_patches_test, ### SUBSAMPLE FOR DEBUG !!   [:1000]
                                            224,
                                            224,
                                            stainnorm)
    
    print('External test dataset buildup..')
    # go over all images given to externally test model on
    x_ext_test_all = []
    y_ext_test_all = []
    
    for t in range( len(selected_img_ext_test_list) ):
        selected_img_ext_test = selected_img_ext_test_list[t]
    
        # load external test set
        centroids_and_patches_ext_test = collect_centroids_and_patches_ext_test(images_all_ext_test,
                                                                            coco_data_ext_test,
                                                                            selected_img=selected_img_ext_test,
                                                                            upscaling=adjust_scale if selected_img_ext_test in indices_to_resize else 1,
                                                                            square_size=224) # assume square imgs !!
        
        x_ext_test, y_ext_test = give_back_padded_dataset( centroids_and_patches_ext_test,
                                                        224, # 224 here, then in transform resize 518 if 'lvd' in model_names else 224, 
                                                        224, # 224 here, then in transform resize 518 if 'lvd' in model_names else 224,
                                                        stainnorm
                                                        )
        
        ext_test_mean, ext_test_std = calculate_stats_batched(x_ext_test, batch_size=4, device=device)
        print( 'Ext test set statistics:', ext_test_mean, ext_test_std )
        
        x_ext_test_all.append(x_ext_test)
        y_ext_test_all.append(y_ext_test)
    
    
    ## CV aggregation loop
    accumulated_5fold = []
    print('Started fold evaluations..')
    for CURRENT_CV in range(5): # 5 folds
        print('Current fold:', CURRENT_CV)
        # pre-allocate arrays
        len_array = np.array([len(y) for y in y_ext_test_all])

        # Extend with 0 at the beginning and the cumulative sum at the end
        len_array_extended = np.insert(len_array.cumsum(), 0, 0)  # Add 0 at the beginning
        len_array_extended = np.append(len_array_extended, len_array_extended[-1])  # Ensure the last sum is at the end

        # Create a boundary array (lower and upper limits for each chunk)
        boundaries = np.vstack((len_array_extended[:-1], len_array_extended[1:])).T

        # Pre-allocate arrays for aligned external test data
        x_shape = x_ext_test_all[0].shape[1:]  # Extract shape of a single sample (e.g., (224, 224, 3))
        x_ext_test_aligned_all = np.zeros((len_array.sum(), *x_shape), dtype=x_ext_test_all[0].dtype)
        x_ext_test_aligned_all.fill(0) # realize memory reservation
        y_ext_test_aligned_all = np.zeros((len_array.sum(),), dtype=y_ext_test_all[0].dtype)

        ## load normalization as it was during training
        training_norm_calc_path = weights_folder + f'normalization-mean-std_model-{model_names[model_num]}_size-{model_img_input_size}_tiles-x-{img_x_size}_y-{img_y_size}_{dataset_name}_cv-{CURRENT_CV}.npy'
        training_statistics = np.load(training_norm_calc_path)
        training_mean = training_statistics[:3]
        training_std = training_statistics[3:]
        print('Loaded training set statistics:', training_mean, training_std)

        #x_ext_test_aligned_all = []
        #y_ext_test_aligned_all = []
        print('Align test and external test sets, then perform evaluation..')
        for t, (lower, upper) in zip(range(len(selected_img_ext_test_list)), boundaries):
        #for t in range( len(selected_img_ext_test_list) ):
            
            #x_ext_test_aligned = mean_variance_match(x_ext_test_all[t], training_mean, training_std) # align external set's samples individually 
            
            #ext_test_mean, ext_test_std = calculate_stats_batched(x_ext_test_aligned, batch_size=4, device=device)
            #print( 'Ext test set aligned statistics:', ext_test_mean, ext_test_std )
            
            x_ext_test_aligned_torch = mean_variance_match_torch(x_ext_test_all[t], training_mean, training_std, device=device)
            
            ext_test_mean_torch, ext_test_std_torch = calculate_stats_batched(x_ext_test_aligned_torch, batch_size=4, device=device)
            print( 'Ext test set aligned statistics torch:', ext_test_mean_torch, ext_test_std_torch )
            
            #x_ext_test_aligned_all.append(x_ext_test_aligned)
            #y_ext_test_aligned_all.append(y_ext_test_all[t])
            
            # insert aligned data into pre-allocated arrays
            print('lower, upper idxs:', lower, upper)
            x_ext_test_aligned_all[lower:upper] = x_ext_test_aligned_torch
            y_ext_test_aligned_all[lower:upper] = y_ext_test_all[t]
            
        #x_ext_test_aligned_all = np.concatenate( x_ext_test_aligned_all, axis=0 )
        #y_ext_test_aligned_all = np.concatenate( y_ext_test_aligned_all, axis=0 )
        print('Concatenated test sizes:', x_ext_test_aligned_all.shape, y_ext_test_aligned_all.shape)
        
        
        x_test_aligned = mean_variance_match_torch(x_test, training_mean, training_std) # align internal test set
        x_test_mean_torch, x_test_std_torch = calculate_stats_batched(x_test_aligned, batch_size=4, device=device)
        print( 'Ext test set aligned statistics torch:', x_test_mean_torch, x_test_std_torch )
        
        print( 'Test datasets built from crops:', x_test_aligned.shape, y_test.shape )
        
        val_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(model_img_input_size), # Ensure consistent size with any models and unite processing
            transforms.ToTensor(),
            transforms.Normalize(mean=training_mean / 255, std=training_std / 255)  # Normalization
            ])
        
        weights_full_path = f"{weights_folder}best_model-{model_names[model_num]}_size-{model_img_input_size}_tiles-x-{img_x_size}_y-{img_y_size}_{dataset_name}_cv-{CURRENT_CV}.pth"
        print(weights_full_path)
        
        classifier_model.load_state_dict(torch.load(weights_full_path, map_location='cpu'))
        classifier_model.to(device);
        classifier_model.eval();
        
        stats = eval_model(
                x_test_aligned, y_test,
                x_ext_test_aligned_all, y_ext_test_aligned_all, # merged array of external samples
                model=classifier_model,
                val_transform=val_transform,
                NUM_CLASSES=num_classes,
                eval_map_reverse=eval_map_reverse,
                batch_size=batch_size
                )
        accumulated_5fold.append(stats)
        #print('\n\n', stats, '\n\n')
    
    
    # Aggregate results across folds
    results_test = {
        "loss": [],
        "accuracy": [],
        "precision": [],
        "recall": [],
        "f1_score": []
    }
    results_ext_test = {
        "loss": [],
        "accuracy": [],
        "precision": [],
        "recall": [],
        "f1_score": []
    }

    # Collect metrics for internal and external test sets
    for fold_result in accumulated_5fold:
        results_test["loss"].append(fold_result["test"]["loss"])
        results_test["accuracy"].append(fold_result["test"]["accuracy"])
        results_test["precision"].append(fold_result["test"]["precision"])
        results_test["recall"].append(fold_result["test"]["recall"])
        results_test["f1_score"].append(fold_result["test"]["f1_score"])
        
        results_ext_test["loss"].append(fold_result["external_test"]["loss"])
        results_ext_test["accuracy"].append(fold_result["external_test"]["accuracy"])
        results_ext_test["precision"].append(fold_result["external_test"]["precision"])
        results_ext_test["recall"].append(fold_result["external_test"]["recall"])
        results_ext_test["f1_score"].append(fold_result["external_test"]["f1_score"])

    # Function to calculate mean, standard error, and confidence intervals
    def calculate_metrics(results):
        metrics = {}
        for metric, values in results.items():
            values = np.array(values)
            mean = values.mean()
            std_dev = values.std()
            se = std_dev / np.sqrt(len(values))
            ci = 1.96 * se
            metrics[metric] = {
                "mean": mean,
                "se": se,
                "ci": (mean - ci, mean + ci)
            }
        return metrics

    # Calculate statistics for test and external test sets
    stats_test = calculate_metrics(results_test)
    stats_ext_test = calculate_metrics(results_ext_test)

    # Display results
    print("Test Set Metrics:")
    for metric, values in stats_test.items():
        print(f"{metric.capitalize()}: Mean = {values['mean']:.4f}, SE = {values['se']:.4f}, "
            f"95% CI = [{values['ci'][0]:.4f}, {values['ci'][1]:.4f}]")

    print("\nExternal Test Set Metrics:")
    for metric, values in stats_ext_test.items():
        print(f"{metric.capitalize()}: Mean = {values['mean']:.4f}, SE = {values['se']:.4f}, "
            f"95% CI = [{values['ci'][0]:.4f}, {values['ci'][1]:.4f}]")

    # Format results for table display
    def format_table(metrics, headers):
        mean_se_row = [f"{values['mean']:.4f} ± {values['se']:.4f}" for values in metrics.values()]
        ci_row = [f"[{values['ci'][0]:.4f}, {values['ci'][1]:.4f}]" for values in metrics.values()]
        print(f"{'':<16}", '  '.join([f"{header:<20}" for header in headers]))
        print(f"{'Mean ± SE':<16}", '  '.join([f"{value:<20}" for value in mean_se_row]))
        print(f"{'95% CI':<16}", '  '.join([f"{ci:<20}" for ci in ci_row]))

    # Headers for table display
    headers = ["Loss", "Accuracy", "Precision", "Recall", "F1-Score"]

    # Print formatted tables for test and external test sets
    print("\nTest Set Results:")
    format_table(stats_test, headers)

    print("\nExternal Test Set Results:")
    format_table(stats_ext_test, headers)
    
    
    # SAVE metrics on each fold
    # Ensure the output folder exists
    os.makedirs(metrics_output_folder, exist_ok=True)

    # Save metrics for each fold
    for fold_index, fold_result in enumerate(accumulated_5fold):
        # Define the full path for saving metrics
        metrics_full_path = os.path.join(
            metrics_output_folder,
            f"best_model-{model_names[model_num]}_size-{model_img_input_size}_tiles-x-{img_x_size}_y-{img_y_size}_{dataset_name}_cv-{fold_index}.pkl"
        )

        # Save the metrics dictionary to disk
        with open(metrics_full_path, "wb") as file:
            pickle.dump(fold_result, file)

        print(f"Metrics for fold {fold_index} saved to: {metrics_full_path}")