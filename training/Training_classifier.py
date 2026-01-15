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

def train_model(x_train, y_train,
                x_val, y_val,
                x_ext_test, y_ext_test,
                model,
                device,
                train_transform,
                val_transform,
                optimizer, 
                num_epochs,
                NUM_CLASSES,
                BATCH_SIZE,
                eval_map_reverse,
                criterion,
                output_folder,
                model_names, 
                model_num,
                save_intermediate_ckps,
                model_img_input_size,
                img_x_size,
                img_y_size,
                dataset_name,
                current_cv,
                minority_class_ratio
                ):
    
    history = {}
    history_train_loss = []
    history_train_acc = []
    history_val_loss = []
    history_val_acc = []

    best_val_metric = float("-inf")  # Track the best validation metric
    best_model_wts = None

    # VAL dataset
    val_dataset = CollectionsDataset(data=x_val,
                                     labels=y_val,
                                     num_classes=NUM_CLASSES,
                                     transform=val_transform)
    # create the pytorch data loader
    val_dataset_loader = torch.utils.data.DataLoader(val_dataset,
                                                     batch_size=32,#BATCH_SIZE,
                                                     shuffle=True,
                                                     num_workers=4)
    
    # training loop with balanced folds
    for epoch in range(0, num_epochs):
        
        _, balance_idx = create_subset(y_train, minority_class_ratio=minority_class_ratio, rnd_seed=int(epoch*1.5+3*epoch))
        
        print('Current training shapes:', x_train[balance_idx].shape, y_train[balance_idx].shape )
        print('Current label distribution:', np.unique( y_train[balance_idx], return_counts=True) )
        
        train_dataset = CollectionsDataset( data=x_train[balance_idx],
                                            labels=y_train[balance_idx],
                                            num_classes=NUM_CLASSES,
                                            transform=train_transform
                                            )
        
        train_dataset_loader = torch.utils.data.DataLoader(
            train_dataset,
            num_workers=8,
            shuffle=True,
            batch_size=BATCH_SIZE
        )
        
        print('Epoch {}/{}'.format(epoch, num_epochs - 1))
        model.train()

        running_loss = 0.0
        correct = 0
        total = 0
        
        # Iterate over data
        print('Training loop..')
        for d in tqdm(train_dataset_loader):
            
            inputs = d["image"]
            labels = d["label"]
            inputs = inputs.to(device, dtype=torch.float, non_blocking=True)
            labels = labels.to(device, dtype=torch.long,  non_blocking=True)

            optimizer.zero_grad()

            with torch.set_grad_enabled(True):
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
        checkpoint = { 
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
        }
        
        epoch_loss = running_loss / len(train_dataset_loader) / BATCH_SIZE
        print('Train CE Loss: {:.4f}'.format(epoch_loss), f'----- Train Accuracy: {100 * correct // total} %')
        
        history_train_loss.append(epoch_loss)
        history_train_acc.append(100 * correct // total)
        
        # VALIDATION
        model.eval()
        correct_val = 0
        total_val = 0
        running_loss_val = 0
        with torch.no_grad():
            print('Validation loop..')
            for d in tqdm(val_dataset_loader):
                inputs = d["image"]
                labels = d["label"]
                inputs = inputs.to(device, dtype=torch.float)
                labels = labels.to(device, dtype=torch.long)
                # calculate outputs by running images through the network
                outputs = model(inputs)
                # the class with the highest energy is what we choose as prediction
                _, predicted = torch.max(outputs.data, 1)
                total_val += labels.size(0)
                correct_val += (predicted == labels).sum().item()
                
                loss_val = criterion(outputs, labels)
                
                running_loss_val += loss_val.item() * inputs.size(0)
                
        epoch_loss_val = running_loss_val / x_val.shape[0]
        print('Val CE Loss: {:.4f}'.format(epoch_loss_val), f'----- Val Accuracy: {100 * correct_val // total_val} %')
        print('-' * 10)
        
        # save model after each epoch:
        print(f"Epoch [{epoch+1}/{num_epochs}], Validation loss: {epoch_loss_val:.4f}")
        if save_intermediate_ckps and ((epoch+1) % save_intermediate_ckps == 0):
            torch.save(model.state_dict(), output_folder+\
                f"epoch-{epoch:03}_model-{model_names[model_num]}_size-{model_img_input_size}_tiles-x-{img_x_size}_y-{img_y_size}_{dataset_name}_cv-{current_cv}_valloss-{epoch_loss_val:.4f}.pth")
        
        # Save the best model based on val loss
        if epoch_loss_val > best_val_metric:
            best_val_metric = epoch_loss_val
            best_model_wts = model.state_dict()
            
        history_val_loss.append(epoch_loss_val)
        history_val_acc.append(100 * correct_val // total_val)

        ## TEST 

        # test dataset
        ext_test_dataset = CollectionsDataset(data=x_ext_test,
                                     labels=y_ext_test,
                                     num_classes=NUM_CLASSES,
                                     transform=val_transform)
    
        # create the pytorch data loader
        ext_test_dataset_loader = torch.utils.data.DataLoader(ext_test_dataset,
                                                     batch_size=32, #BATCH_SIZE,
                                                     shuffle=True,
                                                     num_workers=4)
        
        # Step 3: Use this inside your evaluation loop
        correct_ext_test = 0
        total_ext_test = 0
        running_loss_ext_test = 0
                
        model.eval()
        # Ensure no gradients during evaluation
        with torch.no_grad():
            print('Ext test loop..')
            for d in tqdm(ext_test_dataset_loader):
                inputs = d["image"]
                labels = d["label"]  # These are from test_cats
                
                # Map test labels to training category IDs
                mapped_labels = torch.tensor([eval_map_reverse[label.item()] for label in labels], device=device)
        
                inputs = inputs.to(device, dtype=torch.float)
                mapped_labels = mapped_labels.to(device, dtype=torch.long)
                
                # Forward pass
                outputs = model(inputs)
                                
                # Get predicted classes and their probabilities
                _, predicted = torch.max(outputs.data, 1)
                
                total_ext_test += mapped_labels.size(0)
                correct_ext_test += (predicted == mapped_labels).sum().item()
                
                loss_ext_test = criterion(outputs, mapped_labels)
                running_loss_ext_test += loss_ext_test.item() * inputs.size(0)
        
        # Calculate and display results
        epoch_loss_ext_test = running_loss_ext_test / x_ext_test.shape[0]
        print('ext_test CE Loss: {:.4f}'.format(epoch_loss_ext_test), 
              f'----- ext_test Accuracy: {100 * correct_ext_test // total_ext_test} %')
        print('-' * 10)
            
    # Load and save the best model after training, summarize validation stats
    model.load_state_dict(best_model_wts)

    torch.save(best_model_wts, f"{output_folder}best_model-{model_names[model_num]}_size-{model_img_input_size}_tiles-x-{img_x_size}_y-{img_y_size}_{dataset_name}_cv-{current_cv}.pth")
    print("Training complete. Best model saved based on validation loss.")  

    history['train_loss'] = history_train_loss
    history['train_acc'] = history_train_acc
    history['val_loss'] = history_val_loss
    history['val_acc'] = history_val_acc
            
    return model, history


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
            torch.load("vit_large_patch16_224.dinov2_uni_mass100k.pth", map_location="cpu"), strict=True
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
            torch.load('./vit_huge_patch14_224.dinov2_uni_mass200k.pth', map_location="cpu"), 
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


def seed_torch(CUDANUM, seed=7):
    import random
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device=torch.device(f'cuda:{CUDANUM}' if torch.cuda.is_available() else "cpu") 
    if device.type == f'cuda:{CUDANUM}':
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed) # if you are using multi-GPU.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def calculate_stats(images):
    """
    Calculate mean and standard deviation for a dataset.
    
    Args:
        images (np.ndarray): Dataset array of shape (N, H, W, C), where N is the number of images, 
                             H and W are height and width, and C is the number of channels.
                             
    Returns:
        tuple: (mean, std) for each channel (R, G, B).
    """
    # Reshape to (N, C, H, W) for easier channel-wise computation
    images = np.transpose(images, (0, 3, 1, 2))  # (N, C, H, W)
    
    # Calculate mean and std for each channel
    mean = images.mean(axis=(0, 2, 3))  # Mean over N, H, W
    std = images.std(axis=(0, 2, 3))    # Std over N, H, W
    
    return mean, std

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
    parser.add_argument("--batch_size", type=int, required=False, default=1)
    parser.add_argument("--num_epochs", type=int, required=False, default=100)
    parser.add_argument("--stainnorm_ref_img_path", type=str, required=False, default='')
    parser.add_argument("--save_intermediate_ckps", type=int, required=False, default=0) # use this int as a frequency of saving
    parser.add_argument("--num_classes", type=int, required=True)
    parser.add_argument("--test_json_path", type=str, required=True)
    parser.add_argument("--adjust_scale", type=int, required=False, default=0)
    parser.add_argument("--selected_img_ext_test", type=int, required=False, default=1)
    parser.add_argument("--minority_class_ratio", type=float, required=False, default=1)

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
    args = parser.parse_args()

    project_root_dir = args.project_root_dir
    dataset_name = args.dataset_name
    
    img_x_size = args.img_x_size
    img_y_size = args.img_y_size
    
    patching_root_dir = project_root_dir + f'patching_{dataset_name}/'
    annotation_root_dir = project_root_dir + f'cv_splits_{dataset_name}_x-{img_x_size}_y-{img_y_size}/'
    output_folder = project_root_dir + f'training_backbone_classifier_{dataset_name}/'
    
    test_json_path = args.test_json_path
    adjust_scale = args.adjust_scale
    
    os.makedirs(output_folder, exist_ok=True)
    
    cuda_num = args.cuda_num
    current_cv = args.cv
    lr = args.lr
    batch_size = args.batch_size
    num_epochs = args.num_epochs
    model_num = args.model_num
    stainnorm_ref_img_path = args.stainnorm_ref_img_path
    save_intermediate_ckps = args.save_intermediate_ckps
    annotation_location = annotation_root_dir+f'cv_{current_cv}/'
    num_classes = args.num_classes
    selected_img_ext_test = args.selected_img_ext_test
    minority_class_ratio = args.minority_class_ratio
    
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
    
    # Load JSON data for test and external datasets
    coco_json_path_external_test = test_json_path # f'{data_root_ssd}test_unified_pollen_auto_annot_init_paper/all_annotations.json'

    with open(coco_json_path_external_test, 'r') as file:
        coco_data_ext_test = json.load(file)
    
    coco_ext_test = COCO(coco_json_path_external_test)

    # Load all images and convert to RGB
    images_all_ext_test = [
        Image.open(coco_data_ext_test['images'][image_id]['file_name']).convert('RGB')
        for image_id in range(len(coco_data_ext_test['images']))
    ]

    # Indices of elements to resize
    indices_to_resize = [1, 6, 9, 10, 16, 17, 18] # 19, 20  # these are samples at 20x, THIS IS HARDCODED !!

    # Target size
    resize_size = ( int(adjust_scale * 7500), int(adjust_scale * 7500) )  # target size

    # Resize the selected elements
    for idx in indices_to_resize:
        if idx < len(images_all_ext_test):  # Ensure index is within bounds
            images_all_ext_test[idx] = images_all_ext_test[idx].convert('RGB').resize(resize_size, Image.LANCZOS)


    ## MODEL SELECTION
    print('Selected model:', model_names[model_num])
    classifier_model, model_img_input_size = model_selection(model_num, num_classes, model_names)
    classifier_model.to(device);
    
    # load external test set
    centroids_and_patches_ext_test = collect_centroids_and_patches_ext_test(images_all_ext_test,
                                                                        coco_data_ext_test,
                                                                        selected_img=selected_img_ext_test,
                                                                        upscaling=adjust_scale,
                                                                        square_size=224) # assume square imgs !!
    
    x_ext_test, y_ext_test = give_back_padded_dataset( centroids_and_patches_ext_test,
                                                       224, # 224 here, then in transform resize 518 if 'lvd' in model_names else 224, 
                                                       224, # 224 here, then in transform resize 518 if 'lvd' in model_names else 224,
                                                       stainnorm
                                                     )
    
    # DATASET PREPARATIONS - load training, validation and test sets in processed crops
    coco_json_path_training = annotation_root_dir + f'cv_{current_cv}/train.json'
    coco_json_path_valid = annotation_root_dir + f'cv_{current_cv}/val.json'
    coco_json_path_test = annotation_root_dir + 'test.json'

    with open(coco_json_path_training, 'r') as file:
        coco_data_training = json.load(file)

    with open(coco_json_path_valid, 'r') as file:
        coco_data_valid = json.load(file)
        
    with open(coco_json_path_test, 'r') as file:
        coco_data_test = json.load(file)

    coco_training = COCO(coco_json_path_training)
        
    # Create the mapping from training to test categories
    eval_map = map_coco_categories(coco_training.cats, coco_ext_test.cats)  # Ensure training_cats and test_cats are defined
    # Reverse the mapping (since your labels come from test_cats)
    print('eval_map:', eval_map)
    eval_map_reverse = {v: k for k, v in eval_map.items() if v is not None}
    print('eval_map_reverse:', eval_map_reverse)
    
    centroids_and_patches_training = collect_centroids_and_patches(patching_root_dir, coco_data_training)
    centroids_and_patches_valid = collect_centroids_and_patches(patching_root_dir, coco_data_valid)
    centroids_and_patches_test = collect_centroids_and_patches(patching_root_dir, coco_data_test)
    
    x_train, y_train = give_back_padded_dataset(centroids_and_patches_training,  ### SUBSAMPLE FOR DEBUG !!  [:1000]
                                                224,
                                                224,
                                                stainnorm
                                                )
    x_val, y_val = give_back_padded_dataset(centroids_and_patches_valid, ### SUBSAMPLE FOR DEBUG !!   [:1000]
                                            224,
                                            224,
                                            stainnorm)
    x_test, y_test = give_back_padded_dataset(centroids_and_patches_test, ### SUBSAMPLE FOR DEBUG !!   [:1000]
                                              224,
                                              224,
                                              stainnorm)
    
    print( 'Datasets built from crops:', x_train.shape, y_train.shape, x_val.shape, y_val.shape, x_test.shape, y_test.shape )
    print( 'Stats of training and val labels:', np.unique(y_train, return_counts=True), np.unique(y_val, return_counts=True))
    
    # Define the path to save/load the training statistics
    #training_norm_calc_path = output_folder + f'training_normalization_mean_std_{current_cv}_x-{img_x_size}_y-{img_y_size}.npy'
    training_norm_calc_path = output_folder + f'normalization-mean-std_model-{model_names[model_num]}_size-{model_img_input_size}_tiles-x-{img_x_size}_y-{img_y_size}_{dataset_name}_cv-{current_cv}.npy'

    # Check if the statistics are already saved
    if not os.path.exists(training_norm_calc_path):
        # Calculate statistics for the current fold
        training_mean, training_std = calculate_stats_batched(x_train, batch_size=32, device=device) # speed up calculations significantly !
        
        # Concatenate mean and std into a single array for saving
        training_statistics = np.concatenate((training_mean, training_std))
        
        # Save the statistics to disk
        np.save(training_norm_calc_path, training_statistics)
        print('Training set statistics calculated and saved:', training_mean, training_std)
    else:
        # Load precomputed statistics from the file
        training_statistics = np.load(training_norm_calc_path)
        
        # Split the statistics back into mean and std
        training_mean = training_statistics[:3]
        training_std = training_statistics[3:]
        print('Loaded training set statistics:', training_mean, training_std)
    
    ext_test_mean, ext_test_std = calculate_stats_batched(x_ext_test, batch_size=4, device=device)
    print( 'Ext test set statistics:', ext_test_mean, ext_test_std )
    
    x_ext_test_aligned = mean_variance_match(x_ext_test, training_mean, training_std)
    
    ext_test_mean, ext_test_std = calculate_stats_batched(x_ext_test_aligned, batch_size=4, device=device)
    print( 'Ext test set aligned statistics:', ext_test_mean, ext_test_std )
    
    
    ## TRANSFORMS 
    train_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(model_img_input_size),  # Ensure consistent size with any models and unite processing
        transforms.ToTensor(),
        
        # Resize and Random Crop for augmenting image size
        transforms.RandomResizedCrop(size=model_img_input_size, scale=(0.8, 1.2)), 
        
        # Random Flips for data augmentation
        transforms.RandomHorizontalFlip(p=0.25),
        transforms.RandomVerticalFlip(p=0.25), 
        
        # Affine Transformation (Rotation and Translation)
        transforms.RandomAffine(degrees=15, translate=(0.1, 0.1)),  
        
        # Color Jitter (Brightness, Contrast, Saturation, Hue)
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.2),  
        
        # Random Gaussian Blur
        transforms.GaussianBlur(kernel_size=(5, 9), sigma=(0.1, 3.0)),  
        
        # Normalize to ImageNet mean and std
        #transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)), 
        transforms.Normalize(mean=training_mean / 255, std=training_std / 255)  # Normalization
        
        # Finally, convert to Tensor
        ])

    val_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(model_img_input_size), # Ensure consistent size with any models and unite processing
        transforms.ToTensor(),
        transforms.Normalize(mean=training_mean / 255, std=training_std / 255)  # Normalization
        ])

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(classifier_model.parameters(), lr=lr, amsgrad=True) # was 1e-4

    lr_sch = None # lr_scheduler.StepLR(optimizer_ft, step_size=10, gamma=0.8) # was 10 and 0.8
    device = torch.device(f'cuda:{cuda_num}' if torch.cuda.is_available() else 'cpu') #device config
    
    seed_torch(CUDANUM=cuda_num, seed=42) # FIX SEED 
    best_model, history = train_model(x_train, y_train,
                x_val, y_val,
                x_ext_test, y_ext_test,
                model=classifier_model,
                device=device,
                train_transform=train_transform,
                val_transform=val_transform,
                optimizer=optimizer, 
                num_epochs=num_epochs,
                NUM_CLASSES=num_classes,
                BATCH_SIZE=batch_size,
                eval_map_reverse=eval_map_reverse,
                criterion=criterion,
                output_folder=output_folder,
                model_names=model_names, 
                model_num=model_num,
                save_intermediate_ckps=save_intermediate_ckps,
                model_img_input_size=model_img_input_size,
                img_x_size=img_x_size,
                img_y_size=img_y_size,
                dataset_name=dataset_name,
                current_cv=current_cv,
                minority_class_ratio=minority_class_ratio
                )
    
    # write history into file
    with open(f'{output_folder}training-history_model-{model_names[model_num]}_size-{model_img_input_size}_tiles-x-{img_x_size}_y-{img_y_size}_{dataset_name}_cv-{current_cv}.json', 'w') as f:
        json.dump(history, f, indent=4)