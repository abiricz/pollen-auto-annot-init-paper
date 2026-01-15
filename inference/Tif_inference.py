# Copyright 2025 András Biricz. Licensed under the Apache License, Version 2.0.

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import sys
import argparse
import json
import random

# Add custom path for COCO evaluation utilities
sys.path.append('../coco_eval_004/')

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.ops import nms
from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn_v2, 
    FasterRCNN_ResNet50_FPN_V2_Weights, 
    FasterRCNN
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.transform import GeneralizedRCNNTransform
from tqdm import tqdm
from pycocotools.coco import COCO
from tiatoolbox.tools.stainnorm import MacenkoNormalizer

# Image Processing Libraries
from PIL import Image, ImageDraw, ImageFont
import openslide
import tiffslide
import matplotlib.pyplot as plt

# Custom Modules
from coco_eval import CocoEvaluator, CocoEvaluatorCustom
from loader import WSITileDataset, Normalization, calc_dataset_stats
from model import *
from inference import *

import argparse


if __name__ == "__main__":
    
    # ARG handling
    
    ## Define arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_root_dir", type=str, required=True) # root dir for project
    parser.add_argument("--wsi_data_root_dir", type=str, required=True) # root dir for WSIs
    parser.add_argument("--test_json_path", type=str, required=True) # labelstudio coco json
    parser.add_argument("--test_wsi_path_list", type=str, required=True) # test WSI paths on disk
    parser.add_argument("--selected_img_ext_test_list", type=str, required=True) # list of ints for test images from labelstudio
    parser.add_argument("--region_bounds_list", type=str, required=True) # boundaries for test regions for each test slide
    parser.add_argument("--adjust_scale_list", type=str, required=True) # if up/downscale needed for labelstudio annotations
    parser.add_argument("--dataset_name", type=str, required=True) # sweden or hungary or mediterranean: dataset originally trained on 
    parser.add_argument("--img_x_size", type=int, required=True)
    parser.add_argument("--img_y_size", type=int, required=True)
    parser.add_argument("--output_channels", type=int, required=True) # backbone model specific dim
    parser.add_argument("--stainnorm_ref_img_path", type=str, required=False, default='')
    parser.add_argument("--score_threshold", type=float, required=False, default=0.9)
    parser.add_argument("--nms_threshold", type=float, required=False, default=0.3)
    parser.add_argument("--cuda_num", type=str, required=False, default='0')
    parser.add_argument("--num_classes", type=int, required=True)

    model_names = [
                    "vit_large_patch16_224",  # uni
                    "vit_small_patch14_dinov2.lvd142m", # lvd
                    "vit_base_patch14_dinov2.lvd142m",  # lvd
                    "vit_large_patch14_dinov2.lvd142m", # lvd
                    "pytorch_FasterRCNN_coco_pretrained" # coco default model
                ]
    parser.add_argument("--model_num", type=int, choices=range(len(model_names)), required=True, 
                    help=f"Select model by index: {', '.join(f'{i}: {name}' for i, name in enumerate(model_names))}")

    ## Parse arguments
    args = parser.parse_args()

    project_root_dir = args.project_root_dir
    wsi_data_root_dir = args.wsi_data_root_dir
    test_json_path = args.test_json_path
    test_wsi_path_list = eval(args.test_wsi_path_list)
    test_wsi_full_path_list = [ wsi_data_root_dir+k for k in test_wsi_path_list ]
    selected_img_ext_test_list = eval(args.selected_img_ext_test_list)
    region_bounds_list = eval(args.region_bounds_list)
    adjust_scale_list = eval(args.adjust_scale_list)
    
    dataset_name = args.dataset_name

    img_x_size = args.img_x_size
    img_y_size = args.img_y_size

    output_channels = args.output_channels
    stainnorm_ref_img_path = args.stainnorm_ref_img_path
    score_threshold = args.score_threshold
    nms_threshold = args.nms_threshold

    cuda_num = args.cuda_num
    device = torch.device(f'cuda:{cuda_num}') if torch.cuda.is_available() else torch.device('cpu')

    num_classes = args.num_classes # number of classes + background
    model_num = args.model_num
    
    # Model selection
    print('Selected model:', model_names[model_num])
    if model_num < 4:

        backbone_model, model_img_input_size = model_selection(model_num)
        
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

    elif model_num == 4:
        # Load a pre-trained Faster R-CNN model and adapt to current task
        model = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1)

        # Replace the classifier head with a new one
        num_classes = num_classes #len(TEST_DATASET.catIds) + 1  # number of classes + background
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

        model_img_input_size = img_x_size # this is the backbone input for this branch
    
    # Dataset normalization
    
    ## Calculate normalizations
    normalizer_object_stainnorm = Normalization( MacenkoNormalizer, stainnorm_ref_img_path )
    
    training_norm_calc_path = project_root_dir +\
                f'training_objdet_normalization_{dataset_name}/' +\
                f'normalization-mean-std_model_tiles-x-{img_x_size}_y-{img_y_size}_{dataset_name}.npy'
    training_statistics = np.load(training_norm_calc_path)
    training_mean = training_statistics[:3] #/ 255
    training_std = training_statistics[3:] #/ 255
    print('Loaded training set statistics:', training_mean, training_std)
    
    ## val transform 
    val_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=training_mean / 255, std=training_std / 255) # Normalization
    ])
    
    # cross-validation inference
    accumulated_5fold = []
    
    ## Test ground truth processing
    # eval for curated  ## HARDCODED !
    train_json_path = project_root_dir + f'cv_splits_curated_{dataset_name}_x-{img_x_size}_y-{img_y_size}/cv_0/train.json'
    # original eval     ## HARDCODED !
    #train_json_path = project_root_dir + f'cv_splits_{dataset_name}_x-{img_x_size}_y-{img_y_size}/cv_0/train.json'
    coco_train = COCO(train_json_path) # this contains info on how the model was trained
    
    # Load test (labelstudio) JSON data
    coco_full = COCO(test_json_path) # this contains every hand annotated image for the whole project !
    coco_filtered = process_ground_truth_labels(coco_full, 
                                                selected_img_ext_test_list,
                                                adjust_scale_list)
    #coco_formatted_detections_all_folds = [] 
    for CURRENT_CV in range(5):
        
        # eval for curated ## HARDCODED !
        weights_full_path = project_root_dir + f'training_curated_{dataset_name}/best_model-{model_names[model_num]}_size-{model_img_input_size}_tiles-x-{img_x_size}_y-{img_y_size}_{dataset_name}_cv-{CURRENT_CV}.pth'
        # original eval    ## HARDCODED !
        #weights_full_path = project_root_dir + f'training_{dataset_name}/best_model-{model_names[model_num]}_size-{model_img_input_size}_tiles-x-{img_x_size}_y-{img_y_size}_{dataset_name}_cv-{CURRENT_CV}.pth'
        print(weights_full_path)
        
        coco_formatted_detections_all = []
        for CURRENT_WSI in range(len(test_wsi_path_list)):
    
            print('CURRENT_WSI:', test_wsi_full_path_list[CURRENT_WSI])
            # calcute target WSI's statistics - considering the whole image !
            dataset_content_stats = WSITileDataset(
                wsi_path=test_wsi_full_path_list[CURRENT_WSI],
                tile_size=img_x_size,
                stainnorm=True,
                stainnorm_func=normalizer_object_stainnorm.stain_norm,
                overlap=0,
                rescaling=None,
                region_bounds=None
            )
            # dataloader for test slide statistic calculations
            dataloader_content_stats = DataLoader(dataset_content_stats, batch_size=10, shuffle=True, num_workers=8, collate_fn=dataset_content_stats.custom_collate_fn)
            content_mean, content_std = calc_dataset_stats(dataloader_content_stats, tile_shape=(img_x_size, img_y_size, 3), device=device)
            print('Loaded content set statistics:', content_mean, content_std)
            
            normalizer_object_generic = Normalization(
                                                        MacenkoNormalizer, 
                                                        stainnorm_ref_img_path,
                                                        content_mean=content_mean,
                                                        content_std=content_std,
                                                        training_mean=training_mean,
                                                        training_std=training_std
                                                    )
            
            dataset_inference = WSITileDataset(
                wsi_path=test_wsi_full_path_list[CURRENT_WSI],
                tile_size=img_x_size,
                stainnorm=True,
                stainnorm_func=normalizer_object_generic.stain_norm,
                hist_match=True,
                hist_match_func=normalizer_object_generic.hist_norm,
                transform=None, # FasterRCNN has this built-in ! 
                overlap=224,
                rescaling=None,#0.5,
                region_bounds=region_bounds_list[CURRENT_WSI] # (0, 0, 7500, 7500)
            )
            # dataloader for inference with all normalizations in-place !
            dataloader = DataLoader(dataset_inference, batch_size=8, shuffle=True, num_workers=8, collate_fn=dataset_inference.custom_collate_fn)
            # override transform built-in with correct one !
            model.transform = FixedSizeTransform(tile_size=img_x_size, image_mean=training_mean/255, image_std=training_std/255) 
            
            # load weights for current cv
            model.load_state_dict(torch.load(weights_full_path, map_location='cpu'))
            model.to(device);
            model.eval();
            
            # INFERENCE 
            annotations = inference(model, dataloader, device, confidence=score_threshold)
            
            ## Inferred annotation processing
            global_annotations = process_annotations_in_memory(annotations)
            filtered_annotations = apply_nms(global_annotations, iou_threshold=0.5, score_threshold=0.9)
            print('Objects found:', len(global_annotations), len(filtered_annotations))

            # Predictions processing
            
            ## this should be aggregated to all !!
            coco_formatted_detections = convert_annotations( filtered_annotations, 
                                            image_id=selected_img_ext_test_list[CURRENT_WSI],
                                            cats_trained=coco_train.cats, 
                                            cats_eval=coco_full.cats)
            coco_formatted_detections_all.append(coco_formatted_detections)

        print('Concatenating prediction arrays..')
        coco_formatted_detections_all = np.concatenate(coco_formatted_detections_all)
        print('Concatenated prediction array:', coco_formatted_detections_all.shape)
        
        # save for visualization and further inspections
        np.save( project_root_dir +\
                f'detections_{dataset_name}/' +\
                f'best_model-{model_names[model_num]}_size-{model_img_input_size}_tiles-x-{img_x_size}_y-{img_y_size}_{dataset_name}_cv-{CURRENT_CV}.npy', coco_formatted_detections_all)
        #coco_formatted_detections_all_folds.append(coco_formatted_detections_all)
        
        ## COCO JSON BBOX Evaluator

        # Load your COCO formatted ground truth data
        evaluator = CocoEvaluatorCustom(coco_gt=coco_filtered, iou_types=["bbox"])
        evaluator.coco_eval["bbox"].params.maxDets = [1, 10, 5000]

        # Update the evaluator
        evaluator.update(list(coco_formatted_detections_all))

        # Synchronize data (useful in distributed settings, safe to call in a single-process setup)
        evaluator.synchronize_between_processes()

        # Accumulate results
        evaluator.accumulate()

        # Summarize the results
        evaluator.summarize()

        # should write the loop for the CVs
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