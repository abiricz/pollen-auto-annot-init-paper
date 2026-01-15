# Copyright 2025 András Biricz. Licensed under the Apache License, Version 2.0.

import numpy as np
import os
from tqdm import tqdm
import argparse
from PIL import Image
from copy import deepcopy
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoFeatureExtractor, AutoModelForObjectDetection
import supervision as sv
import pytorch_lightning as pl
import json
import re


## functions 

#def is_region_white(image, box, color_thresholds=[200, 150, 200]):
#    xmin, ymin, xmax, ymax = box
#    region = image.crop((xmin, ymin, xmax, ymax))
#    avg_color_per_row = np.mean(region, axis=0)
#    avg_color = np.mean(avg_color_per_row, axis=0)
#    
#    return all(avg_color[c] > color_thresholds[c] for c in range(avg_color.shape[0])), avg_color


#def check_binary_img_fraction(img_input_pil):
#    # Extract blue or green color channel (because the slide color is more blue than the background).
#    img = np.array(img_input_pil.convert('RGB'))
#    gray = img[:, :, 1] # maybe green works better, use it
#    
#    # Apply binary threshold using automatically selected threshold (using cv2.THRESH_OTSU parameter).
#    ret, thresh_gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
#    
#    # Use "opening" morphological operation for clearing some small dots (noise).
#    thresh_gray = cv2.morphologyEx(
#        thresh_gray, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
#    )
#    
#    # Use "closing" morphological operation for closing small gaps.
#    thresh_gray = cv2.morphologyEx(
#        thresh_gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
#    )
#
#    values, counts = np.unique(thresh_gray, return_counts=True) 
#    # example output for this: (array([  0, 255], dtype=uint8), array([25342,  7106]))
#    # 0 means black pixels, 255 means white pixels in this one channel of the image 
#    frac_nonbackground = counts[0]/counts.sum() # fraction of black pixels -> in this setup this is not the background !
#    #print(values, counts)
#    
#    return frac_nonbackground > 0.5 # object in the generated bbox should fill at least half of it !


class YoloS(pl.LightningModule):

     def __init__(self):
         super().__init__()
         # replace COCO classification head with custom head
         self.model = AutoModelForObjectDetection.from_pretrained("hustvl/yolos-tiny", 
                                                             num_labels=NUM_LABELS,
                                                             # it should match training code !
                                                             ignore_mismatched_sizes=True)
         # see https://github.com/PyTorchLightning/pytorch-lightning/pull/1896
         self.save_hyperparameters()  # adding this will save the hyperparameters to W&B too

     def forward(self, pixel_values):
       outputs = self.model(pixel_values=pixel_values)

       return outputs
     
     def common_step(self, batch, batch_idx):
       pixel_values = batch["pixel_values"]
       labels = [{k: v.to(self.device) for k, v in t.items()} for t in batch["labels"]]

       outputs = self.model(pixel_values=pixel_values, labels=labels)

       loss = outputs.loss
       loss_dict = outputs.loss_dict

       return loss, loss_dict


## end of functions 


## MAIN
if __name__ == "__main__":
    
    # define and parse arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("--patching_root_dir", type=str, required=True)
    parser.add_argument('--model_load_ckp_path', type=str, required=True)
    parser.add_argument("--output_folder", type=str, required=True)
    parser.add_argument("--num_labels", type=int, required=True) # number of different pollen types in coco json file for given dataset
    parser.add_argument("--cuda_nums", type=str, required=False, default='0') # '0,1' or else works for multi GPU training
    parser.add_argument("--confidence", type=float, required=False, default=0.35) # modify if needed ! 
    parser.add_argument("--pollen_name", type=str, required=True) # give to be able to unite naming
    parser.add_argument("--query_image_path", type=str, required=True) # this is used for filtering based on size

    # Parse arguments
    args = parser.parse_args()

    patching_root_dir = args.patching_root_dir
    model_load_ckp_path = args.model_load_ckp_path
    output_folder = args.output_folder
    pollen_name = args.pollen_name
    query_image_path = args.query_image_path
    
    # settings
    os.makedirs(args.output_folder, exist_ok=True)

    cuda_nums = args.cuda_nums
    os.environ['CUDA_VISIBLE_DEVICES'] = cuda_nums # limit to current ONE device only !
    DEVICE = torch.device(f'cuda' if torch.cuda.is_available() else 'cpu')

    NUM_LABELS = args.num_labels
    confidence = args.confidence

    # set paths
    current_folder = patching_root_dir + os.path.basename(os.path.normpath(output_folder)) + '/'
    current_slide_name = os.path.basename(os.path.normpath(output_folder))
    print('CURRENT FOLDER PATH', current_folder)

    # locate files1536
    tile_names_compressed = np.array( sorted([ i for i in os.listdir(current_folder) if '.jpg' in i ]) )

    query_image = Image.open(query_image_path).convert("RGB")

    # model and related
    feature_extractor = AutoFeatureExtractor.from_pretrained("hustvl/yolos-tiny", size=512, max_size=800)

    model = YoloS()
    model.load_state_dict(torch.load(model_load_ckp_path))
    print('LOADED WEIGHTS!\n\n')
    model.eval()
    model.to(DEVICE)


    # loop to correct -> actually start over with the knowledge of the trained network
    for tile in tqdm(range(len(tile_names_compressed))): 
    
        # dataframe info for this tile
        dict_to_save = {}
        bboxes_list = []
        
        # read current tile
        img_pil = Image.open( os.path.join(current_folder, tile_names_compressed[tile]) )
        X, Y = map(int, re.findall(r'\d+', tile_names_compressed[tile]))
        
        tile_info_dict = {
                            'No': tile,
                            'X': X,
                            'Y': Y,
                            'Z': 0,
                            'wPixels': img_pil.size[0],
                            'hPixels': img_pil.size[1]
                        }
        
        tile_info_dict['Scan_name'] = current_slide_name
        tile_info_dict['Pollen_name'] = pollen_name
        dict_to_save['Tile_info'] = tile_info_dict
        
        # get copy for vis purposes
        image_target = deepcopy(img_pil)
        
        ## correcter model yolos preprocess and predict
        inputs = feature_extractor(images=image_target, return_tensors='pt').to(DEVICE)
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}  # Move inputs to GPU if device is gpu
        
        # was for one-shot
        #inputs = processor(images=image_target, query_images=query_image, return_tensors="pt")
        #inputs = {k: v.to(device) for k, v in inputs.items()}  # Move inputs to GPU if device is gpu

        with torch.no_grad():
            
            # predict
            outputs = model(**inputs)
            
            # was for one-shot
            #outputs = model.image_guided_detection(**inputs)
            
            # postprocess
            target_sizes = torch.tensor([image_target.size[::-1]]).to(DEVICE)
            results = feature_extractor.post_process_object_detection(
                outputs=outputs, 
                threshold=0.5, 
                target_sizes=target_sizes)[0]
            detections = sv.Detections.from_transformers(transformers_results=results).with_nms(threshold=0.5)
            
        # get predictions -> use sv.Detections !
        
        boxes = detections.xyxy
        scores = detections.confidence
        
        ## filtering predictions based on their size
        low_thres = min(query_image.size)*3/4
        up_thres = max(query_image.size)*4/3
        
        box_widths = np.array([ i[3]-i[1] for i in boxes ])
        box_heights = np.array([ i[2]-i[0] for i in boxes ])
        
        filt_widths = np.logical_and( box_widths > low_thres, box_widths < up_thres )
        filt_heights = np.logical_and( box_heights > low_thres, box_heights < up_thres )
        
        filt = np.logical_and( filt_widths, filt_heights )

        # select bboxes only that are real !
        if filt.sum():
            boxes_filt = np.array(boxes)[filt]
            scores_filt = np.array(scores)[filt]

            draw_filt = ImageDraw.Draw(image_target)
            for box, score in zip(boxes_filt, scores_filt):
                if score > confidence: # add threshold for prediction confidence  - CHANGE IF NEEDED !
                    #is_white, avg_color = is_region_white(image_target, box)

                    if True: #not is_white: # it can be switched off 
                        xmin, ymin, xmax, ymax = box
                        bbox_crop = image_target.crop((xmin, ymin, xmax, ymax))
                        #is_object = check_binary_img_fraction(bbox_crop)
                        
                        if True: #is_object: # it can be switched off 
                            xmin, ymin, xmax, ymax = box
                            
                            # draw only for visualization purposes
                            draw_filt.rectangle((xmin-5, ymin-5, xmax+5, ymax+5), outline="red", width=5)
                            text_position = (xmin, ymin - 20)
                            # Print the score
                            font = ImageFont.truetype('/usr/share/fonts/truetype/freefont/FreeSansBold.ttf', 16)
                            draw_filt.text(text_position, f"C: {str(np.round(score, 3))[:5]}", fill="black", font=font)
                            #draw_filt.text((xmin,ymax), str(np.round(avg_color,0)), (0,0,0), font=font)
                            
                            # save annotations for current tile
                            bboxes_list.append( 
                                        {'xmin': int(np.round(xmin,0)), 
                                        'ymin': int(np.round(ymin,0)), 
                                        'xmax': int(np.round(xmax,0)), 
                                        'ymax': int(np.round(ymax,0)) } )

        if len(bboxes_list) > 0: # only save if there is annotation above threshold ! (and possibly after filtering)
        
            # save image crop for visual testing purposes
            image_target.save(args.output_folder+'train_'+ tile_names_compressed[tile])
            # save final dictionary:
            dict_to_save['Bounding_boxes'] = bboxes_list
            
            # Convert dictionary to a nicely formatted JSON string
            json_str = json.dumps(dict_to_save, indent=4)
            
            # Specify the file path where you want to save the JSON
            file_path = args.output_folder+tile_names_compressed[tile].replace('.jpg', '.json')
            
            # Open the file in write mode and write the JSON string
            with open(file_path, 'w') as json_file:
                json_file.write(json_str)