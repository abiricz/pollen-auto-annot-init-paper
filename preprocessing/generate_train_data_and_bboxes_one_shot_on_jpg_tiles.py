# Copyright 2025 András Biricz. Licensed under the Apache License, Version 2.0.

import numpy as np
import os
from tqdm import tqdm
import argparse
from PIL import Image
from copy import deepcopy
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import pipeline
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
import json
import re


# Add arguments
parser = argparse.ArgumentParser()
parser.add_argument("--data_parent_path", type=str, required=True)
parser.add_argument("--current_slide_name", type=str, required=True)
parser.add_argument("--query_image_path", type=str, required=True)
parser.add_argument("--output_folder", type=str, required=True)
parser.add_argument("--device", type=str, required=False, default='cpu')
parser.add_argument("--confidence", type=float, required=False, default=0.35) # modify if needed ! 
parser.add_argument("--pollen_name", type=str, required=True) # give to be able to unite naming


# Parse arguments
args = parser.parse_args()

data_parent_path = args.data_parent_path
current_slide_name = args.current_slide_name
query_image_path = args.query_image_path
output_folder = args.output_folder
device = args.device
pollen_name = args.pollen_name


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

## end of functions 


# set paths
current_folder = data_parent_path + current_slide_name + '/' # make it a folder with slash at the end
print('CURRENT PATH', current_folder)

# locate files
tile_names_compressed = np.array( sorted([ i for i in os.listdir(current_folder) if '.jpg' in i ]) )


## Main code
query_image = Image.open(query_image_path).convert("RGB")
#query_image_2 = Image.open(query_image_path.replace('.'+query_image_path.split('.')[-1], '_2.'+query_image_path.split('.')[-1])).convert("RGB")

os.makedirs(args.output_folder, exist_ok=True)


checkpoint = "google/owlvit-base-patch32"
#checkpoint = "google/owlvit-base-patch16"
detector = pipeline(model=checkpoint, task="zero-shot-object-detection")

model = AutoModelForZeroShotObjectDetection.from_pretrained(checkpoint).to(device)
processor = AutoProcessor.from_pretrained(checkpoint)


for tile in tqdm(range(len(tile_names_compressed))): 
    
    # dataframe info for this tile
    dict_to_save = {}
    bboxes_list = []
    
    # read current tile
    img_pil = Image.open( os.path.join(data_parent_path+current_slide_name, tile_names_compressed[tile]) )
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
    
    ## one shot model preprocess and predict
    inputs = processor(images=image_target, query_images=query_image, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}  # Move inputs to GPU if device is gpu

    with torch.no_grad():
        outputs = model.image_guided_detection(**inputs)
        target_sizes = torch.tensor([image_target.size[::-1]]).to(device)
        results = processor.post_process_image_guided_detection(outputs=outputs, target_sizes=target_sizes)[0]
    
    # get predictions  
    boxes = results["boxes"].tolist()
    scores = results["scores"].tolist()
    
    ## filtering zero shot boxes based on their size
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
            if score > args.confidence: # add threshold for prediction confidence  - CHANGE IF NEEDED !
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
                        draw_filt.text(text_position, f"C: {np.round(score, 3)}", fill="black", font=font)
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