# Copyright 2025 András Biricz. Licensed under the Apache License, Version 2.0.

import numpy as np
import os
import argparse
import json


########################################################################
## CREATE THESE HEADERS FOR EACH DATASET !

def create_coco_dataset_header_swedish():
    coco_dataset = {
        "info": {
            "description": "Pollen auto annot init paper",
            "version": "Phase1",
            "year": "2024",
            "contributor": "CREATOR",
            "date_created": "2024 Q4"
        },
        "licenses": [
                    {
                "id": 1,
                "name": "TBD",
                "url": "TBD"
            }
                    ],
        "categories": [
            {
                "id": 0,
                "name": "alnus_glu_inc",
                "supercategory": "pollen"
            },
            {
                "id": 1,
                "name": "betula_pendula",
                "supercategory": "pollen"
            },
            {
                "id": 2,
                "name": "corylus_avellana",
                "supercategory": "pollen"
            },
            {
                "id": 3,
                "name": "quercus_robur",
                "supercategory": "pollen"
            },
            {
                "id": 4,
                "name": "ulmus_glabra",
                "supercategory": "pollen"
            }
        ],
        "images": [],
        "annotations": [],
    }
    
    cat_to_id_dict = dict( zip([ k['name'] for k in coco_dataset['categories'] ], 
                           [ k['id'] for k in coco_dataset['categories'] ]) )

    print('\n\ncat_to_id_dict:', cat_to_id_dict)
    
    return coco_dataset, cat_to_id_dict
    
########################################################################

def create_coco_dataset_header_hungary():
    coco_dataset = {
        "info": {
            "description": "NNK Reference Dataset",
            "version": "0.1",
            "year": "2024",
            "contributor": "CREATOR",
            "date_created": "2024 Q4"
        },
        "licenses": [
                    {
                "id": 1,
                "name": "TBD",
                "url": "TBD"
            }
                    ],
        "categories": [
            {
                "id": 0,
                "name": "ambrosia_artemisifolia",
                "supercategory": "pollen"

            },
            {
                "id": 1,
                "name": "iva_xanthiifolia",
                "supercategory": "pollen"
            }
        ],
        "images": [],
        "annotations": [],
    }
    
    cat_to_id_dict = dict( zip([ k['name'] for k in coco_dataset['categories'] ], 
                           [ k['id'] for k in coco_dataset['categories'] ]) )

    print('\n\ncat_to_id_dict:', cat_to_id_dict)
    
    return coco_dataset, cat_to_id_dict

########################################################################

def create_coco_dataset_header_mediterranean():
    coco_dataset = {
        "info": {
            "description": "Mediterranean Dataset",
            "version": "0.1",
            "year": "recently",
            "contributor": "check paper",
            "date_created": "recently"
        },
        "licenses": [
                    {
                "id": 1,
                "name": "TBD",
                "url": "TBD"
            }
                    ],
        "categories": [
            {
                "id": 0,
                "name": "mediterranean_casuarina",
                "supercategory": "pollen"
            },
            {
                "id": 1,
                "name": "mediterranean_cheno",
                "supercategory": "pollen"
            },
            {
                "id": 2,
                "name": "mediterranean_olea",
                "supercategory": "pollen"
            },
            {
                "id": 3,
                "name": "mediterranean_palmaceae",
                "supercategory": "pollen"
            },
            {
                "id": 4,
                "name": "mediterranean_rumex",
                "supercategory": "pollen"
            }
        ],
        "images": [],
        "annotations": [],
    }
    
    cat_to_id_dict = dict( zip([ k['name'] for k in coco_dataset['categories'] ], 
                           [ k['id'] for k in coco_dataset['categories'] ]) )

    return coco_dataset, cat_to_id_dict


########################################################################

def convert_to_coco_format(json_data, file_name, cat_to_id_dict, image_id_offset=0, annot_id_offset=0):

    coco_data_part = {}
    
    # Convert the data from the input JSON format to COCO format
    
    try:
        hPixels = int(json_data["Tile_info"]["hPixels"])
        wPixels = int(json_data["Tile_info"]["wPixels"])
    except Exception as e:
        #print(e)
        hPixels = size_x # default 
        wPixels = size_y # default
        
    
    img_data = {
        "id": image_id_offset,
        "file_name": file_name.replace(".json", ".jpg"),
        "height": hPixels,
        "width": wPixels,
        "license": 1,
        "Tile_info": json_data["Tile_info"]
    }
    
    annot_data = [
        {
            "id": annot_id_offset  + i,
            "image_id": image_id_offset,
            
            "category_id":  cat_to_id_dict[ json_data["Tile_info"]["Pollen_name"].lower() ],
            
            
            "bbox": [
                json_data["Bounding_boxes"][i]["xmin"],
                json_data["Bounding_boxes"][i]["ymin"],
                json_data["Bounding_boxes"][i]["xmax"] - json_data["Bounding_boxes"][i]["xmin"],
                json_data["Bounding_boxes"][i]["ymax"] - json_data["Bounding_boxes"][i]["ymin"],
            ],
            "area": (json_data["Bounding_boxes"][i]["xmax"] - 
                     json_data["Bounding_boxes"][i]["xmin"]) * 
                    (json_data["Bounding_boxes"][i]["ymax"] - 
                     json_data["Bounding_boxes"][i]["ymin"]) ,
            "iscrowd": 0,
            "segmentation": []
        } 
        for i in range(len(json_data["Bounding_boxes"]))
    ]
    
    coco_data_part["image"]  = img_data
    coco_data_part["annotation"] = annot_data

    return coco_data_part


def process_json_files(input_data_directory, output_coco_file, dataset):

    files_json = np.array([ i for i in sorted(os.listdir(input_data_directory)) if '.json' in i])
    
    # counter initialization to zeros 
    image_id_counter = 0
    annot_id_counter = 0
    
    # need to generate new header every time to start over !
    
    print('CURRENT DATASET:', dataset)
    
    if dataset == 'hungarian':
        coco_dataset, cat_to_id_dict = create_coco_dataset_header_hungary()
        
    elif dataset == 'swedish':
        coco_dataset, cat_to_id_dict = create_coco_dataset_header_swedish()
    
    elif dataset == 'mediterranean':
        coco_dataset, cat_to_id_dict = create_coco_dataset_header_mediterranean()
    
    else:
        print('\n\nUNSUPPORTED DATASET!\n\n')
    
    print(coco_dataset, cat_to_id_dict)    
    
    # here iterate over subset actually, or what is given
    print(files_json.shape)
    for n in range(files_json.shape[0]):
        # Load the json file
        with open(input_data_directory + files_json[n], 'r') as json_file:
            loaded_data = json.load(json_file)

        coco_data_part = convert_to_coco_format(json_data=loaded_data, 
                                                file_name=files_json[n], 
                                                cat_to_id_dict=cat_to_id_dict,
                                                image_id_offset=image_id_counter, 
                                                annot_id_offset=annot_id_counter)


        if len(coco_data_part["annotation"]) > 0:
            # Merge the current part into the global COCO dataset
            coco_dataset["images"].append(coco_data_part["image"])
            coco_dataset["annotations"].extend(coco_data_part["annotation"])
    
            image_id_counter += 1
            annot_id_counter += len(coco_data_part["annotation"]) # len(coco_dataset["annotations"])


    with open(output_coco_file, "w") as f:
        json.dump(coco_dataset, f, indent=4)



if __name__ == "__main__":

    # Parse arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_data_directory", type=str, required=True)
    parser.add_argument("--output_data_directory", type=str, required=True)
    parser.add_argument('--dataset', type=str, required=True) # ex. hungarian, swedish, ...
    parser.add_argument("--size_x", type=int, required=False, default=800)
    parser.add_argument("--size_y", type=int, required=False, default=800)

    args = parser.parse_args()
    input_data_directory = args.input_data_directory
    output_data_directory = args.output_data_directory
    dataset = args.dataset
    
    size_x = args.size_x
    size_y = args.size_y

    os.makedirs(output_data_directory, exist_ok=True)

    json_filename = os.path.basename(os.path.normpath(input_data_directory)) + ".json"

    process_json_files(input_data_directory=input_data_directory, output_coco_file=output_data_directory + json_filename, dataset=dataset)
