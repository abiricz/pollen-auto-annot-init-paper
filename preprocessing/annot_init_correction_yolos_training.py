# Copyright 2025 András Biricz. Licensed under the Apache License, Version 2.0.

import torch
from torch.utils.data import DataLoader
TORCH_VERSION = ".".join(torch.__version__.split(".")[:2])
CUDA_VERSION = torch.__version__.split("+")[-1]
print("torch: ", TORCH_VERSION, "; cuda: ", CUDA_VERSION)

import os
import sys
sys.path.append('../coco_eval_004')
#from transformers import DetrForObjectDetection, DetrImageProcessor
from transformers import AutoFeatureExtractor
from transformers import AutoModelForObjectDetection
import torch

import roboflow
import supervision
import transformers
import pytorch_lightning

from pycocotools.coco import COCO

import numpy as np
import argparse

from PIL import Image
import numpy as np
import pytorch_lightning as pl
from pytorch_lightning import Trainer


print(
    "roboflow:", roboflow.__version__, 
    "; supervision:", supervision.__version__, 
    "; transformers:", transformers.__version__, 
    "; pytorch_lightning:", pytorch_lightning.__version__
)



class CocoDetection_data():
    
    def __init__(
        self, 
        patching_root_dir: str,
        annotation_file_path: str,
        image_processor, 
    ):
        self.patching_root_dir = patching_root_dir
        self.annotation_file_path = annotation_file_path
        self.image_processor = image_processor

        # init coco object
        self.coco = COCO(self.annotation_file_path)

        # Print categories
        self.categories = self.coco.loadCats(self.coco.getCatIds())
        self.catIds = coco_train.getCatIds()
        print("Categories:", self.categories)
        
        # Print images
        self.images = self.coco.loadImgs(self.coco.getImgIds())
        self.num_images = len(self.images)
        print("Images:", self.num_images)
        
        # Print annotations
        self.annotations = self.coco.loadAnns(self.coco.getAnnIds())
        print("Annotations:", len(self.annotations))
        
    
    def __len__(self):
        return self.num_images

    
    def __getitem__(self, idx):

        # query the image json part for current image
        img_json = self.coco.loadImgs(idx)[0]
        
        # assembly full path to load image
        current_img_abspath = os.path.join( self.patching_root_dir, 
                                            img_json['Tile_info']['Scan_name'], 
                                            img_json['file_name'] )
        
        # here read image from disk as PIL then convert to numpy 
        img = np.array(Image.open(current_img_abspath).convert('RGB'))

        # get annotations assigned to the current image
        annIds = self.coco.getAnnIds(imgIds=img_json['id'], catIds=self.catIds)
        anns = self.coco.loadAnns(annIds)

        annotations = {'image_id': idx, 'annotations': anns}
        encoding = self.image_processor(images=img, annotations=annotations, return_tensors="pt")
        pixel_values = encoding["pixel_values"].squeeze()
        target = encoding["labels"][0]

        return pixel_values, target


class YoloS(pl.LightningModule):

     def __init__(self, lr, weight_decay):
         super().__init__()
         # replace COCO classification head with custom head
         self.model = AutoModelForObjectDetection.from_pretrained("hustvl/yolos-tiny", 
                                                             num_labels=NUM_LABELS, # HERE IT IS 2, HARDCODED !
                                                             ignore_mismatched_sizes=True)
         # see https://github.com/PyTorchLightning/pytorch-lightning/pull/1896
         self.lr = lr
         self.weight_decay = weight_decay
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

     def training_step(self, batch, batch_idx):
        loss, loss_dict = self.common_step(batch, batch_idx)     
        # logs metrics for each training_step,
        # and the average across the epoch
        self.log("train/loss", loss)  # logging metrics with a forward slash will ensure the train and validation metrics as split into 2 separate sections in the W&B workspace
        for k,v in loss_dict.items():
          self.log("train/" + k, v.item())  # logging metrics with a forward slash will ensure the train and validation metrics as split into 2 separate sections in the W&B workspace

        return loss

     def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr,
                                  weight_decay=self.weight_decay)
        
        return optimizer

     def train_dataloader(self):
        return TRAIN_DATALOADER



def collate_fn(batch):
    pixel_values = [item[0] for item in batch]
    encoding = feature_extractor.pad(pixel_values, return_tensors="pt")
    labels = [item[1] for item in batch]
    batch = {}
    batch['pixel_values'] = encoding['pixel_values']
    batch['labels'] = labels
    return batch


## MAIN
if __name__ == "__main__":

    # define and parse arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("--patching_root_dir", type=str, required=True)
    parser.add_argument("--annot_coco_path", type=str, required=True)
    parser.add_argument('--model_save_ckp_path', type=str, required=True)
    parser.add_argument("--num_labels", type=int, required=True) # number of different pollen types in coco json file for given dataset
    parser.add_argument("--cuda_nums", type=str, required=False, default='0') # '0,1' or else works for multi GPU training
    parser.add_argument("--num_epochs", type=int, required=False, default=10) # '0,1' or else works for multi GPU training
    parser.add_argument("--lr", type=int, required=False, default=2.5e-5) # '0,1' or else works for multi GPU training
    parser.add_argument("--weight_decay", type=int, required=False, default=1e-4) # '0,1' or else works for multi GPU training
    parser.add_argument("--size", type=int, required=False, default=512)
    parser.add_argument("--max_size", type=int, required=False, default=800)

    args = parser.parse_args()
    patching_root_dir = args.patching_root_dir
    annot_coco_path = args.annot_coco_path
    model_save_ckp_path = args.model_save_ckp_path
    cuda_nums = args.cuda_nums
    num_epochs = args.num_epochs
    lr = args.lr
    weight_decay = args.weight_decay 
    size = args.size
    max_size = args.max_size

    # settings
    os.environ['CUDA_VISIBLE_DEVICES'] = cuda_nums # limit to current ONE device only !
    DEVICE = torch.device(f'cuda' if torch.cuda.is_available() else 'cpu')

    NUM_LABELS = args.num_labels
    feature_extractor = AutoFeatureExtractor.from_pretrained("hustvl/yolos-tiny", size=size, max_size=max_size)


    # init coco
    coco_train = COCO(annot_coco_path)
    print( coco_train.info() )


    # init dataset
    TRAIN_DATASET = CocoDetection_data(
        patching_root_dir=patching_root_dir,
        annotation_file_path=annot_coco_path,
        image_processor=feature_extractor )


    # init dataloader
    TRAIN_DATALOADER = DataLoader(dataset=TRAIN_DATASET, collate_fn=collate_fn, 
                                batch_size=8, shuffle=True, num_workers=8)


    # init model
    model = YoloS(lr=lr, weight_decay=weight_decay)
    model.train()
    print('DEVICE:', DEVICE)
    model.to(DEVICE)


    # fit model
    trainer = Trainer(max_epochs=num_epochs, gradient_clip_val=0.1, accumulate_grad_batches=8)
    trainer.fit(model)

    os.makedirs(os.path.dirname(model_save_ckp_path), exist_ok=True)
    # save model
    torch.save(model.state_dict(), model_save_ckp_path)

