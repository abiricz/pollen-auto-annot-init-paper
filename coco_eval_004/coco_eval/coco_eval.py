"""
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved

COCO evaluator that works in distributed mode.

Taken directly from Meta's DETR repository: https://github.com/facebookresearch/detr/blob/main/datasets/coco_eval.py.

Mostly copy-paste from https://github.com/pytorch/vision/blob/edfd5a7/references/detection/coco_eval.py
The difference is that there is less copy-pasting from pycocotools
in the end of the file, as python3 can suppress prints with contextlib
"""
import os
import contextlib
import copy
import numpy as np

from pycocotools.cocoeval import COCOeval
from pycocotools.coco import COCO

from coco_eval.utils import all_gather


class CocoEvaluator(object):
    def __init__(self, coco_gt, iou_types):
        assert isinstance(iou_types, (list, tuple))
        coco_gt = copy.deepcopy(coco_gt)
        self.coco_gt = coco_gt

        self.iou_types = iou_types
        self.coco_eval = {}
        for iou_type in iou_types:
            self.coco_eval[iou_type] = COCOeval(coco_gt, iouType=iou_type)

        self.img_ids = []
        self.eval_imgs = {k: [] for k in iou_types}

    def update(self, results):
        img_ids = list(np.unique([res['image_id'] for res in results]))
        self.img_ids.extend(img_ids)

        for iou_type in self.iou_types:
            # suppress pycocotools prints
            with open(os.devnull, 'w') as devnull:
                with contextlib.redirect_stdout(devnull):
                    coco_dt = COCO.loadRes(self.coco_gt, results) if results else COCO()
            coco_eval = self.coco_eval[iou_type]

            coco_eval.cocoDt = coco_dt
            coco_eval.params.imgIds = list(img_ids)
            img_ids, eval_imgs = evaluate(coco_eval)

            self.eval_imgs[iou_type].append(eval_imgs)

    def synchronize_between_processes(self):
        for iou_type in self.iou_types:
            self.eval_imgs[iou_type] = np.concatenate(self.eval_imgs[iou_type], 2)
            create_common_coco_eval(self.coco_eval[iou_type], self.img_ids, self.eval_imgs[iou_type])

    def accumulate(self):
        for coco_eval in self.coco_eval.values():
            coco_eval.accumulate()

    def summarize(self):
        for iou_type, coco_eval in self.coco_eval.items():
            print("IoU metric: {}".format(iou_type))
            coco_eval.summarize()


#### ADDED

class CocoEvaluatorCustom(CocoEvaluator):
    def __init__(self, coco_gt, iou_types, max_dets=5000):
        super().__init__(coco_gt, iou_types)
        self.max_dets = max_dets
        for iou_type in iou_types:
            if iou_type in self.coco_eval:
                # Update maxDets in params for each iou_type
                self.coco_eval[iou_type].params.maxDets = [1, 10, max_dets]


    def _summarize(self, coco_eval, ap=1, iouThr=None, areaRng='all', maxDets=100):
        """
        Custom summarize function to compute specific metrics.
        """
        p = coco_eval.params
        iStr = ' {:<18} {} @[ IoU={:<9} | area={:>6s} | maxDets={:>3d} ] = {:0.3f}'
        titleStr = 'Average Precision' if ap == 1 else 'Average Recall'
        typeStr = '(AP)' if ap == 1 else '(AR)'
        iouStr = '{:0.2f}:{:0.2f}'.format(p.iouThrs[0], p.iouThrs[-1]) if iouThr is None else '{:0.2f}'.format(iouThr)

        aind = [i for i, aRng in enumerate(p.areaRngLbl) if aRng == areaRng]
        mind = [i for i, mDet in enumerate(p.maxDets) if mDet == maxDets]
        if ap == 1:
            # dimension of precision: [TxRxKxAxM]
            s = coco_eval.eval['precision']
            # IoU
            if iouThr is not None:
                t = np.where(iouThr == p.iouThrs)[0]
                s = s[t]
            s = s[:, :, :, aind, mind]
        else:
            # dimension of recall: [TxKxAxM]
            s = coco_eval.eval['recall']
            if iouThr is not None:
                t = np.where(iouThr == p.iouThrs)[0]
                s = s[t]
            s = s[:, :, aind, mind]
        mean_s = -1 if len(s[s > -1]) == 0 else np.mean(s[s > -1])
        print(iStr.format(titleStr, typeStr, iouStr, areaRng, maxDets, mean_s))
        return mean_s

    def summarize(self):
        """
        Custom summarize function to add specific IoU-based recall metrics at IoU=0.5 and IoU=0.75.
        """
        for iou_type, coco_eval in self.coco_eval.items():
            print(f"\nIoU metric: {iou_type}")
            
            ## Print default metrics
            #coco_eval.summarize()

            # Custom summaries
            def _summarize_custom(maxDets):
                stats = np.zeros((6,))
                stats[0] = self._summarize(coco_eval, ap=1, maxDets=maxDets)
                stats[1] = self._summarize(coco_eval, ap=1, iouThr=.5, maxDets=maxDets)
                stats[2] = self._summarize(coco_eval, ap=1, iouThr=.75, maxDets=maxDets)
                #stats[3] = self._summarize(coco_eval, ap=1, areaRng='small', maxDets=maxDets)
                #stats[4] = self._summarize(coco_eval, ap=1, areaRng='medium', maxDets=maxDets)
                #stats[5] = self._summarize(coco_eval, ap=1, areaRng='large', maxDets=maxDets)
                stats[3] = self._summarize(coco_eval, ap=0, maxDets=maxDets)
                #stats[7] = self._summarize(coco_eval, ap=0, maxDets=10)
                #stats[8] = self._summarize(coco_eval, ap=0, maxDets=maxDets)
                #stats[9] = self._summarize(coco_eval, ap=0, areaRng='small', maxDets=maxDets)
                #stats[10] = self._summarize(coco_eval, ap=0, areaRng='medium', maxDets=maxDets)
                #stats[11] = self._summarize(coco_eval, ap=0, areaRng='large', maxDets=maxDets)

                # Additional Recall Metrics for IoU=0.5 and IoU=0.75
                stats[4] = self._summarize(coco_eval, ap=0, iouThr=.5, maxDets=maxDets)
                stats[5] = self._summarize(coco_eval, ap=0, iouThr=.75, maxDets=maxDets)
                
                return stats

            # Get the extended stats with additional custom metrics
            coco_eval.stats = _summarize_custom(maxDets=self.max_dets)

            # Display additional custom metrics for recall at IoU=0.5 and 0.75
            #print("\nAdditional Recall Metrics:")
            #print(f"Average Recall (AR) @[ IoU=0.50 | area=all | maxDets={self.max_dets} ] = {stats[12]:.3f}")
            #print(f"Average Recall (AR) @[ IoU=0.75 | area=all | maxDets={self.max_dets} ] = {stats[13]:.3f}")


#### UNTIL



def merge(img_ids, eval_imgs):
    all_img_ids = all_gather(img_ids)
    all_eval_imgs = all_gather(eval_imgs)

    merged_img_ids = []
    for p in all_img_ids:
        merged_img_ids.extend(p)

    merged_eval_imgs = []
    for p in all_eval_imgs:
        merged_eval_imgs.append(p)

    merged_img_ids = np.array(merged_img_ids)
    merged_eval_imgs = np.concatenate(merged_eval_imgs, 2)

    # keep only unique (and in sorted order) images
    merged_img_ids, idx = np.unique(merged_img_ids, return_index=True)
    merged_eval_imgs = merged_eval_imgs[..., idx]

    return merged_img_ids, merged_eval_imgs


def create_common_coco_eval(coco_eval, img_ids, eval_imgs):
    img_ids, eval_imgs = merge(img_ids, eval_imgs)
    img_ids = list(img_ids)
    eval_imgs = list(eval_imgs.flatten())

    coco_eval.evalImgs = eval_imgs
    coco_eval.params.imgIds = img_ids
    coco_eval._paramsEval = copy.deepcopy(coco_eval.params)


#################################################################
# From pycocotools, just removed the prints and fixed
# a Python3 bug about unicode not defined
#################################################################


def evaluate(self):
    '''
    Run per image evaluation on given images and store results (a list of dict) in self.evalImgs
    :return: None
    '''
    # tic = time.time()
    # print('Running per image evaluation...')
    p = self.params
    # add backward compatibility if useSegm is specified in params
    if p.useSegm is not None:
        p.iouType = 'segm' if p.useSegm == 1 else 'bbox'
        print('useSegm (deprecated) is not None. Running {} evaluation'.format(p.iouType))
    # print('Evaluate annotation type *{}*'.format(p.iouType))
    p.imgIds = list(np.unique(p.imgIds))
    if p.useCats:
        p.catIds = list(np.unique(p.catIds))
    p.maxDets = sorted(p.maxDets)
    self.params = p

    self._prepare()
    # loop through images, area range, max detection number
    catIds = p.catIds if p.useCats else [-1]

    if p.iouType == 'segm' or p.iouType == 'bbox':
        computeIoU = self.computeIoU
    elif p.iouType == 'keypoints':
        computeIoU = self.computeOks
    self.ious = {
        (imgId, catId): computeIoU(imgId, catId)
        for imgId in p.imgIds
        for catId in catIds}

    evaluateImg = self.evaluateImg
    maxDet = p.maxDets[-1]
    evalImgs = [
        evaluateImg(imgId, catId, areaRng, maxDet)
        for catId in catIds
        for areaRng in p.areaRng
        for imgId in p.imgIds
    ]
    # this is NOT in the pycocotools code, but could be done outside
    evalImgs = np.asarray(evalImgs).reshape(len(catIds), len(p.areaRng), len(p.imgIds))
    self._paramsEval = copy.deepcopy(self.params)
    # toc = time.time()
    # print('DONE (t={:0.2f}s).'.format(toc-tic))
    return p.imgIds, evalImgs

#################################################################
# end of straight copy from pycocotools, just removing the prints
#################################################################
