#!/bin/bash

# custom config

python saliency_maps/generate_saliency_maps.py \
--input-path /mnt/d/dataset/BTReportBraTS23/data/train_images \
--output-path /mnt/d/dataset/biomedclip_finetuning_32/saliency_map_outputs/masks \
--val-path /mnt/d/dataset/BTReportBraTS23/data/val_images \
--model-name BiomedCLIP \
--finetuned \
--hyper-opt \
--json-path /mnt/d/dataset/BTReportBraTS23/text.json \
--device cuda \
--reproduce


python postprocessing/postprocess_saliency_maps.py \
--input-path /mnt/d/dataset/BTReportBraTS23/data/train_images \
--output-path /mnt/d/dataset/biomedclip_finetuning_32/coarse_outputs/masks \
--sal-path /mnt/d/dataset/biomedclip_finetuning_32/saliency_map_outputs/masks \
--postprocess kmeans \
--filter

python segment-anything/prompt_sam.py \
--input /mnt/d/dataset/BTReportBraTS23/data/train_images \
--mask-input /mnt/d/dataset/biomedclip_finetuning/coarse_outputs/masks \
--output /mnt/d/dataset/biomedclip_finetuning/sam_outputs/masks_both2 \
--model-type vit_h \
--checkpoint /mnt/d/dataset/sam_checkpoints/sam_vit_h_4b8939.pth \
--prompts both

# Enter the path to your dataset
DATASET=$1

python saliency_maps/generate_saliency_maps.py \
--input-path ${DATASET}/images \
--output-path saliency_map_outputs/${DATASET}/masks \
--val-path ${DATASET}/val_images \
--model-name BiomedCLIP \
--finetuned \
--hyper-opt \
--val-path ${DATASET}/val_images

python postprocessing/postprocess_saliency_maps.py \
--input-path ${DATASET}/images \
--output-path coarse_outputs/${DATASET}/masks \
--sal-path saliency_map_outputs/${DATASET}/masks \
--postprocess kmeans \
--filter
# --num-contours 2 # number of contours to extract, for lungs, use 2 contours

python segment-anything/prompt_sam.py \
--input ${DATASET}/images \
--mask-input coarse_outputs/${DATASET}/masks \
--output sam_outputs/${DATASET}/masks \
--model-type vit_h \
--checkpoint segment-anything/sam_checkpoints/sam_vit_h_4b8939.pth \
--prompts boxes \
# --multicontour # for lungs, use this flag
