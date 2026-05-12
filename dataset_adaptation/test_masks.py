import os
import numpy as np
import pandas as pd
import nibabel as nib
import cv2
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

def calculate_dice_coefficient(mask1, mask2):
    mask1 = mask1.astype(bool)
    mask2 = mask2.astype(bool)
    intersection = np.logical_and(mask1, mask2).sum()
    union = mask1.sum() + mask2.sum()
    return (2.0 * intersection) / union if union > 0 else 0.0

def calculate_iou(mask1, mask2):
    mask1 = mask1.astype(bool)
    mask2 = mask2.astype(bool)
    intersection = np.logical_and(mask1, mask2).sum()
    union = mask1.sum() + mask2.sum() - intersection
    return intersection / union if union > 0 else 0.0


def evaluate_with_debug(
    pred_folder: str,
    gt_folder: str,
    threshold: float,
    save_vis: bool = False
):
    results = []
    pred_files = sorted([f for f in os.listdir(pred_folder) if f.endswith('.png')])

    zero_dice_count = 0
    empty_gt_count = 0
    empty_pred_count = 0

    vis_dir = Path("evaluation_visualizations")
    if save_vis:
        vis_dir.mkdir(exist_ok=True)

    for pred_name in tqdm(pred_files, desc="Evaluating"):
        try:
            pred_path = os.path.join(pred_folder, pred_name)
            gt_path = os.path.join(gt_folder, pred_name)   # same filename assumption

            pred_img = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)
            gt_img = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)

            if pred_img is None or gt_img is None:
                print(f"Missing file: {pred_name}")
                continue

            # Binarize
            pred_binary = (pred_img.astype(np.float32) / 255.0 > threshold).astype(np.uint8)
            gt_binary = (gt_img > 127).astype(np.uint8)   # robust for 0/255 masks

            dice = calculate_dice_coefficient(gt_binary, pred_binary)
            if dice==0:
                print(pred_name)
                continue
            iou = calculate_iou(gt_binary, pred_binary)

            results.append({
                'image_id': pred_name.replace('.png', ''),
                'dice': dice,
                'iou': iou,
                'gt_pixels': int(gt_binary.sum()),
                'pred_pixels': int(pred_binary.sum())
            })

            if dice == 0:
                zero_dice_count += 1
                if gt_binary.sum() == 0 and pred_binary.sum() > 0:
                    empty_gt_count += 1
                elif pred_binary.sum() == 0 and gt_binary.sum() > 0:
                    empty_pred_count += 1

        except Exception as e:
            print(f"Error on {pred_name}: {e}")

    df = pd.DataFrame(results)
    
    print("\n" + "="*80)
    print("FINAL EVALUATION RESULTS")
    print("="*80)
    print(f"Total images          : {len(df)}")
    print(f"Mean Dice             : {df['dice'].mean():.4f}")
    print(f"Mean IoU              : {df['iou'].mean():.4f}")
    print(f"Zero Dice cases       : { (df['dice'] == 0).sum() }  ({(df['dice']==0).mean()*100:.1f}%)")
    print(f"Max Dice              : {df['dice'].max():.4f}")
    print(f"Max IoU               : {df['iou'].max():.4f}")
    print(f"Min Dice              : {df['dice'].min():.4f}")
    print(f"Min IoU               : {df['iou'].min():.4f}")

    # Save
    df.to_csv("evaluation_results.csv", index=False)

evaluate_with_debug("/mnt/dataset/biomedclip_finetuning_64/2D_saliency_maps", "/mnt/dataset/BTReportBraTS23/binary_data/2D/masks", 0.35)