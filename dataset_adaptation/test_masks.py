import os
import numpy as np
import pandas as pd
import nibabel as nib
import cv2
from tqdm import tqdm
from pathlib import Path

def calculate_dice_coefficient(mask1, mask2):
    # Calculate intersection and Dice score
    intersection = np.logical_and(mask1, mask2).sum()
    dice_coefficient = (2.0 * intersection) / (mask1.sum() + mask2.sum())
    return dice_coefficient


def calculate_iou(mask1, mask2):
    """Calculate Intersection over Union (IoU)"""
    mask1 = mask1.astype(bool)
    mask2 = mask2.astype(bool)
    intersection = np.logical_and(mask1, mask2).sum()
    union = mask1.sum() + mask2.sum() - intersection
    
    if union == 0:
        return 1.0 if intersection == 0 else 0.0
    return intersection / union

def evaluate_metrics_from_folders(
    pred_folder: str,
    gt_folder: str,
    threshold: float
):
    """
    Evaluate Dice and IoU between predicted saliency maps (.png) and GT masks (.nii.gz)
    
    Args:
        pred_folder: Path to folder containing predicted .png files (e.g. saliency maps)
        gt_folder:   Path to folder containing ground truth .nii.gz files (e.g. ...-seg.nii.gz)
        threshold:   Threshold to binarize the saliency map
    """
    
    print(f"Evaluating metrics...")
    print(f"Predictions: {pred_folder}")
    print(f"Ground Truth: {gt_folder}\n")

    results = []
    pred_files = [f for f in os.listdir(pred_folder) if f.endswith('.png')]

    if not pred_files:
        print("No PNG files found in prediction folder!")
        return

    for pred_name in tqdm(pred_files, desc="Computing metrics"):
        try:
            # Extract base name (e.g., "BraTS-GLI-00002-000")
            base_name = pred_name.replace('.png', '')
            # base_name = base_name.replace("-t2f", "-seg")
            
            # Find corresponding GT mask: base_name + "-seg.nii.gz"
            # gt_filename = f"{base_name}.nii.gz"
            # gt_path = os.path.join(gt_folder, gt_filename)

            # if not os.path.exists(gt_path):
            #     print(f"GT mask not found: {gt_filename}")
            #     continue

            # gt_nii = nib.load(gt_path)
            # gt_volume = gt_nii.get_fdata()
            # z = np.argmax(gt_volume.mean(axis=(0, 1)))
            # gt_slice = (gt_volume[:, :, z] > 0).astype(np.uint8)

            # === Load Predicted Saliency Map (.png) ===
            mask_path = os.path.join(gt_folder, pred_name)
            gt_slice = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            pred_path = os.path.join(pred_folder, pred_name)
            pred_img = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)
            
            if pred_img is None:
                print(f"✗ Could not read prediction: {pred_name}")
                continue

            # Normalize and binarize
            pred_norm = pred_img.astype(np.float32) / 255.0
            pred_binary = (pred_norm > threshold).astype(np.uint8)

            # Resize prediction to match GT slice size
            if pred_binary.shape != gt_slice.shape:
                pred_binary = cv2.resize(pred_binary, 
                                       (gt_slice.shape[1], gt_slice.shape[0]),
                                       interpolation=cv2.INTER_NEAREST)

            # === Compute Metrics ===
            dice = calculate_dice_coefficient(gt_slice, pred_binary)
            iou = calculate_iou(gt_slice, pred_binary)

            results.append({
                'image_id': base_name,
                'dice': round(dice, 4),
                'iou': round(iou, 4),
                'threshold': threshold,
                'gt_pixels': int(gt_slice.sum()),
                'pred_pixels': int(pred_binary.sum())
            })

        except Exception as e:
            print(f"Error processing {pred_name}: {e}")
            continue

    # === Save Results ===
    if results:
        df = pd.DataFrame(results)
        
        # Summary statistics
        mean_dice = df['dice'].mean()
        mean_iou = df['iou'].mean()
        
        print("\n" + "="*60)
        print(f"FINAL RESULTS (Threshold = {threshold})")
        print("="*60)
        print(f"Number of images evaluated : {len(df)}")
        print(f"Mean Dice Score            : {mean_dice:.4f}")
        print(f"Mean IoU Score             : {mean_iou:.4f}")
        print(f"Min Dice                   : {df['dice'].min():.4f}")
        print(f"Max Dice                   : {df['dice'].max():.4f}")
        
    else:
        print("No valid pairs were processed.")

    

# Example usage:
results_df = evaluate_metrics_from_folders(
    pred_folder="/mnt/d/dataset/biomedclip_finetuning/2D_saliency_map",  
    gt_folder="/mnt/d/dataset/BTReportBraTS23/binary_data/2D/masks",
    threshold=0.35
)