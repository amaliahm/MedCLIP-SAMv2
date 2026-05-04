import os
import numpy as np
from PIL import Image
import nibabel as nib  # pip install nibabel

def create_2d_slices(base_dir, images_folder, masks_folder):

    # Create output directories
    output_dir = os.path.join(base_dir, '2D')
    images_2d_dir = os.path.join(output_dir, 'images')
    masks_2d_dir = os.path.join(output_dir, 'masks')
    
    os.makedirs(images_2d_dir, exist_ok=True)
    os.makedirs(masks_2d_dir, exist_ok=True)
    
    # Get all mask files
    mask_files = [f for f in os.listdir(masks_folder) if f.endswith('-seg.nii.gz')]
    
    print(f"Found {len(mask_files)} mask files to process.")
    
    for mask_file in mask_files:
        mask_path = os.path.join(masks_folder, mask_file)
        
        # Extract base name (e.g., BraTS-GLI-00011-000)
        base_name = mask_file.replace('-seg.nii.gz', '')
        
        # Corresponding image file
        image_file = f"{base_name}-t2f.nii.gz"
        image_path = os.path.join(images_folder, image_file)
        
        if not os.path.exists(image_path):
            print(f"Warning: Image not found for {base_name}, skipping.")
            continue
        
        try:
            # Load mask
            mask_nii = nib.load(mask_path)
            mask_data = mask_nii.get_fdata()  # Shape: (H, W, D)
            
            # Load image
            image_nii = nib.load(image_path)
            image_data = image_nii.get_fdata()
            
            # Ensure same dimensions
            if mask_data.shape != image_data.shape:
                print(f"Warning: Dimension mismatch for {base_name}, skipping.")
                continue
            
            # Calculate tumor pixels per slice (assuming tumor is non-zero in mask)
            tumor_pixels_per_slice = np.sum(mask_data > 0, axis=(0, 1))  # Sum over height and width for each depth slice
            
            # Find slice with maximum tumor pixels
            best_slice_idx = int(np.argmax(tumor_pixels_per_slice))
            max_pixels = tumor_pixels_per_slice[best_slice_idx]
            
            if max_pixels == 0:
                print(f"Warning: No tumor found in {base_name}, skipping.")
                continue
            
            # Extract slices
            best_mask_slice = mask_data[:, :, best_slice_idx]
            best_image_slice = image_data[:, :, best_slice_idx]
            
            # Normalize and convert to uint8 for PNG
            # For mask: usually 0/1/2/3/... labels → keep as is or binarize
            mask_img = (best_mask_slice > 0).astype(np.uint8) * 255  # Binary mask for visualization
            
            # For image: normalize to 0-255
            img_min, img_max = best_image_slice.min(), best_image_slice.max()
            if img_max > img_min:
                image_norm = ((best_image_slice - img_min) / (img_max - img_min) * 255).astype(np.uint8)
            else:
                image_norm = np.zeros_like(best_image_slice, dtype=np.uint8)
            
            # Save as PNG
            mask_png_path = os.path.join(masks_2d_dir, f"{base_name}_slice_{best_slice_idx:03d}.png")
            image_png_path = os.path.join(images_2d_dir, f"{base_name}_slice_{best_slice_idx:03d}.png")
            
            Image.fromarray(mask_img).save(mask_png_path)
            Image.fromarray(image_norm).save(image_png_path)
            
            print(f"Processed {base_name} | Best slice: {best_slice_idx} | Tumor pixels: {max_pixels}")
            
        except Exception as e:
            print(f"Error processing {base_name}: {e}")


if __name__ == "__main__":
    create_2d_slices(
        base_dir='/mnt/d/dataset/BTReportBraTS23/binary_data',           # Current directory or set absolute path
        images_folder='/mnt/d/dataset/BTReportBraTS23/binary_data/images',
        masks_folder='/mnt/d/dataset/BTReportBraTS23/binary_data/binary_masks'    # Change if your masks folder has different name
    )