from pathlib import Path
import nibabel as nib
import numpy as np
import tqdm


def convert_to_binary_mask(input_path, output_path):
    # convert single BraTS mask to binary mask (0 = background, 1 = foreground)

    # load the file
    img = nib.load(input_path)
    mask = img.get_fdata().astype(np.uint8)
    
    # create binary mask: all non-zero are 1 
    binary_mask = (mask > 0).astype(np.uint8)
    
    # save with same filename in output folder
    binary_img = nib.Nifti1Image(binary_mask, img.affine, img.header)
    nib.save(binary_img, output_path)
    
    print(f"converted: {input_path.name}")


def batch_convert_masks(input_folder, output_folder):
    input_folder = Path(input_folder)
    output_folder = Path(output_folder)
    
    output_folder.mkdir(parents=True, exist_ok=True)
    
    # find all .nii.gz files
    mask_files = sorted(input_folder.glob("*.nii.gz"))
    
    if not mask_files:
        print("no .nii.gz files found in the input folder!")
        return
    
    print(f"found {len(mask_files)} mask files to convert\n")
    
    for mask_file in tqdm.tqdm(mask_files, desc="converting masks"):
        output_file = output_folder / mask_file.name  
        
        try:
            convert_to_binary_mask(mask_file, output_file)
        except Exception as e:
            print(f"error processing {mask_file.name}: {e}")
    
    print("done")


if __name__ == "__main__":
    INPUT_FOLDER = r"/run/media/amina/disk/dataset/BTReportBraTS23/binary_data/masks"          # ← Change this
    OUTPUT_FOLDER = r"/run/media/amina/disk/dataset/BTReportBraTS23/binary_data/binary_masks"        # ← Change this
    
    batch_convert_masks(INPUT_FOLDER, OUTPUT_FOLDER)