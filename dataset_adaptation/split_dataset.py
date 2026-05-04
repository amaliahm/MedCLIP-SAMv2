import os
import shutil
import random
from pathlib import Path
import tqdm

# ─── Configuration ────────────────────────────────────────────────────────────
SOURCE_DIR = "/mnt/d/dataset/BTReportBraTS23/BraTS-GLI/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData"          # your original dataset folder
DEST_DIR   = "/mnt/d/dataset/BTReportBraTS23/data"   # new organised folder
TRAIN_RATIO = 0.7
VAL_RATIO   = 0.1
TEST_RATIO  = 0.2
SEED        = 42
# ──────────────────────────────────────────────────────────────────────────────

def copy_file(src: Path, dst: Path):
    """Copy raw bytes only — no permission or metadata handling (NTFS-safe)."""
    with open(src, "rb") as fsrc, open(dst, "wb") as fdst:
        shutil.copyfileobj(fsrc, fdst)

def main():
    random.seed(SEED)

    source = Path(SOURCE_DIR)
    dest   = Path(DEST_DIR)

    subfolders = [f for f in source.iterdir() if f.is_dir()]
    print(f"Found {len(subfolders)} subfolders.")

    random.shuffle(subfolders)
    n       = len(subfolders)
    n_train = int(n * TRAIN_RATIO)
    n_val   = int(n * VAL_RATIO)

    train_folders = subfolders[:n_train]
    val_folders   = subfolders[n_train:n_train + n_val]
    test_folders  = subfolders[n_train + n_val:]

    print(f"Split → Train: {len(train_folders)} | Val: {len(val_folders)} | Test: {len(test_folders)}")

    splits = {
        "train": train_folders,
        "val":   val_folders,
        "test":  test_folders,
    }

    for split_name in splits:
        (dest / f"{split_name}_images").mkdir(parents=True, exist_ok=True)
        (dest / f"{split_name}_masks").mkdir(parents=True, exist_ok=True)

    copied_images = 0
    copied_masks  = 0
    missing       = []

    for split_name, folders in splits.items():
        img_dir  = dest / f"{split_name}_images"
        mask_dir = dest / f"{split_name}_masks"

        for folder in tqdm.tqdm(folders, desc="folders"):
            image_file = next(folder.glob("*-t2f.nii.gz"), None)
            mask_file  = next(folder.glob("*-seg.nii.gz"), None)

            if image_file:
                copy_file(image_file, img_dir / image_file.name)
                copied_images += 1
            else:
                missing.append(f"[IMAGE MISSING] {folder.name}")

            if mask_file:
                copy_file(mask_file, mask_dir / mask_file.name)
                copied_masks += 1
            else:
                missing.append(f"[MASK MISSING]  {folder.name}")

    print(f"\n✓ Done!")
    print(f"  Images copied : {copied_images}")
    print(f"  Masks  copied : {copied_masks}")

    if missing:
        print(f"\n⚠  {len(missing)} missing file(s):")
        for m in missing:
            print(f"   {m}")
    else:
        print("  No missing files detected.")

    print("\nOutput structure:")
    for split_name in ["train", "val", "test"]:
        imgs  = len(list((dest / f"{split_name}_images").iterdir()))
        masks = len(list((dest / f"{split_name}_masks").iterdir()))
        print(f"  {split_name}_images: {imgs} files  |  {split_name}_masks: {masks} files")

if __name__ == "__main__":
    main()