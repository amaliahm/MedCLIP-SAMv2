import os
import shutil
from pathlib import Path
import tqdm

# ── Configuration ────────────────────────────────────────────────────────────
DATASET_DIR = Path("/mnt/d/dataset/BTReportBraTS23/BraTS-GLI/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData")  
OUTPUT_DIR  = Path("/mnt/d/dataset/BTReportBraTS23/nnUNet_raw/Dataset001_BrainTumour")
# ─────────────────────────────────────────────────────────────────────────────

# Mapping: original suffix → 4-digit channel index
MODALITY_MAP = {
    "t2f": "0000",
    "t1n": "0001",
    "t1c": "0002",
    "t2w": "0003",
}

def copy_file(src: Path, dst: Path):
    """Copy raw bytes only — no permission or metadata handling (NTFS-safe)."""
    with open(src, "rb") as fsrc, open(dst, "wb") as fdst:
        shutil.copyfileobj(fsrc, fdst)

def restructure_brats(dataset_dir: Path, output_dir: Path):
    images_dir = output_dir / "imagesTr"
    labels_dir = output_dir / "labelsTr"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    subfolders = sorted([p for p in dataset_dir.iterdir() if p.is_dir()])
    if not subfolders:
        print(f"No subfolders found in '{dataset_dir}'. Check the path.")
        return

    print(f"Found {len(subfolders)} subject folder(s). Processing...\n")

    for subject_dir in tqdm.tqdm(subfolders, desc="subfolders"):
        # Extract the base subject ID, e.g. "BraTS-GLI-00000" from "BraTS-GLI-00000-000"
        parts = subject_dir.name.rsplit("-", 1)   # split off trailing "-000"
        subject_id = parts[0]                      # e.g. BraTS-GLI-00000

        for file_path in subject_dir.iterdir():
            if not file_path.name.endswith(".nii.gz"):
                continue

            name = file_path.name  # e.g. BraTS-GLI-00000-000-t2f.nii.gz

            # ── Segmentation mask ──────────────────────────────────────────
            if name.endswith("-seg.nii.gz"):
                new_name = f"{subject_id}.nii.gz"
                dst = labels_dir / new_name
                copy_file(file_path, dst)
                print(f"  [label]  {name}  →  labelsTr/{new_name}")

            # ── Modality images ────────────────────────────────────────────
            else:
                # Identify which modality by checking suffix before .nii.gz
                matched = False
                for modality, channel_idx in MODALITY_MAP.items():
                    if name.endswith(f"-{modality}.nii.gz"):
                        new_name = f"{subject_id}_{channel_idx}.nii.gz"
                        dst = images_dir / new_name
                        copy_file(file_path, dst)
                        print(f"  [image]  {name}  →  imagesTr/{new_name}")
                        matched = True
                        break
                if not matched:
                    print(f"  [skip]   {name}  (unrecognised modality)")

    print("\n✓ Done! Output written to:", output_dir.resolve())


if __name__ == "__main__":
    if not DATASET_DIR.exists():
        print(f"ERROR: dataset directory '{DATASET_DIR}' not found.")
        print("Edit the DATASET_DIR variable at the top of the script to point to your dataset.")
    else:
        restructure_brats(DATASET_DIR, OUTPUT_DIR)