import os
import glob
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

input_dir = r"D:\code\research\2Ddata"
output_dir = r"D:\code\research\dataset"

# Create output directories
for folder_type in ['images', 'masks']:
    for label in ['benign', 'malignant', 'uncertain']:
        os.makedirs(os.path.join(output_dir, folder_type, label), exist_ok=True)

# Find all npy files
npy_files = glob.glob(os.path.join(input_dir, "*.npy"))
print(f"Found {len(npy_files)} files to convert.")

for i, file_path in enumerate(npy_files):
    filename = os.path.basename(file_path)
    # The filename contains the label near the end: e.g. ..._benign_76.npy
    # Let's extract the label by checking which keyword is in the filename
    label = "unknown"
    if "benign" in filename.lower():
        label = "benign"
    elif "malignant" in filename.lower():
        label = "malignant"
    elif "uncertain" in filename.lower():
        label = "uncertain"
    
    if label == "unknown":
        print(f"Warning: Could not determine label for {filename}, skipping.")
        continue

    try:
        data = np.load(file_path)
        # data shape is expected to be (2, 64, 64)
        # Channel 0: Image
        # Channel 1: Mask
        
        img_data = data[0]
        mask_data = data[1]
        
        # Normalize image to 0-255 for PNG saving
        img_min = img_data.min()
        img_max = img_data.max()
        if img_max > img_min:
            img_normalized = (img_data - img_min) / (img_max - img_min) * 255.0
        else:
            img_normalized = img_data
            
        img_normalized = img_normalized.astype(np.uint8)
        mask_normalized = (mask_data * 255).astype(np.uint8)
        
        # Base name for saving
        base_name = filename.replace(".npy", ".png")
        
        img_out_path = os.path.join(output_dir, 'images', label, base_name)
        mask_out_path = os.path.join(output_dir, 'masks', label, base_name)
        
        # Save images using PIL
        Image.fromarray(img_normalized).save(img_out_path)
        Image.fromarray(mask_normalized).save(mask_out_path)
        
    except Exception as e:
        print(f"Error processing {filename}: {e}")

    if (i + 1) % 100 == 0:
        print(f"Processed {i + 1} files...")

print("Conversion complete!")
