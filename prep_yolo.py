import os
import glob
import shutil
import random
from PIL import Image
import numpy as np
import yaml

input_img_dir = r"D:\code\research\dataset\images"
input_mask_dir = r"D:\code\research\dataset\masks"
output_dir = r"D:\code\research\yolo_dataset"

# Classes mapping
classes = ["benign", "malignant", "uncertain"]
class_to_id = {c: i for i, c in enumerate(classes)}

# Create YOLO directories
for split in ['train', 'val']:
    os.makedirs(os.path.join(output_dir, 'images', split), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'labels', split), exist_ok=True)

all_samples = []

for class_name in classes:
    class_img_dir = os.path.join(input_img_dir, class_name)
    img_files = glob.glob(os.path.join(class_img_dir, "*.png"))
    
    for img_file in img_files:
        basename = os.path.basename(img_file)
        mask_file = os.path.join(input_mask_dir, class_name, basename)
        
        if os.path.exists(mask_file):
            all_samples.append({
                "img": img_file,
                "mask": mask_file,
                "class_id": class_to_id[class_name],
                "basename": basename
            })

print(f"Total samples found: {len(all_samples)}")
random.shuffle(all_samples)

split_idx = int(0.8 * len(all_samples))
train_samples = all_samples[:split_idx]
val_samples = all_samples[split_idx:]

def process_samples(samples, split_name):
    for i, sample in enumerate(samples):
        # Load mask to get bounding box
        mask = np.array(Image.open(sample['mask']))
        rows = np.any(mask, axis=1)
        cols = np.any(mask, axis=0)
        
        if not rows.any() or not cols.any():
            # No object found in mask, skip
            continue
            
        rmin, rmax = np.where(rows)[0][[0, -1]]
        cmin, cmax = np.where(cols)[0][[0, -1]]
        
        # Calculate YOLO coordinates
        img_h, img_w = mask.shape
        x_center = ((cmin + cmax) / 2) / img_w
        y_center = ((rmin + rmax) / 2) / img_h
        width = (cmax - cmin) / img_w
        height = (rmax - rmin) / img_h
        
        # Clamp to [0, 1] just in case
        x_center = max(0.0, min(1.0, x_center))
        y_center = max(0.0, min(1.0, y_center))
        width = max(0.0, min(1.0, width))
        height = max(0.0, min(1.0, height))

        # Output paths
        out_img = os.path.join(output_dir, 'images', split_name, sample['basename'])
        out_txt = os.path.join(output_dir, 'labels', split_name, sample['basename'].replace('.png', '.txt'))
        
        # Write txt
        with open(out_txt, 'w') as f:
            f.write(f"{sample['class_id']} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
            
        # Copy image
        shutil.copy(sample['img'], out_img)
        
        if (i + 1) % 500 == 0:
            print(f"Processed {i + 1} samples for {split_name}...")

print("Processing training samples...")
process_samples(train_samples, "train")
print("Processing validation samples...")
process_samples(val_samples, "val")

# Generate dataset.yaml
yaml_content = {
    'path': output_dir,
    'train': 'images/train',
    'val': 'images/val',
    'names': {i: name for i, name in enumerate(classes)}
}

yaml_path = os.path.join(output_dir, 'dataset.yaml')
with open(yaml_path, 'w') as f:
    yaml.dump(yaml_content, f, default_flow_style=False)

print(f"YOLO Dataset generated at {output_dir}")
print(f"dataset.yaml saved to {yaml_path}")
