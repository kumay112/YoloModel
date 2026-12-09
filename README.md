# YOLO CT Scan Detection: YOLOv5, YOLOv8, and YOLO26 Comparative Evaluation

Source code repository for the study:

> **Comparative Analysis of Diagnostic Accuracy and Inference Latency: Evaluating YOLOv5, YOLOv8, and YOLO26 Models for Detection on Augmented CT Scan Images**

---

## Repository Contents

This repository contains the core Python pipeline scripts used for data exploration, preprocessing, YOLO dataset conversion, model training, accuracy evaluation, and inference latency benchmarking (executed in the following order):

| Order | Script | Description |
| :---: | :--- | :--- |
| 1 | `explore.py` | Inspects the raw `.npy` array shape `(2, 64, 64)`, dtype `float32`, intensity statistics, and plots a sample image. |
| 2 | `convert_all.py` | Unpacks the 11,860 `.npy` CT scan arrays (Channel 0: grayscale image, Channel 1: binary segmentation mask) into normalized 8-bit `.png` files grouped by class (`benign`, `malignant`, `uncertain`). |
| 3 | `prep_yolo.py` | Converts binary masks into normalized YOLO bounding-box labels (`<class_id> <x_center> <y_center> <width> <height>`), performs an 80:20 train/validation split (`9,488` train / `2,372` val), and writes `dataset.yaml`. |
| 4 | `train_evaluate.py` | Trains `yolov5nu` and `yolov8n` for 50 epochs (`imgsz=64`, `batch=16`), runs validation (`model.val()`), and measures validation-set inference latency via `model.predict(..., stream=True)`. |
| 5 | `train_yolo26.py` | Trains and evaluates `yolo26n` using the identical dataset split, hyperparameters, and inference latency measurement protocol. |

> **Note on Excluded Files & Local Paths:**  
> Raw datasets (11,860 Mendeley `.npy` CT scan arrays), generated `.png` images, YOLO labels, training logs, and `.pt` model weights are excluded from this repository. Before running these scripts on another machine, update the local directory paths (e.g., `D:\code\research\...`) to match your environment.

---

## Experimental Environment & Protocol

- **Hardware:** Windows 11, 13th Gen Intel Core i9-13900H, NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM), 32 GB RAM
- **Software:** Python `3.12.4`, PyTorch `2.5.1+cu121` (CUDA `12.1`, cuDNN `9.1.0`)
  - Ultralytics `8.4.153` was used for `yolov5nu` and `yolov8n`
  - Ultralytics `8.4.165` was used for `yolo26n`
- **Dataset Split:** 80% Training (`9,488` images) / 20% Validation (`2,372` images: `748` benign, `736` malignant, `888` uncertain), `0` overlap
- **Training Hyperparameters:** `epochs=50`, `batch=16`, `imgsz=64`, `optimizer=auto` (`AdamW`, `lr=0.001429`, `momentum=0.9`), `close_mosaic=10`
- **Online Data Augmentation (Training Set Only):** `mosaic=1.0`, `fliplr=0.5`, `scale=0.5`, `translate=0.1`, `hsv_h=0.015`, `hsv_s=0.7`, `hsv_v=0.4`, `erasing=0.4` (validation set evaluated without augmentation, `augment=False`)
- **Evaluation Thresholds (Ultralytics Defaults):**
  - Validation metrics (`mAP@50`, `mAP@50-95`, PR/F1 curves): `conf=0.001`, NMS `iou=0.7`, `max_det=300`
  - Confusion matrix: `conf=0.25`, matching `iou_thres=0.45`
  - Inference latency (`model.predict()`): `conf=0.25`, `iou=0.7`

---

## Installation

Install PyTorch with CUDA 12.1 support and the remaining dependencies:

```bash
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```
