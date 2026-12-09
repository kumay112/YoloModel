from ultralytics import YOLO
import time
import sys

def train_and_eval(model_name, yaml_path, epochs=50, imgsz=64):
    print(f"\n{'='*50}\nStarting experiment for {model_name}\n{'='*50}")
    
    # Load model
    model = YOLO(f"{model_name}.pt")
    
    # 1. Train the model
    # Note: device='cpu' is used automatically if no GPU is found.
    # imgsz is set to 64 since our X-ray images are 64x64.
    print(f"Training {model_name}...")
    start_time = time.time()
    results = model.train(data=yaml_path, epochs=epochs, imgsz=imgsz, batch=16, name=f"{model_name}_xray")
    train_time = time.time() - start_time
    print(f"Training completed in {train_time:.2f} seconds.")
    
    # 2. Evaluate Diagnostic Accuracy (Validation)
    print(f"\nEvaluating {model_name} Accuracy...")
    metrics = model.val()
    
    # 3. Measure Inference Latency
    # We will run inference on the validation set and measure the average time
    print(f"\nMeasuring {model_name} Inference Latency...")
    val_images = r"D:\code\research\yolo_dataset\images\val"
    
    start_infer = time.time()
    # Run prediction on the validation folder
    infer_results = model.predict(source=val_images, imgsz=imgsz, stream=True, verbose=False)
    
    count = 0
    for r in infer_results:
        count += 1
        
    end_infer = time.time()
    total_latency = end_infer - start_infer
    avg_latency = (total_latency / count) * 1000 if count > 0 else 0
    
    print(f"\n{model_name} Results Summary:")
    print(f"Total Training Time: {train_time/60:.2f} minutes")
    print(f"mAP50: {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")
    print(f"Average Inference Latency: {avg_latency:.2f} ms / image")
    
    return metrics, avg_latency

if __name__ == "__main__":
    yaml_path = r"D:\code\research\yolo_dataset\dataset.yaml"
    
    # User can change epochs to 50 or 100 for actual training.
    # Setting to 50 to fully utilize the RTX 4060 GPU.
    epochs = 50
    
    try:
        # Train YOLOv5 (Ultralytics v5u architecture)
        v5_metrics, v5_latency = train_and_eval('yolov5nu', yaml_path, epochs=epochs)
        
        # Train YOLOv8
        v8_metrics, v8_latency = train_and_eval('yolov8n', yaml_path, epochs=epochs)
        
        print("\n\n" + "="*50)
        print("FINAL COMPARATIVE ANALYSIS")
        print("="*50)
        print(f"{'Metric':<20} | {'YOLOv5':<15} | {'YOLOv8':<15}")
        print("-" * 55)
        print(f"{'mAP50 (Accuracy)':<20} | {v5_metrics.box.map50:<15.4f} | {v8_metrics.box.map50:<15.4f}")
        print(f"{'Latency (ms/img)':<20} | {v5_latency:<15.2f} | {v8_latency:<15.2f}")
        print("="*50)
        
    except Exception as e:
        print(f"Error during execution: {e}")
