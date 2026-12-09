from ultralytics import YOLO
import time

def train_and_eval(model_name, yaml_path, epochs=50, imgsz=64):
    print(f"\n{'='*50}\nStarting experiment for {model_name}\n{'='*50}")
    
    # Load YOLO26 model
    model = YOLO(f"{model_name}.pt")
    
    print(f"Training {model_name}...")
    start_time = time.time()
    results = model.train(data=yaml_path, epochs=epochs, imgsz=imgsz, batch=16, name=f"{model_name}_xray")
    train_time = time.time() - start_time
    print(f"Training completed in {train_time:.2f} seconds.")
    
    print(f"\nEvaluating {model_name} Accuracy...")
    metrics = model.val()
    
    print(f"\nMeasuring {model_name} Inference Latency...")
    val_images = r"D:\code\research\yolo_dataset\images\val"
    
    start_infer = time.time()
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
    print(f"Average Inference Latency: {avg_latency:.2f} ms / image")
    
    return metrics, avg_latency

if __name__ == "__main__":
    yaml_path = r"D:\code\research\yolo_dataset\dataset.yaml"
    epochs = 50
    
    try:
        yolo26_metrics, yolo26_latency = train_and_eval('yolo26n', yaml_path, epochs=epochs)
        
        print("\n\n" + "="*50)
        print("YOLO26 PERFORMANCE METRICS")
        print("="*50)
        print(f"mAP50 (Accuracy) : {yolo26_metrics.box.map50:.4f}")
        print(f"Latency (ms/img) : {yolo26_latency:.2f}")
        print("="*50)
        
    except Exception as e:
        print(f"Error during execution: {e}")
