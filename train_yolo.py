import os
import torch
from ultralytics import YOLO

def train_yolo_detector():
    device = '0' if torch.cuda.is_available() else 'cpu'
    print(f"Starting YOLOv8 Training on Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})...\n")

    model = YOLO('yolov8n.pt')
    data_yaml_path = os.path.abspath("dataset/data.yaml")

    results = model.train(
        data=data_yaml_path,
        epochs=30,
        imgsz=640,
        batch=16,
        workers=2,
        device=device,
        name='aircraft_defect_yolov8',
        project='runs/detect'
    )

    print("\n" + "="*50)
    print("YOLOV8 TRAINING COMPLETE")
    print("="*50)

if __name__ == "__main__":
    train_yolo_detector()
