"""
Training Script for Custom Models:
  1. helmet_rider.pt  — detects riders with/without helmets
  2. lp_detector.pt   — detects license plates on two-wheelers

Dataset sources:
  Helmet: https://universe.roboflow.com/search?q=helmet+motorcycle
  License Plate: https://universe.roboflow.com/search?q=license+plate

Usage:
    python train_models.py --task helmet --data path/to/helmet_data.yaml
    python train_models.py --task lp     --data path/to/lp_data.yaml
"""

import argparse
from pathlib import Path


def train_helmet_model(data_yaml: str, epochs: int = 50):
    from ultralytics import YOLO

    print(f"[TRAIN] Helmet/Rider model | data={data_yaml} | epochs={epochs}")
    model = YOLO("yolov8n.pt")  # start from nano pretrained weights
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=640,
        batch=16,
        name="helmet_rider",
        project="runs/train",
        device=0,           # use GPU 0; set 'cpu' if no GPU
        patience=15,
        save=True,
        cache=True,
    )
    # Copy best weights to models/
    best = Path("runs/train/helmet_rider/weights/best.pt")
    if best.exists():
        import shutil
        dest = Path("./models/helmet_rider.pt")
        dest.parent.mkdir(exist_ok=True)
        shutil.copy(best, dest)
        print(f"[OK] Saved helmet_rider.pt to {dest}")
    return results


def train_lp_model(data_yaml: str, epochs: int = 50):
    from ultralytics import YOLO

    print(f"[TRAIN] License Plate detector | data={data_yaml} | epochs={epochs}")
    model = YOLO("yolov8n.pt")
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=640,
        batch=16,
        name="lp_detector",
        project="runs/train",
        device=0,
        patience=15,
        save=True,
        cache=True,
    )
    best = Path("runs/train/lp_detector/weights/best.pt")
    if best.exists():
        import shutil
        dest = Path("./models/lp_detector.pt")
        dest.parent.mkdir(exist_ok=True)
        shutil.copy(best, dest)
        print(f"[OK] Saved lp_detector.pt to {dest}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["helmet", "lp"], required=True,
                        help="Which model to train")
    parser.add_argument("--data", required=True,
                        help="Path to dataset YAML file (YOLO format)")
    parser.add_argument("--epochs", type=int, default=50)
    args = parser.parse_args()

    if args.task == "helmet":
        train_helmet_model(args.data, args.epochs)
    else:
        train_lp_model(args.data, args.epochs)
