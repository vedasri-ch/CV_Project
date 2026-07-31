"""
Model Download Script
Run this ONCE before evaluation to download all required model weights.
Internet access required. During evaluation, models are loaded from ./models.

Usage:
    python download_models.py
"""

import os
import urllib.request
from pathlib import Path


def download_file(url: str, dest: Path, label: str):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print(f"[SKIP] {label} already exists at {dest}")
        return
    print(f"[DOWNLOAD] {label} -> {dest}")
    urllib.request.urlretrieve(url, str(dest))
    print(f"[OK] {label} downloaded ({dest.stat().st_size // 1024} KB)")


def download_yolo_models():
    from ultralytics import YOLO

    models_dir = Path("./models")
    models_dir.mkdir(exist_ok=True)

    # YOLOv8s for two-wheeler detection (COCO pretrained)
    yolo_path = models_dir / "yolov8s.pt"
    if not yolo_path.exists():
        print("[DOWNLOAD] YOLOv8s (COCO)...")
        model = YOLO("yolov8s.pt")  # downloads automatically
        import shutil
        # ultralytics caches to ~/.cache, copy to our models dir
        cache_path = Path.home() / ".cache" / "ultralytics" / "yolov8s.pt"
        if cache_path.exists():
            shutil.copy(cache_path, yolo_path)
        else:
            # direct save
            model.save(str(yolo_path))
        print(f"[OK] yolov8s.pt saved to {yolo_path}")
    else:
        print(f"[SKIP] yolov8s.pt exists")

    print("\n[INFO] Helmet/rider model and LP detector must be trained separately.")
    print("       Place trained weights at:")
    print("         ./models/helmet_rider.pt")
    print("         ./models/lp_detector.pt")
    print("       See README.md for training instructions.")


def download_paddleocr():
    """Pre-download PaddleOCR models so they're cached offline."""
    print("\n[DOWNLOAD] PaddleOCR models...")
    try:
        from paddleocr import PaddleOCR
        ocr_dir = Path("./models/paddleocr")
        ocr_dir.mkdir(parents=True, exist_ok=True)

        # This will download models to the specified dirs
        _ = PaddleOCR(
            use_angle_cls=True,
            lang="en",
            det_model_dir=str(ocr_dir / "det"),
            rec_model_dir=str(ocr_dir / "rec"),
            cls_model_dir=str(ocr_dir / "cls"),
            use_gpu=False,
            show_log=True
        )
        print("[OK] PaddleOCR models downloaded.")
    except Exception as e:
        print(f"[WARN] PaddleOCR download failed: {e}")
        print("       Falling back to EasyOCR.")
        try:
            import easyocr
            easyocr_dir = Path("./models/easyocr")
            easyocr_dir.mkdir(parents=True, exist_ok=True)
            _ = easyocr.Reader(["en"], model_storage_directory=str(easyocr_dir), gpu=False)
            print("[OK] EasyOCR models downloaded.")
        except Exception as e2:
            print(f"[ERROR] EasyOCR also failed: {e2}")


if __name__ == "__main__":
    print("=" * 50)
    print("Traffic Violation Detector - Model Downloader")
    print("=" * 50)
    download_yolo_models()
    download_paddleocr()
    print("\n[DONE] Model setup complete.")
    print("Run: python solution.py  to test the pipeline.")
