# Traffic Violation Detection System

Detects two-wheeler traffic violations from street images:
- More than 2 riders
- Riders not wearing helmets
- License plate OCR for violating vehicles

---

## Project Structure

```
/
├── solution.py          # Main class: TrafficViolationDetector
├── download_models.py   # One-time model download script
├── train_models.py      # Training script for custom models
├── test_solution.py     # Quick validation script
├── requirements.txt
├── models/
│   ├── yolov8s.pt           # Two-wheeler + person detection (COCO)
│   ├── helmet_rider.pt      # Custom: rider with/without helmet
│   ├── lp_detector.pt       # Custom: license plate detector
│   ├── paddleocr/
│   │   ├── det/             # PaddleOCR text detection weights
│   │   ├── rec/             # PaddleOCR text recognition weights
│   │   └── cls/             # PaddleOCR angle classifier weights
│   └── easyocr/             # Fallback OCR weights
└── README.md
```

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

> For PaddlePaddle on GPU: replace `paddlepaddle` with `paddlepaddle-gpu` in requirements.txt

### 2. Download / prepare models

```bash
python download_models.py
```

This downloads:
- `yolov8s.pt` (COCO pretrained, ~22MB)
- PaddleOCR PP-OCRv3 mobile models (~15MB total)

### 3. Train custom models (required for best performance)

#### Helmet/Rider detection model

1. Download a helmet dataset from [Roboflow](https://universe.roboflow.com/search?q=helmet+motorcycle) in YOLO format.
   - Recommended: "Motorcycle Helmet Detection" dataset
   - Classes needed: `rider_with_helmet`, `rider_without_helmet`

2. Train:
```bash
python train_models.py --task helmet --data path/to/helmet.yaml --epochs 50
```

3. Output: `./models/helmet_rider.pt`

#### License plate detector

1. Download a license plate dataset from [Roboflow](https://universe.roboflow.com/search?q=license+plate) in YOLO format.

2. Train:
```bash
python train_models.py --task lp --data path/to/lp.yaml --epochs 50
```

3. Output: `./models/lp_detector.pt`

---

## Running

### Test on a single image

```bash
python test_solution.py --image path/to/image.jpg
```

### Use in code (evaluator interface)

```python
from solution import TrafficViolationDetector

detector = TrafficViolationDetector(model_dir="./models")
result = detector.predict("path/to/image.jpg")
print(result)
# {
#   "violations": [
#     {"num_riders": 3, "helmet_violations": 1, "license_plate": "MH12AB1234"}
#   ]
# }
```

---

## Pipeline

```
Image
  │
  ▼
YOLOv8s (COCO)
  │  → Detect motorcycles/scooters
  │
  ▼  [per vehicle ROI]
helmet_rider.pt  (or fallback person detector + heuristic)
  │  → Count riders
  │  → Count helmet violations
  │
  ├── No violation? → Skip
  │
  ▼  [violation detected]
lp_detector.pt  (or heuristic contour-based localization)
  │  → Crop license plate region
  │
  ▼
Plate Preprocessing
  │  → CLAHE contrast enhancement
  │  → Upscale if small
  │  → Sharpen
  │
  ▼
PaddleOCR / EasyOCR
  │  → Read plate text
  │
  ▼
JSON Output
```

---

## Model Sizes

| Model | Size | Purpose |
|---|---|---|
| yolov8s.pt | ~22 MB | Two-wheeler detection |
| helmet_rider.pt | ~6 MB | Rider/helmet detection |
| lp_detector.pt | ~6 MB | License plate detection |
| PaddleOCR (det+rec+cls) | ~15 MB | OCR |
| **Total** | **~49 MB** | Well under 250 MB limit |

---

## Output Format

Only violating vehicles are reported:

```json
{
  "violations": [
    {
      "num_riders": 3,
      "helmet_violations": 2,
      "license_plate": "MH12AB1234"
    }
  ]
}
```

- `num_riders`: total riders detected on the vehicle
- `helmet_violations`: number of riders without helmets
- `license_plate`: OCR result, or `"UNDETECTED"` if not readable

---

## Robustness Notes

- Occlusion: Confidence thresholds prevent false positives; graceful fallback on errors
- Low lighting: CLAHE preprocessing applied to plate crops
- Small plates: Bicubic upscaling before OCR
- Runtime errors: All stages wrapped in try/except — never crashes, always returns valid JSON
- Multi-country plates: No format filtering applied; raw OCR output returned (supports Indian, EU, etc.)
