"""
Traffic Violation Detection System
Detects two-wheeler violations: rider count, helmet usage, license plate OCR
"""

import cv2
import numpy as np
import os
import traceback
from pathlib import Path


class TrafficViolationDetector:
    def __init__(self, model_dir: str = "./models"):
        """
        Initialize and load all models.
        model_dir: path to directory containing model weights.
        """
        self.model_dir = Path(model_dir)
        self.conf_threshold = 0.35
        self.iou_threshold = 0.45

        # COCO class IDs relevant to us
        self.MOTORCYCLE_CLASS = 3   # COCO: motorcycle
        self.PERSON_CLASS = 0       # COCO: person

        self._load_models()

    def _load_models(self):
        """Load all models from model_dir."""
        try:
            from ultralytics import YOLO

            # Model 1: Two-wheeler + person detector (YOLOv8s on COCO)
            vehicle_model_path = self.model_dir / "yolov8s.pt"
            self.vehicle_model = YOLO(str(vehicle_model_path))
            self.vehicle_model.fuse()

            # Model 2: Helmet/rider detector (custom trained YOLOv8n)
            helmet_model_path = self.model_dir / "helmet_rider.pt"
            if helmet_model_path.exists():
                self.helmet_model = YOLO(str(helmet_model_path))
                self.helmet_model.fuse()
                self.use_helmet_model = True
            else:
                # Fallback: use person crops + binary classifier
                self.helmet_model = None
                self.use_helmet_model = False

            # Model 3: License plate detector (custom YOLOv8n)
            lp_model_path = self.model_dir / "lp_detector.pt"
            if lp_model_path.exists():
                self.lp_model = YOLO(str(lp_model_path))
                self.lp_model.fuse()
                self.use_lp_model = True
            else:
                self.lp_model = None
                self.use_lp_model = False

        except Exception as e:
            print(f"[ERROR] Failed to load YOLO models: {e}")
            traceback.print_exc()
            raise

        # Model 4: OCR
        self._load_ocr()

    def _load_ocr(self):
        """Load PaddleOCR or fallback to EasyOCR."""
        self.ocr_engine = None
        self.ocr_type = None

        # Try PaddleOCR first
        try:
            from paddleocr import PaddleOCR
            ocr_model_dir = self.model_dir / "paddleocr"
            self.ocr_engine = PaddleOCR(
                use_angle_cls=True,
                lang="en",
                det_model_dir=str(ocr_model_dir / "det"),
                rec_model_dir=str(ocr_model_dir / "rec"),
                cls_model_dir=str(ocr_model_dir / "cls"),
                use_gpu=False,
                show_log=False
            )
            self.ocr_type = "paddle"
            print("[INFO] PaddleOCR loaded successfully.")
            return
        except Exception as e:
            print(f"[WARN] PaddleOCR not available: {e}")

        # Fallback: EasyOCR
        try:
            import easyocr
            model_storage = str(self.model_dir / "easyocr")
            self.ocr_engine = easyocr.Reader(
                ["en"],
                model_storage_directory=model_storage,
                gpu=False,
                verbose=False
            )
            self.ocr_type = "easy"
            print("[INFO] EasyOCR loaded successfully.")
            return
        except Exception as e:
            print(f"[WARN] EasyOCR not available: {e}")

        print("[WARN] No OCR engine available. License plates will not be read.")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def predict(self, image_path: str) -> dict:
        """
        Run full violation detection pipeline on a single image.
        Returns dict with 'violations' list (only violating vehicles).
        """
        result = {"violations": []}

        try:
            image = cv2.imread(image_path)
            if image is None:
                print(f"[ERROR] Could not read image: {image_path}")
                return result

            violations = self._process_image(image)
            result["violations"] = violations

        except Exception as e:
            print(f"[ERROR] predict() failed for {image_path}: {e}")
            traceback.print_exc()

        return result

    # ------------------------------------------------------------------
    # Core pipeline
    # ------------------------------------------------------------------

    def _process_image(self, image: np.ndarray) -> list:
        """Main pipeline: detect vehicles, analyze riders/helmets, OCR plates."""
        h, w = image.shape[:2]
        violations = []

        # Step 1: Detect two-wheelers
        vehicles = self._detect_two_wheelers(image)
        if not vehicles:
            return violations

        for vbox in vehicles:
            try:
                vx1, vy1, vx2, vy2 = vbox
                # Add padding around vehicle crop
                pad = 20
                rx1 = max(0, vx1 - pad)
                ry1 = max(0, vy1 - pad)
                rx2 = min(w, vx2 + pad)
                ry2 = min(h, vy2 + pad)

                vehicle_crop = image[ry1:ry2, rx1:rx2]
                if vehicle_crop.size == 0:
                    continue

                # Step 2: Count riders and helmet violations
                num_riders, helmet_violations = self._analyze_riders_helmets(
                    vehicle_crop, image, vbox
                )

                # Step 3: Check if this is a violation
                is_violation = (num_riders > 2) or (helmet_violations > 0)
                if not is_violation:
                    continue

                # Step 4: Detect and read license plate
                plate_text = self._get_license_plate(vehicle_crop, image, vbox)

                violations.append({
                    "num_riders": int(num_riders),
                    "helmet_violations": int(helmet_violations),
                    "license_plate": plate_text
                })

            except Exception as e:
                print(f"[WARN] Error processing vehicle ROI: {e}")
                continue

        return violations

    # ------------------------------------------------------------------
    # Two-Wheeler Detection
    # ------------------------------------------------------------------

    def _detect_two_wheelers(self, image: np.ndarray) -> list:
        """Detect motorcycles/scooters. Returns list of [x1,y1,x2,y2] boxes."""
        boxes = []
        try:
            results = self.vehicle_model(
                image,
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                classes=[self.MOTORCYCLE_CLASS],
                verbose=False
            )
            for r in results:
                for box in r.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    boxes.append([x1, y1, x2, y2])
        except Exception as e:
            print(f"[WARN] Two-wheeler detection failed: {e}")
        return boxes

    # ------------------------------------------------------------------
    # Rider & Helmet Analysis
    # ------------------------------------------------------------------

    def _analyze_riders_helmets(
        self,
        vehicle_crop: np.ndarray,
        full_image: np.ndarray,
        vbox: list
    ) -> tuple:
        """
        Returns (num_riders, helmet_violations).
        Uses custom helmet model if available, else falls back to
        person detection + upper-body crop heuristic.
        """
        if self.use_helmet_model:
            return self._analyze_with_helmet_model(vehicle_crop)
        else:
            return self._analyze_with_fallback(vehicle_crop, full_image, vbox)

    def _analyze_with_helmet_model(self, crop: np.ndarray) -> tuple:
        """
        Custom model expected classes:
          0: rider_with_helmet
          1: rider_without_helmet
        (adjust class IDs to match your trained model)
        """
        HELMET_CLASS = 0
        NO_HELMET_CLASS = 1

        riders_with = 0
        riders_without = 0

        try:
            results = self.helmet_model(
                crop,
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                verbose=False
            )
            for r in results:
                for box in r.boxes:
                    cls = int(box.cls[0])
                    if cls == HELMET_CLASS:
                        riders_with += 1
                    elif cls == NO_HELMET_CLASS:
                        riders_without += 1
        except Exception as e:
            print(f"[WARN] Helmet model inference failed: {e}")

        num_riders = riders_with + riders_without
        # Ensure at least 1 rider if we're on a detected motorcycle
        if num_riders == 0:
            num_riders = 1
        return num_riders, riders_without

    def _analyze_with_fallback(
        self,
        vehicle_crop: np.ndarray,
        full_image: np.ndarray,
        vbox: list
    ) -> tuple:
        """
        Fallback: count persons overlapping the vehicle box,
        then classify each person's head crop as helmet/no-helmet
        using HSV + contour heuristics.
        """
        vx1, vy1, vx2, vy2 = vbox
        h_img, w_img = full_image.shape[:2]

        # Detect persons in full image
        try:
            results = self.vehicle_model(
                full_image,
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                classes=[self.PERSON_CLASS],
                verbose=False
            )
        except Exception:
            return 1, 0

        person_boxes = []
        for r in results:
            for box in r.boxes:
                px1, py1, px2, py2 = map(int, box.xyxy[0].tolist())
                # Keep persons that overlap significantly with the vehicle box
                ix1 = max(px1, vx1)
                iy1 = max(py1, vy1)
                ix2 = min(px2, vx2)
                iy2 = min(py2, vy2)
                inter_area = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                person_area = (px2 - px1) * (py2 - py1)
                if person_area > 0 and inter_area / person_area > 0.3:
                    person_boxes.append([px1, py1, px2, py2])

        num_riders = max(len(person_boxes), 1)
        helmet_violations = 0

        for pb in person_boxes:
            px1, py1, px2, py2 = pb
            # Head is roughly top 25% of person bounding box
            head_h = int((py2 - py1) * 0.28)
            hx1 = max(0, px1)
            hy1 = max(0, py1)
            hx2 = min(w_img, px2)
            hy2 = min(h_img, py1 + head_h)
            head_crop = full_image[hy1:hy2, hx1:hx2]
            if head_crop.size == 0:
                helmet_violations += 1
                continue
            if not self._has_helmet(head_crop):
                helmet_violations += 1

        return num_riders, helmet_violations

    def _has_helmet(self, head_crop: np.ndarray) -> bool:
        """
        Heuristic helmet detector on a head crop.
        Looks for hard-hat-like round, solid-colored object.
        Returns True if helmet is likely present.
        """
        try:
            h, w = head_crop.shape[:2]
            if h < 10 or w < 10:
                return False

            # Resize for consistent processing
            crop = cv2.resize(head_crop, (64, 64))

            # Convert to HSV
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

            # Helmet-like colors: dark (black), white, bright solid colors
            # Strategy: check saturation uniformity in upper region
            upper = hsv[:32, :]
            mean_sat = np.mean(upper[:, :, 1])
            mean_val = np.mean(upper[:, :, 2])

            # Very dark head top = likely hair (no helmet)
            # Moderate to high value with low-medium saturation = likely helmet
            if mean_val < 40:
                return False  # Too dark, likely hair

            # Check for round contour in grayscale
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            if not contours:
                return False

            largest = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(largest)
            if area < 100:
                return False

            # Circularity check: 4π*area/perimeter²
            perimeter = cv2.arcLength(largest, True)
            if perimeter == 0:
                return False
            circularity = 4 * np.pi * area / (perimeter ** 2)

            # Helmets tend to be more circular/convex
            return circularity > 0.45

        except Exception:
            return False  # Assume no helmet on error (conservative)

    # ------------------------------------------------------------------
    # License Plate Detection & OCR
    # ------------------------------------------------------------------

    def _get_license_plate(
        self,
        vehicle_crop: np.ndarray,
        full_image: np.ndarray,
        vbox: list
    ) -> str:
        """Detect license plate region and run OCR. Returns plate string."""
        plate_crop = None

        # Try dedicated LP model first
        if self.use_lp_model:
            plate_crop = self._detect_plate_with_model(vehicle_crop)

        # Fallback: heuristic plate localization
        if plate_crop is None:
            plate_crop = self._localize_plate_heuristic(vehicle_crop)

        if plate_crop is None or plate_crop.size == 0:
            return "UNDETECTED"

        # Preprocess plate for better OCR
        plate_crop = self._preprocess_plate(plate_crop)

        return self._run_ocr(plate_crop)

    def _detect_plate_with_model(self, crop: np.ndarray):
        """Use LP detection model to find plate in vehicle crop."""
        try:
            results = self.lp_model(
                crop,
                conf=0.3,
                iou=0.4,
                verbose=False
            )
            best_conf = 0
            best_box = None
            for r in results:
                for box in r.boxes:
                    conf = float(box.conf[0])
                    if conf > best_conf:
                        best_conf = conf
                        best_box = list(map(int, box.xyxy[0].tolist()))

            if best_box:
                x1, y1, x2, y2 = best_box
                plate = crop[y1:y2, x1:x2]
                return plate if plate.size > 0 else None
        except Exception as e:
            print(f"[WARN] LP model detection failed: {e}")
        return None

    def _localize_plate_heuristic(self, vehicle_crop: np.ndarray):
        """
        Heuristic plate localization using edge detection + contour analysis.
        License plates are typically rectangular with high aspect ratio,
        located in the lower portion of the vehicle.
        """
        try:
            h, w = vehicle_crop.shape[:2]
            # Focus on lower 60% of vehicle (plates are usually at the back/front bottom)
            lower = vehicle_crop[int(h * 0.4):, :]

            gray = cv2.cvtColor(lower, cv2.COLOR_BGR2GRAY)
            # CLAHE for better contrast
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            gray = clahe.apply(gray)

            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            edges = cv2.Canny(blurred, 50, 150)

            # Dilate to connect nearby edges
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1))
            dilated = cv2.dilate(edges, kernel, iterations=2)

            contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            candidates = []
            for cnt in contours:
                x, y, cw, ch = cv2.boundingRect(cnt)
                aspect = cw / (ch + 1e-5)
                area = cw * ch
                # Plate-like: aspect ratio 2:1 to 6:1, reasonable area
                if 1.5 < aspect < 7.0 and area > 400 and cw > 40:
                    candidates.append((area, x, y, cw, ch))

            if not candidates:
                return None

            # Pick largest candidate
            candidates.sort(reverse=True)
            _, x, y, cw, ch = candidates[0]
            lh = int(h * 0.4)
            plate = vehicle_crop[lh + y: lh + y + ch, x: x + cw]
            return plate if plate.size > 0 else None

        except Exception as e:
            print(f"[WARN] Heuristic plate localization failed: {e}")
            return None

    def _preprocess_plate(self, plate: np.ndarray) -> np.ndarray:
        """Preprocess plate crop for better OCR accuracy."""
        try:
            h, w = plate.shape[:2]

            # Upscale small plates
            target_h = 64
            if h < target_h:
                scale = target_h / h
                new_w = int(w * scale)
                plate = cv2.resize(plate, (new_w, target_h), interpolation=cv2.INTER_CUBIC)

            # CLAHE for contrast enhancement
            gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
            gray = clahe.apply(gray)

            # Denoise
            gray = cv2.fastNlMeansDenoising(gray, h=10)

            # Sharpen
            kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
            sharpened = cv2.filter2D(gray, -1, kernel)

            # Convert back to BGR for OCR engines that expect color
            result = cv2.cvtColor(sharpened, cv2.COLOR_GRAY2BGR)
            return result

        except Exception:
            return plate

    def _run_ocr(self, plate_img: np.ndarray) -> str:
        """Run OCR on preprocessed plate image."""
        if self.ocr_engine is None:
            return "UNDETECTED"

        try:
            if self.ocr_type == "paddle":
                return self._ocr_paddle(plate_img)
            elif self.ocr_type == "easy":
                return self._ocr_easy(plate_img)
        except Exception as e:
            print(f"[WARN] OCR failed: {e}")

        return "UNDETECTED"

    def _ocr_paddle(self, plate_img: np.ndarray) -> str:
        """Run PaddleOCR and return cleaned plate text."""
        try:
            result = self.ocr_engine.ocr(plate_img, cls=True)
            if not result or not result[0]:
                return "UNDETECTED"

            texts = []
            for line in result[0]:
                if line and len(line) >= 2:
                    text, conf = line[1]
                    if conf > 0.5:
                        texts.append(text)

            plate_text = " ".join(texts).strip()
            return self._clean_plate_text(plate_text) if plate_text else "UNDETECTED"
        except Exception as e:
            print(f"[WARN] PaddleOCR inference error: {e}")
            return "UNDETECTED"

    def _ocr_easy(self, plate_img: np.ndarray) -> str:
        """Run EasyOCR and return cleaned plate text."""
        try:
            result = self.ocr_engine.readtext(plate_img, detail=1)
            if not result:
                return "UNDETECTED"

            texts = []
            for (_, text, conf) in result:
                if conf > 0.4:
                    texts.append(text)

            plate_text = " ".join(texts).strip()
            return self._clean_plate_text(plate_text) if plate_text else "UNDETECTED"
        except Exception as e:
            print(f"[WARN] EasyOCR inference error: {e}")
            return "UNDETECTED"

    def _clean_plate_text(self, text: str) -> str:
        """
        Normalize plate text:
        - Uppercase
        - Remove special chars except alphanumeric and spaces/hyphens
        - Strip extra whitespace
        """
        import re
        text = text.upper()
        text = re.sub(r"[^A-Z0-9\s\-]", "", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text if text else "UNDETECTED"
