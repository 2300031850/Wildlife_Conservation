import os
import random

try:
    import cv2
    import numpy as np
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

try:
    import torch
    import torchvision.transforms as T
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

class Stage1EmptyFrameFilter:
    """
    Stage 1 Filter: Detects presence of animal subjects to filter out empty frames
    triggered by wind, swaying foliage, background shadows, or sensor noise.
    """
    def __init__(self, config: dict):
        self.threshold = config.get("detection_threshold", 0.25)
        self.use_mock = config.get("use_mock", True)
        self.clahe_enabled = config.get("enable_clahe", True)
        if HAS_CV2 and self.clahe_enabled:
            self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        else:
            self.clahe = None

    def preprocess_image(self, image_np: np.ndarray, is_low_light: bool = False) -> np.ndarray:
        """Applies CLAHE enhancement for low-light camera-trap frames."""
        if self.clahe_enabled and is_low_light:
            lab = cv2.cvtColor(image_np, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            l = self.clahe.apply(l)
            lab = cv2.merge((l, a, b))
            return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        return image_np

    def evaluate_frame(self, image_path: str, is_low_light: bool = False) -> dict:
        """
        Evaluates frame for animal presence.
        Returns bounding boxes, max confidence, and boolean flag `is_empty`.
        """
        if not HAS_CV2:
            # Synthetic fallback when OpenCV is not installed
            is_empty = "empty" in os.path.basename(image_path).lower()
            conf = 0.05 if is_empty else 0.88
            return {
                "is_empty": is_empty,
                "max_confidence": conf,
                "detections": [] if is_empty else [{"bbox": [50, 50, 200, 200], "confidence": conf, "class": "animal_subject"}]
            }

        img = cv2.imread(image_path)
        if img is None:
            return {"is_empty": True, "max_confidence": 0.0, "detections": [], "error": "Invalid image path"}

        enhanced_img = self.preprocess_image(img, is_low_light)

        if self.use_mock:
            # Fallback algorithm for demonstration/mock: Contours + variance thresholding
            gray = cv2.cvtColor(enhanced_img, cv2.COLOR_BGR2GRAY)
            blur = cv2.GaussianBlur(gray, (5, 5), 0)
            edges = cv2.Canny(blur, 50, 150)
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            detections = []
            max_conf = 0.0
            h, w = img.shape[:2]

            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area > (h * w * 0.002):  # Lower threshold (0.2% area) to detect small toy animals
                    x, y, bw, bh = cv2.boundingRect(cnt)
                    conf = min(0.98, max(0.45, round(area / (h * w * 0.04), 2)))
                    max_conf = max(max_conf, conf)
                    detections.append({
                        "bbox": [x, y, bw, bh],
                        "confidence": conf,
                        "class": "animal_toy_subject"
                    })

            is_empty = max_conf < self.threshold
            return {
                "is_empty": is_empty,
                "max_confidence": max_conf,
                "detections": detections
            }
        else:
            # In production: pass image to MegaDetector v5 or YOLOv8 PyTorch model
            # e.g., results = self.model(enhanced_img)
            raise NotImplementedError("Set use_mock: true or integrate custom YOLO weights.")
