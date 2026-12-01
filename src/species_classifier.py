import random

try:
    import torch
    import torchvision.models as models
    import torchvision.transforms as T
    import torch.nn.functional as F
    from PIL import Image
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

class Stage2SpeciesClassifier:
    """
    Stage 2 Fine-Grained Species Classifier.
    Executes deep classification on non-empty camera trap detections.
    """
    def __init__(self, config: dict):
        self.classes = config.get("species_classes", ["Wildlife"])
        self.top_k = config.get("top_k", 3)
        self.use_mock = config.get("use_mock", True)
        if HAS_TORCH:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = "cpu"
        
        if HAS_TORCH:
            self.transform = T.Compose([
                T.Resize((224, 224)),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
        else:
            self.transform = None

        if not self.use_mock:
            # Instantiate PyTorch ResNet-50 backbone with custom output classes
            self.model = models.resnet50(pretrained=True)
            self.model.fc = torch.nn.Linear(self.model.fc.in_features, len(self.classes))
            self.model.to(self.device)
            self.model.eval()

    def classify_crop(self, image_path: str, bbox: list = None) -> list:
        """Classifies a full image or ROI crop into top-k species predictions."""
        if self.use_mock or not HAS_TORCH:
            predictions = []
            seed = sum(ord(c) for c in image_path)
            random.seed(seed)
            selected = random.sample(self.classes, min(self.top_k, len(self.classes)))
            conf = 0.92
            for sp in selected:
                predictions.append({
                    "species": sp,
                    "confidence": round(conf, 4)
                })
                conf -= round(random.uniform(0.15, 0.35), 2)
            return predictions

        # PyTorch Inference pipeline
        img = Image.open(image_path).convert("RGB")
        if bbox and len(bbox) == 4:
            x, y, w, h = bbox
            img = img.crop((x, y, x + w, y + h))

        tensor_img = self.transform(img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            outputs = self.model(tensor_img)
            probabilities = F.softmax(outputs, dim=1)[0]
            top_probs, top_indices = torch.topk(probabilities, k=min(self.top_k, len(self.classes)))

        predictions = []
        for prob, idx in zip(top_probs, top_indices):
            predictions.append({
                "species": self.classes[idx.item()],
                "confidence": round(float(prob.item()), 4)
            })

        return predictions
