import os
import argparse
import json
from glob import glob

try:
    import yaml
    HAS_YAML = True
except ImportError:
    HAS_YAML = False

from src.metadata_extractor import MetadataExtractor
from src.empty_frame_filter import Stage1EmptyFrameFilter
from src.species_classifier import Stage2SpeciesClassifier
from src.logger import PipelineLogger

class WildlifeInferencePipeline:
    """
    End-to-End Camera Trap Wildlife Species Detection Pipeline.
    Ingests images -> extracts metadata -> filters empty triggers -> classifies species -> logs results.
    """
    def __init__(self, config_path: str = "config.yaml"):
        if HAS_YAML and os.path.exists(config_path):
            with open(config_path, "r") as f:
                self.config = yaml.safe_load(f)
        else:
            self.config = {
                "pipeline": {"name": "CameraTrapWildlifeDetection", "version": "1.0.0"},
                "stage1_empty_filter": {"detection_threshold": 0.25, "input_size": [640, 640], "use_mock": True, "enable_clahe": True},
                "stage2_classifier": {
                    "top_k": 3, "use_mock": True,
                    "species_classes": ["Panthera pardus (Leopard)", "Elephas maximus (Asian Elephant)", "Cervidae (Deer)", "Sus scrofa (Wild Boar)"]
                },
                "output": {"output_dir": "./results"}
            }

        print(f"[Pipeline Initialized] {self.config['pipeline']['name']} v{self.config['pipeline']['version']}")
        self.stage1_filter = Stage1EmptyFrameFilter(self.config["stage1_empty_filter"])
        self.stage2_classifier = Stage2SpeciesClassifier(self.config["stage2_classifier"])
        self.logger = PipelineLogger(self.config["output"]["output_dir"])

    def process_image(self, image_path: str) -> dict:
        # Step 1: Ingestion & EXIF Extraction
        metadata = MetadataExtractor.extract(image_path)
        
        # Step 2: Stage 1 Empty Frame Filter
        stage1_res = self.stage1_filter.evaluate_frame(
            image_path, 
            is_low_light=metadata.get("is_low_light", False)
        )

        record = {
            "metadata": metadata,
            "is_empty": stage1_res["is_empty"],
            "stage1_max_confidence": stage1_res["max_confidence"],
            "detections": stage1_res["detections"],
            "species_predictions": [],
            "top_prediction": None
        }

        # Step 3: Stage 2 Species Classification (Run only if animal is present)
        if not stage1_res["is_empty"]:
            top_bbox = stage1_res["detections"][0]["bbox"] if stage1_res["detections"] else None
            predictions = self.stage2_classifier.classify_crop(image_path, bbox=top_bbox)
            record["species_predictions"] = predictions
            if predictions:
                record["top_prediction"] = predictions[0]

        # Step 4: Record telemetry
        self.logger.log_result(record)
        return record

    def run_directory(self, input_dir: str):
        valid_exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp")
        image_files = []
        for ext in valid_exts:
            image_files.extend(glob(os.path.join(input_dir, ext)))
            image_files.extend(glob(os.path.join(input_dir, ext.upper())))

        print(f"[Pipeline Execution] Found {len(image_files)} image files in {input_dir}")
        for img_path in image_files:
            res = self.process_image(img_path)
            status = "EMPTY (Filtered)" if res["is_empty"] else f"SPECIES: {res['top_prediction']['species']} ({res['top_prediction']['confidence']*100:.1f}%)"
            print(f" -> {os.path.basename(img_path)} | {status}")

        self.logger.save()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Wildlife Camera Trap Species Detection Pipeline")
    parser.add_argument("--input", type=str, default="./sample_images", help="Path to input image directory or file")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config file")
    args = parser.parse_args()

    # Create dummy sample dir & synthetic frame for quick testing if input dir doesn't exist
    if not os.path.exists(args.input):
        os.makedirs(args.input, exist_ok=True)
        # Create dummy test files
        with open(os.path.join(args.input, "test_animal_frame.jpg"), "w") as f:
            f.write("mock_image_content_animal")
        with open(os.path.join(args.input, "test_empty_frame.jpg"), "w") as f:
            f.write("mock_image_content_empty")
        print(f"[Setup] Generated sample images in {args.input}")

    pipeline = WildlifeInferencePipeline(args.config)
    pipeline.run_directory(args.input)
