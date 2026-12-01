import os
import json

try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False

class PipelineLogger:
    """Logs prediction evidence, metadata, and species outputs to JSON and CSV."""
    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        self.records = []

    def log_result(self, record: dict):
        self.records.append(record)

    def save(self):
        json_path = os.path.join(self.output_dir, "camera_trap_telemetry.json")
        csv_path = os.path.join(self.output_dir, "camera_trap_telemetry.csv")

        # Save JSON
        with open(json_path, "w") as f:
            json.dump(self.records, f, indent=2)

        # Flatten for CSV export
        flat_data = []
        for r in self.records:
            top_pred = r.get("top_prediction") or {}
            top_species = top_pred.get("species", "N/A")
            top_conf = top_pred.get("confidence", 0.0)
            flat_data.append({
                "file_name": r.get("metadata", {}).get("file_name"),
                "timestamp": r.get("metadata", {}).get("timestamp"),
                "camera_id": r.get("metadata", {}).get("camera_id"),
                "is_low_light": r.get("metadata", {}).get("is_low_light"),
                "is_empty_frame": r.get("is_empty"),
                "top_detected_species": top_species if not r.get("is_empty") else "EMPTY_FRAME",
                "confidence": top_conf if not r.get("is_empty") else 0.0
            })

        if HAS_PANDAS:
            df = pd.DataFrame(flat_data)
            df.to_csv(csv_path, index=False)
        else:
            import csv
            if flat_data:
                keys = flat_data[0].keys()
                with open(csv_path, "w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=keys)
                    writer.writeheader()
                    writer.writerows(flat_data)

        print(f"[Logger] Saved telemetry records to:\n  - JSON: {json_path}\n  - CSV:  {csv_path}")
