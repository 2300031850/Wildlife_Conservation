import os
import datetime

try:
    from PIL import Image, ExifTags
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

class MetadataExtractor:
    """Extracts EXIF, timestamp, and low-light properties from camera trap images."""

    @staticmethod
    def extract(image_path: str) -> dict:
        metadata = {
            "file_name": os.path.basename(image_path),
            "file_path": os.path.abspath(image_path),
            "timestamp": datetime.datetime.now().isoformat(),
            "camera_id": "UNKNOWN_CAM",
            "is_low_light": False,
            "mean_brightness": 0.0
        }
        
        try:
            if HAS_PIL:
                with Image.open(image_path) as img:
                    gray = img.convert('L')
                    stat = gray.histogram()
                    pixels = sum(stat)
                    brightness = sum(i * stat[i] for i in range(256)) / float(pixels) if pixels else 0
                    metadata["mean_brightness"] = round(brightness, 2)
                    metadata["is_low_light"] = brightness < 60.0

                    exif_data = img._getexif()
                    if exif_data:
                        for tag, value in exif_data.items():
                            tag_name = ExifTags.TAGS.get(tag, tag)
                            if tag_name == "DateTimeOriginal":
                                metadata["timestamp"] = str(value)
                            elif tag_name == "BodySerialNumber" or tag_name == "CameraModelName":
                                metadata["camera_id"] = str(value)
            else:
                # Basic file stat fallback
                stat = os.stat(image_path)
                metadata["timestamp"] = datetime.datetime.fromtimestamp(stat.st_mtime).isoformat()
        except Exception as e:
            metadata["extraction_error"] = str(e)
            
        return metadata
