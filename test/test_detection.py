# Function to load detections from the specified CSV and return a list of DetectionEvent objects
import pandas as pd
from pathlib import Path
from detection.detection_event import DetectionEvent
import yaml
from typing import Dict

def load_all_detections_from_csv(csv_path: str | Path) -> list[DetectionEvent]:
    """
    Loads all detections from the tracking_results.csv file and creates a list of DetectionEvent objects.
    
    Args:
        csv_path: Path to the CSV file (e.g., r"E:\2025_09-RevisedVideos_Output\tracking_results.csv").
    
    Returns:
        List of all DetectionEvent objects from the CSV.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")
    
    config_path: str = "config/yolo_config.yaml"
    # Load class mapping from config
    class_mapping: Dict[int, str] = {}
    try:
        with open(config_path) as f:
            configs = yaml.safe_load(f)
        class_mapping = configs.get('detection_model', {}).get('class_name', {})
    except (FileNotFoundError, yaml.YAMLError):
        print(f"Warning: Could not load {config_path}; using CSV class_label as fallback for class_name.")

    df = pd.read_csv(csv_path)
    events = []
    for _, row in df.iterrows():
        # Handle potential NaN for track_id
        track_id = int(row["track_id"]) if pd.notna(row["track_id"]) else None
        
        # Create DetectionEvent with required positional arguments
        event = DetectionEvent(
            video_name=str(row["video_name"]),
            frame_number=int(row["frame"]),
            track_id=track_id,
            class_id=int(row["class_id"]),
            class_name=class_mapping.get(int(row["class_id"]),"Unknown"),
            degree_class=str(row["class_label"]),   # Map CSV class_label to class_name
            conf=float(row["confidence"]),
            x1=int(row["x1"]),
            y1=int(row["y1"]),
            x2=int(row["x2"]),
            y2=int(row["y2"])
        )
        
        events.append(event)
    return events