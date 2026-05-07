#  Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
from ultralytics import YOLO
import pandas as pd
from pathlib import Path
import torch
import gc
from dataclasses import dataclass, asdict

import os
from pathlib import Path
from typing import List, Dict
from detection.detection_event import DetectionEvent
import video.video_metadata as vmeta

from dataclasses import asdict
import pandas as pd
from sqlalchemy import create_engine
from typing import Optional, List

#Please note -> video_name here and in sub functions -> video_source 

def load_det_model(cfg_yolo):
    model_path =cfg_yolo["detection"].get("detection_model")
    return YOLO(model_path)

def load_class_model(cfg_yolo):
    class_models = {
        int(class_id): YOLO(model_path)
        for class_id, model_path in cfg_yolo["classification_models"].items()
    }
    return class_models

def run_video(video_path: str,cfg_project_dir: Dict,cfg_yolo: Dict,cfg_gps: Dict,cfg_db: Dict, ) -> List[DetectionEvent]:
    """
    Linear chain: Load video → Detect/track → Enrich (GPS) → Output.
    
    Args:
        video_path: str to MP4.
        configs: Dict from yolo_config.yaml (model_path, conf, etc.; add exiftool_path if not global).
        output_dir: Path for per-video outputs.
        exiftool_path: Path to ExifTool executable.
    
    Returns:
        List of DetectionEvent for this video.
    """
    output_dir = cfg_project_dir["directory"].get("output_folder")
    video_source = Path(video_path).stem # Confirm Video path passes correctly
    frames_dir = Path(output_dir) / "frames"
    frames_dir.mkdir(exist_ok=True)
    
    db_conn_str = cfg_db['databases']['url']
    db_schema  = cfg_db['databases']['schema']
    det_model = load_det_model(cfg_yolo)
    classifier_models = load_class_model(cfg_yolo)

    #Extract Meta data needed
    fps = vmeta.extract_fps_from_db(db_conn_str,db_schema, video_source)
    start_ts = vmeta.extract_start_timestamp_from_db(db_conn_str,db_schema,video_source)
    gps_df = vmeta.get_video_gps_df(db_conn_str,db_schema, video_source) 

    # Detect & Track (YOLO whole-video generator → events list)
    all_events: List[DetectionEvent] = []
    frame_number = 0
    for r in det_model.track(
        source=video_path,
        tracker=cfg_yolo["detection"].get("tracker_yaml"),
        stream=True,
        save=False,
        batch=cfg_yolo["detection"].get("batch_size"),
        vid_stride=cfg_yolo["detection"].get("vid_stride"),
        imgsz=cfg_yolo["detection"].get("imgsz"),
        conf=cfg_yolo["detection"].get("conf")
    ):
        # Extract events per frame
        if r.boxes.id is not None:
            boxes = r.boxes.xyxy.cpu().numpy()
            track_ids = r.boxes.id.int().cpu().tolist()
            confs = r.boxes.conf.cpu().tolist()
            cls_ids = r.boxes.cls.cpu().tolist()
            frame = r.orig_img
            
            for box, track_id, conf, cls_id in zip(boxes, track_ids, confs, cls_ids):
                x1, y1, x2, y2 = map(int, box)
                crop = frame[y1:y2, x1:x2]
                
                # Classify
                clf_label = "NotRated"
                clf_model = classifier_models.get(cls_id)
                if clf_model:
                    clf_results = clf_model(crop)
                    clf_id = clf_results[0].probs.top1
                    clf_label = clf_results[0].names[clf_id]

                # Create event
                event = DetectionEvent(
                    video_source=video_source,
                    frame_number=frame_number,
                    track_id=track_id,
                    defect_class_id=int(cls_id),
                    class_name= "BLANK",
                    confidence_detect=conf,
                    degree_classification=clf_label,
                    frame_x_min=x1, frame_y_min=y1, frame_x_max=x2, frame_y_max=y2
                )

                time, lat, lon, alt, accel_x, accel_y, accel_z, gyro_x, gyro_y, gyro_z = vmeta.get_frame_gps(gps_df, frame_number)
                event.time_stamp = time
                event.gps_latitude = lat
                event.gps_longitude = lon
                event.gps_altitude_m = alt
                event.gps_accel_x = accel_x
                event.gps_accel_y = accel_y
                event.gps_accel_z = accel_z
                event.gps_gyro_x = gyro_x
                event.gps_gyro_y = gyro_y
                event.gps_gyro_z = gyro_z
                all_events.append(event)

        frame_number += cfg_yolo["detection"].get("vid_stride")
    torch.cuda.empty_cache()
    gc.collect()
    torch.cuda.empty_cache()
    gc.collect()
    return all_events

def save_detections(detections: List[DetectionEvent], cfg_db,output_dir):
    if not detections:
        return
    df = pd.DataFrame([asdict(d) for d in detections])
    # Get table and schema from config (with sensible defaults)
    table_name = 'road_defects'
    db_schema  = cfg_db['databases']['schema']          # None = default schema
    
    engine = create_engine(cfg_db['databases']['url'])
    
    try:

        db_columns = ['video_source', 'frame_number', 'track_id', 'defect_class_id', 'confidence_detect', 'degree_classification', 'frame_x_min', 'frame_y_min', 'frame_x_max', 'frame_y_max', 'timestamp', 'gps_latitude', 'gps_longitude', 'gps_altitude_m', 'world_x_len', 'world_y_len', 'area_world']
        df_to_save = df[db_columns]

        output_csv = Path(output_dir) / "tracking_results.csv"
        if not os.path.exists(output_csv):
            df_to_save.to_csv(output_csv, mode='w', header=True, index=False)
        else:
            df_to_save.to_csv(output_csv, mode='a', header=False, index=False)

        df_to_save.to_sql(
            name=table_name,
            con=engine,
            schema=db_schema,            # only used if not None
            if_exists="append",
            index=False,
            method="multi",               # faster bulk insert
            chunksize=1000                # good default for large lists
        )
        print(f"Saved {len(df)} detections to {db_schema or 'default schema'}.{table_name}")
    
    except Exception as e:
        print(f"Error saving detections: {e}")
        raise
    
    finally:
        engine.dispose()   # always close connection