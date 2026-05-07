# Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

from pathlib import Path
import torch
import gc
import numpy as np
import pandas as pd

from pathlib import Path
from typing import List
from detection.detection_event import DetectionEvent

import video.video_metadata as vmeta
import video.processed_videos as vprocess
import config.config_loader as config
from collections import defaultdict
from test.test_detection import load_all_detections_from_csv
from multiprocessing import Pool, Manager

import psycopg2
from psycopg2.extras import execute_values

def push_df_to_db(df: pd.DataFrame, db_connection_string: str,insp_round: str, batch_size: int = 1000) -> None:
    if df.empty:
        print("Nothing to push.")
        return

    df["inspection_round"] = insp_round

    INSERT_ORDER = [
            "video_source", "frame_number", "track_id", "defect_class_id",
            "confidence_detect", "degree_classification","inspection_round",
            "frame_x_min", "frame_y_min", "frame_x_max", "frame_y_max",
            "gps_latitude", "gps_longitude", "gps_altitude_m",
            "world_x_len", "world_y_len", "area_world",
            "timestamp",
            ]

    # Type map
    col_map = {
        "video_source":       str,
        "frame_number":       int,
        "track_id":           lambda x: int(x) if pd.notnull(x) else None,
        "defect_class_id":    int,
        "confidence_detect":  float,
        "degree_classification":  str,
        "inspection_round":   lambda x: insp_round,
        "frame_x_min":        float,
        "frame_y_min":        float,
        "frame_x_max":        float,
        "frame_y_max":        float,
        "gps_latitude":       lambda x: float(x) if pd.notnull(x) else None,
        "gps_longitude":      lambda x: float(x) if pd.notnull(x) else None,
        "gps_altitude_m":     lambda x: float(x) if pd.notnull(x) else None,
        "world_x_len":        lambda x: float(x) if pd.notnull(x) else None,
        "world_y_len":        lambda x: float(x) if pd.notnull(x) else None,
        "area_world":         lambda x: float(x) if pd.notnull(x) else None,
        "timestamp":          lambda x: float(x) if pd.notnull(x) else None,
    }

    rows = [tuple(col_map[col](row[col]) for col in INSERT_ORDER) for _, row in df.iterrows()]
    print(f"Pushing {len(rows)} rows using {len(INSERT_ORDER)} columns")
    print("Columns:", INSERT_ORDER)
    insert_sql = f"""
        INSERT INTO wip_current.road_defects (
            {', '.join(INSERT_ORDER)}
        ) VALUES %s
    """
    try:
        with psycopg2.connect(db_connection_string) as conn:
            with conn.cursor() as cur:
                for i in range(0, len(rows), batch_size):
                    batch = rows[i:i + batch_size]
                    execute_values(cur, insert_sql, batch)
                    print(f"  → Pushed batch {i//batch_size + 1}: {len(batch)} rows")
            conn.commit()
        print("All data pushed! Only real fields used.")
    except Exception as e:
        print(f"Push failed: {e}")
        raise

def process_video(args) -> tuple[pd.DataFrame, List[TrackedObject]]:
    """
    Process a single video: assign GPS metadata, calculate sizes, group tracks, and return a DataFrame and tracks.
    
    Args:
        args: Tuple of (video_name, video_events, db_connection_string, camera_height, camera_matrix, dist_coeffs).
    
    Returns:
        Tuple of (DataFrame with all DetectionEvents, List of TrackedObjects).
    """
    video_name, video_events, db_connection_string, camera_height, camera_matrix, dist_coeffs = args
    print(f"\n--- Processing video: {video_name} ---")

    # Fetch GPS DataFrame
    try:
        gps_df = vmeta.get_gps_df_from_db(db_connection_string, video_name)
        if gps_df is None or gps_df.empty:
            print(f"  → No GPS data available for {video_name}")
            return pd.DataFrame(), []
    except Exception as e:
        print(f"  → Failed to fetch GPS data for {video_name}: {e}")
        return pd.DataFrame(), []
    
    video_tracks = to.group_detections_to_tracks(video_events)
    print(f"  → {len(video_events)} events grouped into {len(video_tracks)} tracks")

    # Process tracks and collect data in a single list
    all_data = []
    for track in video_tracks:
        try:
            for event in track.events:
                event.assign_gps_metadata(gps_df)
                event.calculate_real_world_size(camera_height, camera_matrix, dist_coeffs)
            df = track.to_df()
            if not df.empty:
                all_data.extend(df.to_dict('records'))
        except Exception as e:
            print(f"  → Failed to process track {track.track_id}: {e}")
            continue

    # Create a single DataFrame for the video
    video_df = pd.DataFrame(all_data) if all_data else pd.DataFrame()

    torch.cuda.empty_cache()
    gc.collect()
    return video_df, video_tracks

def run_pipeline() -> List[TrackedObject]:
    """
    Main pipeline runner: Load detections from single CSV → group by video → process in parallel → collect DataFrames → push to DB.
    Args:
        None
    Returns:
        List of all TrackedObject instances across videos.
    """
    cfg_project_dir = config.load_project_dir()
    cfg_gps = config.load_gps()
    cfg_yolo = config.load_yolo()
    cfg_db = config.load_db()

    workers = cfg_gps["tools"]["workers"]
    insp_round = cfg_project_dir['project_info']['inspec_round']
    db_connection_string = cfg_db['databases']['url']
    output_dir = Path(cfg_project_dir['directory']['output_folder'])
    output_dir.mkdir(exist_ok=True)
    
    video_dir = cfg_project_dir['directory']['input_folder']
    output_dir = Path(cfg_project_dir['directory']['output_folder'])
    output_dir.mkdir(exist_ok=True)

    # Get video paths (glob *.mp4)
    video_paths = list(Path(video_dir).glob("*.mp4"))
    if not video_paths:
        print(f"No videos found in {video_dir}")
        return []

    vcount = vprocess.process_pending_videos(cfg_project_dir, cfg_gps,cfg_db,cfg_yolo)
    print(f"Processed & Pushed gps tracks of {vcount} videos.")
    
    all_tracked_objects: List[TrackedObject] = []

    results_csv = r"D:\2026-01-WHK-Inspections_Output\tracking_results_db.csv"
    events = load_all_detections_from_csv(results_csv)
    print(f"Loaded {len(events)} events from {results_csv}")

    if not events:
        print(f"No events found in {results_csv}")
        return []

    # Camera 
    camera_height = cfg_gps.get('camera', {}).get('height', 1.0)
    camera_matrix = np.array(cfg_gps['camera']['camera_matrix']['data']).reshape(3, 3)
    dist_coeffs = np.array(cfg_gps['camera']['dist_coeffs']['data'])

    # Group DetectionEvents by video_name
    events_by_video = defaultdict(list)
    for event in events:
        events_by_video[event.video_name].append(event)

    # Multiprocessing
    video_dfs = []
    with Pool(processes=workers) as pool:
        args = [
            (video_name, video_events, db_connection_string, camera_height, camera_matrix, dist_coeffs)
            for video_name, video_events in events_by_video.items()
        ]
        results = pool.map(process_video, args)
        
        for video_name, (video_df, video_tracks) in zip(events_by_video.keys(), results):
            try:
                if not video_df.empty:
                    video_dfs.append(video_df)
                all_tracked_objects.extend(video_tracks)
            except Exception as e:
                print(f"Failed to process video {video_name}: {e}")

    if video_dfs:
        all_df = pd.concat(video_dfs, ignore_index=True)
        push_df_to_db(all_df, db_connection_string, insp_round ,batch_size=1000)
    else:
        print("\nNo data to push to wip_current.road_defects")

    print(f"\nPipeline complete: {len(all_tracked_objects)} total tracks across all videos.")
    return all_tracked_objects

# Entry point
if __name__ == "__main__":
    tracked_objects = run_pipeline()
    print(f"Final: {len(tracked_objects)} tracked objects processed.")