from typing import Set, List, Dict
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from sqlalchemy import create_engine, text
import config.config_loader as config  # Assuming your config module
import video.video_metadata as vmeta  # Assuming your video metadata extraction module

def get_processed_videos( db_connection_string: str, db_schema: str, inspection_round: str) -> Set[str]:
    """
    Query DB for all processed video names (cached as set for fast lookup).
    
    Args:
        db_connection_string: SQLAlchemy connection string (e.g., 'postgresql://.../wip_current')
        db_schema: Schema name (e.g. 'public', 'inspection')
        inspection_round: The specific inspection round to filter by
    
    Returns:
        Set of video_sources already processed for the given inspection_round
    """
    engine = create_engine(db_connection_string)
    try:
        with engine.connect() as conn:
            # Use schema-qualified table name
            table = f"{db_schema}.video_metadata" if db_schema else "video_metadata"
            print(table)
            query = text(f"SELECT video_source FROM {table} WHERE inspection_round = :inspection_round")
            result = conn.execute(query, {"inspection_round": inspection_round})
            processed = {row[0] for row in result.fetchall()}
        print(f"Loaded {len(processed)} processed videos from DB for inspection_round '{inspection_round}'.")
        return processed
    
    finally:
        engine.dispose()

def is_video_processed(video_name: str,db_connection_string: str,db_schema: str,inspection_round: str) -> bool:
    """
    Check if a specific video has been processed for the given inspection round.
    
    Args:
        video_name: Stem of the video file (e.g., 'GX010023')
        db_connection_string: SQLAlchemy connection string
        db_schema: Database schema name (e.g., 'public', 'wip_current')
        inspection_round: The inspection round to check
    
    Returns:
        True if a matching row exists in {schema}.video_metadata
    """
    engine = create_engine(db_connection_string)
    
    try:
        with engine.connect() as conn:
            table = f"{db_schema}.video_metadata" if db_schema else "video_metadata"
            query = text(
                f"SELECT 1 FROM {table} "
                "WHERE video_source = :video_source AND inspection_round = :inspection_round"
            )
            result = conn.execute(
                query,
                {"video_source": video_name, "inspection_round": inspection_round}
            )
            return result.fetchone() is not None
    
    finally:
        engine.dispose()

def scan_video_dir(video_dir) -> List[Path]:
    """
    Scan directory for MP4 videos.
    Args:
        video_dir: Path or str to directory containing videos.
    Returns:
        List of video Path objects.
    """
    video_dir = Path(video_dir)  # Convert str to Path if needed
    videos = list(video_dir.glob("*.MP4")) + list(video_dir.glob("*.mp4"))  # Case-insensitive
    print(f"Found {len(videos)} videos in {video_dir}.")
    return videos

def process_pending_videos(cfg_project_dir: Dict, cfg_gps: Dict, cfg_db: Dict, cfg_yolo: Dict) -> int:
    """
    Main entry point: Scan dir, filter unprocessed videos, multi-thread extraction/push.
    
    Args:
        cfg_project_dir: Dict from config.load_project_dir() (e.g., {'video_dir': 'D:/...', 'project_info': {'inspec_round': '2025-08V4'}}).
        cfg_gps: Dict from config.load_gps() (e.g., {'gps': {'enabled': ...}}).
        cfg_db: Dict from config.load_db() (e.g., {'databases': {'url': 'postgresql://...'}}).
    
    Returns:
        Number of videos successfully processed.
    """
    
    # Pull info from config
    video_dir_str = cfg_project_dir['directory']['input_folder']
    video_dir = Path(video_dir_str).resolve()
    max_workers = cfg_gps['tools']['workers']
    exiftool_path = cfg_gps['tools']['exiftool_path']
    inspection_round = cfg_project_dir['project_info']['inspec_round']
    db_connection_string = cfg_db['databases']['url']
    db_schema  = cfg_db['databases']['schema']
    static_tags = cfg_gps['gps']['static_tags']
    vid_stride = cfg_yolo["detection"]["vid_stride"]

    if not cfg_gps['gps']['enabled']:
        print("GPS processing disabled; skipping.")
        return 0

    processed_videos = get_processed_videos(db_connection_string,db_schema,inspection_round)
    video_paths = scan_video_dir(video_dir)
    pending_videos = [vp for vp in video_paths if Path(vp).stem not in processed_videos]
    if not pending_videos:
        print("No pending videos to process.")
        return 0
    print(f"Processing {len(pending_videos)} pending videos for inspection_round '{inspection_round}'...")
    
    # Multi-thread push (pass extracted values via lambda)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        results = list(executor.map(
            lambda vp: vmeta.extract_and_push_video_metadata(
                video_path=vp,
                exiftool_path=exiftool_path,
                static_tags=static_tags,
                vid_stride=vid_stride,
                db_conn_str=db_connection_string,
                db_schema=db_schema,
                inspection_round=inspection_round
            ), 
            pending_videos
        ))
    
    processed_count = sum(results)
    return processed_count