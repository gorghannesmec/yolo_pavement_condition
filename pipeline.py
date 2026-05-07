from pathlib import Path
import torch
import gc
import video.processed_videos as vprocess
import config.config_loader as config
import detection.road_defect_detector as rdd
import images.image_printing as image_printing

def run_detections() -> int:
    """
    Main detection runner: processes all pending videos → runs YOLO detection → saves to DB.
    Returns total number of detections across all videos.
    """
    cfg_project_dir = config.load_project_dir()
    cfg_yolo = config.load_yolo()
    cfg_gps = config.load_gps()
    cfg_db = config.load_db()

    video_dir = Path(cfg_project_dir['directory']['input_folder'])
    output_dir = Path(cfg_project_dir['directory']['output_folder'])
    output_dir.mkdir(exist_ok=True)

    video_paths = list(video_dir.glob("*.mp4"))
    if not video_paths:
        print(f"No videos found in {video_dir}")
        return 0

    vcount = vprocess.process_pending_videos(cfg_project_dir, cfg_gps, cfg_db, cfg_yolo)
    print(f"Processed & pushed GPS tracks for {vcount} videos.")

    total_detections = 0

    for video_path in video_paths:
        video_name = video_path.stem
        print(f"\nRunning detection for video: {video_name}")

        try:
            detection_events = rdd.run_video(str(video_path), cfg_project_dir, cfg_yolo, cfg_gps, cfg_db)
            if detection_events:
                print(f"Found {len(detection_events)} detections → pushing to DB")
                rdd.save_detections(detection_events, cfg_db, output_dir)
                total_detections += len(detection_events)
            else:
                print(f"No detections found in {video_name}")
            print(f"Video complete: {video_name} - {len(detection_events)} detections processed.")

        except Exception as e:
            print(f"Error processing {video_name}: {e}")

        # Clean up GPU memory
        torch.cuda.empty_cache()
        gc.collect()
        torch.cuda.empty_cache()
        gc.collect()

    print(f"\nAll videos processed. Total detections: {total_detections}")
    return total_detections

def run_image_printing():
    cfg_project_dir = config.load_project_dir()
    inspection_round = cfg_project_dir['project_info']['inspec_round']
    video_dir = Path(cfg_project_dir['directory']['input_folder'])
    output_dir = Path(cfg_project_dir['directory']['output_folder'])
    output_dir.mkdir(exist_ok=True)
    image_printing.print_images_from_db(inspection_round,video_dir,output_dir)
    return None

# MAIN 
if __name__ == "__main__":

    #   run_detection()
    #   run_image_printing()
    run_image_printing()

