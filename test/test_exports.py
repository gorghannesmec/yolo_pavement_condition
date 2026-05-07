#testing Image printings from Tracked Objects

from .test_detection import load_all_detections_from_csv
import video.video_metadata as vmeta

# Usage example (run this to get the list)
if __name__ == "__main__":
    csv_file = r"E:\2025_09-RevisedVideos_Output\tracking_results_GX010096.csv"
    all_detections = load_all_detections_from_csv(csv_file)
    print(f"Loaded {len(all_detections)} DetectionEvent objects.")
    
    # Optional: Print three few for preview
    for event in all_detections[:3]:
        print(event)

    from collections import defaultdict
    by_video = defaultdict(list)
    for e in all_detections:
        by_video[e.video_name].append(e)
    print("Detections per video:", {k: len(v) for k, v in by_video.items()})

