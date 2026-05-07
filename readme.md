
## Support and Maintenance

This repository is published to satisfy open‑source licensing obligations.

The codebase reflects internal research and engineering workflows and is provided **as‑is**.
There is **no guarantee** that the software will run out of the box in other environments.

- No active development is planned
- No user support is provided
- Issues and pull requests may not be monitored or responded to
- Compatibility with future versions of dependencies is not guaranteed

You are welcome to fork and adapt the code to your own needs.

Directory set up ->
Master:
├── README.md                 # Overview, setup (venv, ExifTool), usage (run_batch_detection.py), flow diagram
├── requirements.txt          # ultralytics, opencv-python, pandas, geopandas, pyyaml, pytest (add subprocess if needed)
├── config/
│   ├── yolo_config.yaml      # model_path, conf, imgsz, vid_stride, batch, tracker_yaml, gps_tags: [list of tags], gps_enabled: true
│   ├── exports.yaml          # format, crs, per_video
│   └── processing.yaml       # resume enabled, processed_csv
├── detection/
│   ├── road_defect_detector.py # load_yolo_model(model_path) → YOLO instance; detect_and_track_video(video_path, classifier_models) → yields DetectionEvents per frame (filters defects, clf integration)
│   └── detection_event.py    # DetectionEvent class with enrich_gps(lat, lon, alt, ts) method for object-level GPS
├── tracking/
│   ├── tracker.py            # update_tracks(events: List[DetectionEvent], tracks: dict) → aggregates into TrackedObject dict
├── metadata/
│   └── video_metadata.py     # process_gps_track(video_path, exiftool_path, tags) → pd.DataFrame of GPS data (timestamped lat/lon/alt)
├── video/
│   ├── video_handler.py      # Helpers for video I/O: extract_fps(), extract_start_timestamp(), get_frame_gps(df_gps, frame_id, video_path, exiftool_path, start_ts) → (lat, lon, alt); optional yield_frames() if per-frame OpenCV needed
│   └── processed_videos.py   # init_processed_csv(), get_pending_videos(), mark_processed()
├── exports/
│   └── shapefile_exporter.py # export_detections_to_points(events, path), export_tracks_to_lines(tracks, path) → GeoDataFrame/shapefile
├── pipeline.py               # process_video(video_path, configs, output_dir, exiftool_path) → List[DetectionEvent] (full chain: metadata → YOLO loop → enrich events → outputs)
├── run_batch_detection.py    # main(): Load configs, loop over pending videos → call process_video(), batch summary
└── tests/
    ├── test_metadata.py      # Test process_gps_track with mock subprocess (pytest-mock)
    ├── test_detection.py     # Test DetectionEvent creation/enrich_gps
    ├── test_tracked_object.py # Test update_tracks aggregation
    ├── test_exports.py       # Test exports with mock events
    └── test_video_handler.py # Test extract_fps, get_frame_gps with sample DF/video
    └── test_pipeline.py      # Integration: Mock YOLO, assert events have GPS