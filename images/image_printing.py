import config.config_loader as config
import pandas as pd
import sqlalchemy
import numpy as np
import os
import cv2
import torch
import PyNvVideoCodec as nvc
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import cpu_count # MAX CPU Count ??
from pathlib import Path
from tqdm import tqdm

MAX_IMAGE_CHUNK =200

def load_road_defects_df(engine: 'sqlalchemy.engine.Engine',db_schema: str) -> pd.DataFrame:
    """
    Load the ranked road defects data with schema support.
    Returns deduplicated rows (highest confidence per defect_id).
    """
    table_road_defects = f"{db_schema}.road_defects"
    table_video_meta   = f"{db_schema}.video_metadata"
    table_defect_class = f"{db_schema}.defect_classes"
    print("Loading:")
    print(table_road_defects)
    print(table_video_meta)
    print(table_defect_class)
    query = f"""
    WITH ranked AS (
        SELECT 
            rd.video_source,
            rd.defect_id,
            TO_CHAR(vm.gps_datetime, 'YYYY-MM-DD HH24:MI:SS') AS date,
            rd.road_no,
            dc.defect_class_name AS defect_type,
            rd.confidence_detect,
            rd.segment_id_500m AS segment_id,
            rd.frame_number,
            rd.inspection_round,
            rd.frame_x_min,
            rd.frame_y_min,
            rd.frame_x_max,
            rd.frame_y_max,
            rd.id,
            ROW_NUMBER() OVER (
                PARTITION BY rd.defect_id 
                ORDER BY rd.confidence_detect DESC, rd.id DESC
            ) AS rn
        FROM {table_road_defects} rd
        LEFT JOIN {table_video_meta} vm 
            ON rd.video_source = vm.video_source
        LEFT JOIN {table_defect_class} dc 
            ON rd.defect_class_id = dc.defect_class_id
        WHERE rd.defect_id IS NOT NULL
          AND rd.is_deleted IS NOT TRUE
    )
    SELECT
        video_source,
        defect_id,
        date,
        road_no,
        defect_type,
        confidence_detect,
        segment_id,
        frame_number,
        inspection_round,
        frame_x_min,
        frame_y_min,
        frame_x_max,
        frame_y_max,
        id
    FROM ranked
    WHERE rn = 1;
    """
    df = pd.read_sql(sqlalchemy.text(query), engine)
    print(f"Loaded {len(df)} road defect rows (deduplicated by defect_id)")
    return df

def mark_as_unverified(engine: 'sqlalchemy.engine.Engine',row_ids: list[int],db_schema: str) -> int:
    """
    Set verified = FALSE for given row IDs (only if currently NULL).
    Returns number of rows affected.
    """
    if not row_ids:
        print("No rows to update.")
        return 0

    table_name = f"{db_schema}.road_defects"
    update_query = f"""
    UPDATE {table_name}
    SET verified = FALSE
    WHERE id = ANY(:row_ids)
      AND verified IS NULL;
    """
    with engine.begin() as conn:
        result = conn.execute(
            sqlalchemy.text(update_query),
            {"row_ids": row_ids}
        )
        affected = result.rowcount

    print(f"Marked {affected} rows as verified = FALSE")
    return affected

def draw_metadata_panel(frame, row):
    """
    Draw the metadata tags (Defect ID, Date, Road, etc.) on top of the annotated frame.
    """
    raw_items = [
        ("Defect ID:", row["defect_id"]),
        ("Date:", row["date"]),
        ("Road No.:", row["road_no"]),
        ("Class:", row["defect_type"]),
        ("Confidence:", f"{row['confidence_detect']:.2f}"),
        ("Segment ID:", row["segment_id"]),
    ]
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.8
    font_thickness = 2
    color_bg = (255, 0, 0)       # blue background
    color_text = (255, 255, 255) # white text
    margin = 20
    padding = 10
    line_spacing = 5
    y_offset = margin
    for title, value in raw_items:
        if pd.isna(value) or str(value).strip() == "":
            continue

        title_str = str(title)
        value_str = str(value)
        (title_w, text_h), _ = cv2.getTextSize(title_str, font, font_scale, font_thickness)
        (value_w, _), _ = cv2.getTextSize(value_str, font, font_scale, font_thickness)
        total_width = title_w + value_w + 3 * padding

        x = margin
        y = y_offset + text_h
        cv2.rectangle(frame, (x, y - text_h - padding),
                      (x + total_width, y + padding), color_bg, -1)
        cv2.putText(frame, title_str, (x + padding, y),
                    font, font_scale, color_text, font_thickness, cv2.LINE_AA)
        cv2.putText(frame, value_str, (x + title_w + 2 * padding, y),
                    font, font_scale, color_text, font_thickness, cv2.LINE_AA)
        y_offset += text_h + 2 * padding + line_spacing

    return frame

def annotate_detection(args):
    """
    Draw bounding box and metadata for one detection, save image.
    """
    img_bgr, row, save_path, video_name = args
    frame_num = int(row["frame_number"])
    x1, y1, x2, y2 = map(int, [row["frame_x_min"], row["frame_y_min"], row["frame_x_max"], row["frame_y_max"]])
    cv2.rectangle(img_bgr, (x1, y1), (x2, y2), (255, 0, 0), 5)
    label = f"{row['defect_type']} ({row['confidence_detect']:.2f})"
    cv2.putText(img_bgr, label, (x1, max(0, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 00, 0), 3, cv2.LINE_AA)
    img_bgr = draw_metadata_panel(img_bgr, row)
    cv2.imwrite(save_path, img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])

def extract_frames_pynv(decoder, frame_indices):
    """
    Efficiently extract multiple frames from video using PyNvVideoCodec decoder.
    Returns {frame_idx: np.ndarray (BGR)}.
    """
    frame_batch = decoder.get_batch_frames_by_index(frame_indices)
    frame_map = {}
    for idx, frame in zip(frame_indices, frame_batch):
        tensor = torch.from_dlpack(frame)
        img_rgb = tensor.cpu().numpy()
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        frame_map[idx] = img_bgr
    return frame_map

def process_video(video_name, df_video, video_dir, output_dir):
    """
    Process all detections for one video, saving all annotated frames
    into a single flat output directory (no subfolders).
    """
    video_path = os.path.join(video_dir, f"{video_name}.MP4")
    if not os.path.exists(video_path):
        print(f"Video not found: {video_path}")
        return
    frame_nums = sorted(df_video["frame_number"].unique())
    print(f"{video_name}: {len(frame_nums)} frames, {len(df_video)} detections")
    
    try:
        decoder = nvc.SimpleDecoder(
            video_path,
            use_device_memory=True,
            output_color_type=nvc.OutputColorType.RGB
        )
    except Exception as e:
        print(f"Decoder error for {video_name}: {e}")
        return
    
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    frame_nums = sorted(df_video["frame_number"].unique())
    frame_nums = [min(int(f), total_frames - 1) for f in frame_nums]

    for i in range(0, len(frame_nums), MAX_IMAGE_CHUNK):
        chunk_frames = frame_nums[i:i + MAX_IMAGE_CHUNK]
        frame_images = extract_frames_pynv(decoder, chunk_frames)
        args = []
        grouped = df_video.groupby("frame_number")
        for f in chunk_frames:
            if f in grouped.groups and f in frame_images:
                for _, row in grouped.get_group(f).iterrows():
                    filename = f"{row['defect_id']}_fn_{int(row['frame_number'])}.jpg"
                    defect_type = row['defect_type']

                    defect_output_dir = os.path.join(output_dir, defect_type)
                    os.makedirs(defect_output_dir, exist_ok=True)

                    output_path = os.path.join(defect_output_dir, filename)
                    args.append((frame_images[f].copy(), row, output_path, video_name))

        if args:
            with ThreadPoolExecutor(max_workers=min(cpu_count(), len(args))) as ex:
                list(ex.map(annotate_detection, args))
        del frame_images
        #torch.cuda.empty_cache() 
    torch.cuda.empty_cache()
    # print(f"Completed {video_name}")

def print_images_from_db(inspection_round: str,video_dir: str | Path,output_dir: str | Path) -> None:
    """
    Main function: load defects from DB for one inspection round,
    process videos, mark as unverified.
    """
    cfg_db=config.load_db()
    db_connection_string = cfg_db['databases']['url']
    db_schema = cfg_db['databases']['schema']
    engine = sqlalchemy.create_engine(db_connection_string)
    road_defects_df = load_road_defects_df(engine, db_schema)
    if road_defects_df.empty:
        print("No data found.")
        engine.dispose()
        return

    road_defects_df = road_defects_df[road_defects_df["inspection_round"] == inspection_round].copy()
    print(
        f"Processing {len(road_defects_df)} detections across "
        f"{road_defects_df['video_source'].nunique()} videos "
        f"for round '{inspection_round}'"
    )
    row_ids = road_defects_df['id'].tolist()
    mark_as_unverified(engine, row_ids,db_schema)
    engine.dispose()
    output_subdir = Path(output_dir) / inspection_round
    os.makedirs(output_subdir, exist_ok=True)
    for video_name, group in tqdm(road_defects_df.groupby("video_source"),
                              total=road_defects_df["video_source"].nunique(),
                              desc="Videos"):
        process_video(video_name, group, video_dir, output_subdir)
    print("Image Printing complete.")
