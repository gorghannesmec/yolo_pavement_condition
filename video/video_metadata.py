
from datetime import datetime
import pandas as pd  # For pd.to_datetime
import subprocess
from pathlib import Path
import numpy as np
from datetime import datetime
from typing import Optional, Union,List, Tuple, Dict, Any
import logging
from sqlalchemy import create_engine, text
import re
import pyarrow.parquet as pq
import pyarrow as pa
import io

def get_frame_gps(
    df_video: pd.DataFrame,
    frame_id: int,
) -> Optional[Tuple[float, float, float, float, float, float, float, float, float, float]]:
    """
    Retrieve GPS and IMU data for a specific frame from the GPS DataFrame using the DataFrame index.

    Args:
        df_video: GPS DataFrame with frame-aligned data (index as FrameNumber, columns: Timestamp_ms_frame,
                  GPSLatitude, GPSLongitude, GPSAltitude, Accelerometer_X/Y/Z, Gyroscope_X/Y/Z).
        frame_id: Frame number (0-based).
        fps: Ignored. Included for backward compatibility.
        start_ts: Ignored. Included for backward compatibility.

    Returns:
        Ten values (Timestamp_ms_frame, GPSLatitude, GPSLongitude, GPSAltitude, Accelerometer_X, Accelerometer_Y,
        Accelerometer_Z, Gyroscope_X, Gyroscope_Y, Gyroscope_Z) for direct unpacking, or None if not found or invalid.
    """
    try:
        if df_video is None or df_video.empty:
            logging.warning(f"No data in DataFrame for frame {frame_id}")
            return None, None, None, None, None, None, None, None, None, None

        # Define column names
        required_cols = [
            'Timestamp_ms_frame', 'GPSLatitude', 'GPSLongitude', 'GPSAltitude',
            'Accelerometer_X', 'Accelerometer_Y', 'Accelerometer_Z',
            'Gyroscope_X', 'Gyroscope_Y', 'Gyroscope_Z'
        ]

        # Ensure required columns exist
        missing_cols = [col for col in required_cols if col not in df_video.columns]
        if missing_cols:
            logging.warning(f"Missing columns {missing_cols} in DataFrame for frame {frame_id}")
            return None, None, None, None, None, None, None, None, None, None

        # Check if frame_id exists in the DataFrame index
        if frame_id not in df_video.index:
            logging.warning(f"No data found for frame {frame_id}")
            return None, None, None, None, None, None, None, None, None, None

        # Extract data for the specified frame
        row = df_video.loc[frame_id]
        result = (
            float(row['Timestamp_ms_frame']) if pd.notna(row['Timestamp_ms_frame']) else None,
            float(row['GPSLatitude']) if pd.notna(row['GPSLatitude']) else None,
            float(row['GPSLongitude']) if pd.notna(row['GPSLongitude']) else None,
            float(row['GPSAltitude']) if pd.notna(row['GPSAltitude']) else None,
            float(row['Accelerometer_X']) if pd.notna(row['Accelerometer_X']) else None,
            float(row['Accelerometer_Y']) if pd.notna(row['Accelerometer_Y']) else None,
            float(row['Accelerometer_Z']) if pd.notna(row['Accelerometer_Z']) else None,
            float(row['Gyroscope_X']) if pd.notna(row['Gyroscope_X']) else None,
            float(row['Gyroscope_Y']) if pd.notna(row['Gyroscope_Y']) else None,
            float(row['Gyroscope_Z']) if pd.notna(row['Gyroscope_Z']) else None
        )

        # Check if any critical values are None (except Timestamp_ms_frame, which may be optional)
        if any(x is None for x in result[1:]):
            logging.warning(f"Invalid data for frame {frame_id}: {result}")
            return None, None, None, None, None, None, None, None, None, None

        return result

    except Exception as e:
        logging.warning(f"Error retrieving data for frame {frame_id}: {str(e)}")
        return None, None, None, None, None, None, None, None, None, None

# Meta data extraction ->

def extract_static_metadata(video_path: str, exiftool_path: str, static_tags: list, inspection_round: str) -> dict:
    """
    Extract static metadata using ExifTool and parse to dict with mapped keys.
    """
    raw_data = {}
    filename = Path(video_path).name
    for tag in static_tags:
        cmd = [exiftool_path, "-n", "-s3", "-ee", f"-{tag}", video_path]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        
        if proc.returncode == 0 and proc.stdout.strip():
            lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
            if lines:
                # For static tags with -s3, output is value only (no "Key : Value")
                # Use tag name as key, first line as value
                short_key = tag.split(':')[-1].lower()  # e.g., 'QuickTime:CreateDate' → 'createdate'
                raw_value = lines[0]
                raw_data[short_key] = raw_value
        else:
            stderr_msg = proc.stderr.strip() if proc.stderr.strip() else 'No output'
            if 'ExtractEmbedded' not in stderr_msg:
                print(f"ExifTool failed for static {tag} in {filename}: {stderr_msg}")
    
    data = {}
    if 'createdate' in raw_data and raw_data['createdate'].strip():
        try:
            data['created_at'] = datetime.strptime(raw_data['createdate'], '%Y:%m:%d %H:%M:%S.%f') if '.' in raw_data['createdate'] else datetime.strptime(raw_data['createdate'], '%Y:%m:%d %H:%M:%S')
        except ValueError as e:
            print(f"Date parse error for {filename}: {e} (raw: '{raw_data['createdate']}')")
            data['created_at'] = raw_data['createdate']
    if 'videoframerate' in raw_data:
        raw_fps = raw_data['videoframerate'].strip()
        try:
            if ' ' in raw_fps:  # e.g., '240000 1001' → 240000 / 1001
                num, den = map(int, raw_fps.split())
                data['frame_rate'] = num / den
            else:
                data['frame_rate'] = float(raw_fps)
        except (ValueError, ZeroDivisionError) as e:
            print(f"Frame rate parse error for {filename}: {e} (raw: '{raw_fps}')")
            data['frame_rate'] = None
    if 'gpsdatetime' in raw_data and raw_data['gpsdatetime'].strip():
        try:
            data['gps_datetime'] = datetime.strptime(raw_data['gpsdatetime'], '%Y:%m:%d %H:%M:%S.%f') if '.' in raw_data['gpsdatetime'] else datetime.strptime(raw_data['gpsdatetime'], '%Y:%m:%d %H:%M:%S')
        except ValueError:
            data['gps_datetime'] = raw_data['gpsdatetime']
    data['inspection_round'] = inspection_round
    return data

def extract_imu_data_text_parsed(video_path: Union[str, Path], exiftool_path: Union[str, Path], imu_tag: str, sample_interval_ms: float = 5.0) -> pd.DataFrame:
    """
    Extract IMU data (accelerometer or gyroscope) using ExifTool and text parsing.

    Args:
        video_path: Path to GoPro MP4 file.
        exiftool_path: Path to exiftool executable.
        imu_tag: ExifTool tag (e.g., 'GoPro:Accelerometer', 'GoPro:Gyroscope').
        sample_interval_ms: Sampling interval in milliseconds (default 5.0 for 200 Hz).

    Returns:
        pd.DataFrame: DataFrame with XYZ data and relative timestamps (ms), or empty DataFrame if extraction fails.
    """
    video_path = Path(video_path)
    exiftool_path = Path(exiftool_path)
    cmd = [str(exiftool_path), "-n", "-s3", "-ee", "-b", f"-{imu_tag}", str(video_path)]
    
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, errors='ignore')
        if proc.returncode != 0 or not proc.stdout.strip():
            return pd.DataFrame()

        raw_output = proc.stdout.strip()
        float_pattern = r'[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?'
        str_floats = re.findall(float_pattern, raw_output)
        
        floats = [float(val) for val in str_floats if re.match(float_pattern, val)]
        if not floats:
            return pd.DataFrame()

        if len(floats) % 3 != 0:
            floats = floats[:-(len(floats) % 3)]
        
        xyz = np.array(floats).reshape(-1, 3)
        tag_name = imu_tag.split(':')[-1]
        
        df_imu = pd.DataFrame({
            f"{tag_name}_X": xyz[:, 0],
            f"{tag_name}_Y": xyz[:, 1],
            f"{tag_name}_Z": xyz[:, 2],
            'Timestamp_ms_relative': np.arange(0.0, len(xyz) * sample_interval_ms, sample_interval_ms)
        })
        df_imu['Timestamp_ms_relative'] = df_imu['Timestamp_ms_relative'].round(3)
        
        return df_imu

    except Exception:
        return pd.DataFrame()

def extract_gps_data(video_path: Union[str, Path], exiftool_path: Union[str, Path]) -> pd.DataFrame:
    """
    Extract GPS data (latitude, longitude, altitude, timestamp) from GoPro video.

    Args:
        video_path: Path to GoPro MP4 file.
        exiftool_path: Path to exiftool executable.

    Returns:
        pd.DataFrame: DataFrame with GPS data (GPSLatitude, GPSLongitude, GPSAltitude, Timestamp_ms_absolute,
                      Timestamp_ms_relative) or empty DataFrame if extraction fails.
    """
    try:
        video_path = Path(video_path)
        exiftool_path = Path(exiftool_path)
        gps_tags = ["GoPro:GPSDateTime", "GoPro:GPSLatitude", "GoPro:GPSLongitude", "GoPro:GPSAltitude"]
        gps_data = {}

        # Extract data for each GPS tag
        for tag in gps_tags:
            cmd = [str(exiftool_path), "-n", "-s3", "-ee", f"-{tag}", str(video_path)]
            proc = subprocess.run(cmd, capture_output=True, text=True, errors='ignore')
            if proc.returncode != 0 or not proc.stdout.strip():
                gps_data[tag.split(':')[-1]] = []
            else:
                gps_data[tag.split(':')[-1]] = [line.strip() for line in proc.stdout.strip().splitlines() if line.strip()]

        # Return empty DataFrame if no data is available
        if not any(gps_data.values()):
            return pd.DataFrame()

        # Pad shorter lists with NaN to ensure equal length
        n_gps = max(len(vals) for vals in gps_data.values())
        for key in gps_data:
            gps_data[key] += [np.nan] * (n_gps - len(gps_data[key]))

        # Create DataFrame
        df_gps = pd.DataFrame(gps_data)

        # Convert coordinate columns to numeric
        coordinate_cols = ['GPSLatitude', 'GPSLongitude', 'GPSAltitude']
        for col in coordinate_cols:
            if col in df_gps.columns:
                df_gps[col] = pd.to_numeric(df_gps[col], errors='coerce')

        # Process timestamps if available
        if 'GPSDateTime' in df_gps:
            def convert_to_ms(t):
                if pd.isna(t) or not t:
                    return np.nan
                for fmt in ['%Y:%m:%d %H:%M:%S.%f', '%Y:%m:%d %H:%M:%S', '%Y-%m-%dT%H:%M:%S.%fZ']:
                    try:
                        return datetime.strptime(t, fmt).timestamp() * 1000
                    except ValueError:
                        continue
                return np.nan

            df_gps['Timestamp_ms_absolute'] = df_gps['GPSDateTime'].apply(convert_to_ms)
            df_gps = df_gps[df_gps['Timestamp_ms_absolute'].notna()]
            if df_gps.empty:
                return pd.DataFrame()

            # Calculate relative timestamps
            t0_ms = df_gps['Timestamp_ms_absolute'].min()
            df_gps['Timestamp_ms_relative'] = (df_gps['Timestamp_ms_absolute'] - t0_ms).round(3)

        return df_gps

    except Exception:
        return pd.DataFrame()

def get_frame_rate(video_path: Union[str, Path], exiftool_path: Union[str, Path]) -> float:
    """
    Extract the video frame rate using ExifTool metadata.

    Args:
        video_path: Path to GoPro MP4 file.
        exiftool_path: Path to exiftool executable.

    Returns:
        float: Frame rate in FPS (default 29.97 if extraction fails).
    """
    try:
        video_path = Path(video_path)
        exiftool_path = Path(exiftool_path)
        cmd = [str(exiftool_path), "-s3", "-ee", "-n", "-QuickTime:VideoFrameRate", str(video_path)]
        
        proc = subprocess.run(cmd, capture_output=True, text=True, errors='ignore')
        raw_output = proc.stdout.strip()
        if proc.returncode != 0 or not raw_output:
            raise ValueError("No frame rate data")

        first_line = raw_output.splitlines()[0]
        
        # Parse frame rate (e.g., "29.97", "60000/1001")
        if ' ' in first_line or '/' in first_line:
            separator = ' ' if ' ' in first_line else '/'
            num, denom = map(float, first_line.split(separator))
            fps = num / denom
        else:
            match = re.search(r'[-+]?\d*\.?\d+', first_line)
            fps = float(match.group()) if match else None

        if fps is None or fps <= 0:
            raise ValueError("Invalid FPS value")
        
        return fps

    except Exception:
        # Fallback: Calculate FPS from duration and frame count
        try:
            cmd_duration = [str(exiftool_path), "-s3", "-ee", "-n", "-QuickTime:Duration", str(video_path)]
            proc_duration = subprocess.run(cmd_duration, capture_output=True, text=True)
            duration = float(proc_duration.stdout.strip()) if proc_duration.stdout.strip() else None
            
            cmd_frames = [str(exiftool_path), "-s3", "-ee", "-n", "-QuickTime:FrameCount", str(video_path)]
            proc_frames = subprocess.run(cmd_frames, capture_output=True, text=True)
            frames = float(proc_frames.stdout.strip()) if proc_frames.stdout.strip() else None
            
            if frames and duration > 0:
                return frames / duration
            return 239.76023976023976
        except Exception:
            return 239.76023976023976

def align_data_to_video_frames(video_path: Union[str, Path], exiftool_path: Union[str, Path], vid_stride: int = 10) -> pd.DataFrame:
    """
    Aligns accelerometer, gyroscope, and GPS data to the video frame timeline using interpolation,
    sampling every vid_strideth frame.

    Args:
        video_path: Path to GoPro MP4 file
        exiftool_path: Path to exiftool.exe
        vid_stride: Sample every vid_strideth frame (default 10)

    Returns:
        pd.DataFrame: DataFrame indexed by FrameNumber with interpolated sensor data
    """
    print("--- Extracting All Data ---")
    video_path = Path(video_path)
    exiftool_path = Path(exiftool_path)
    
    df_accel = extract_imu_data_text_parsed(video_path, exiftool_path, "GoPro:Accelerometer", sample_interval_ms=5.0)
    df_gyro = extract_imu_data_text_parsed(video_path, exiftool_path, "GoPro:Gyroscope", sample_interval_ms=5.0)
    df_gps = extract_gps_data(video_path, exiftool_path)
    fps = get_frame_rate(video_path, exiftool_path)
    
    if df_accel.empty and df_gyro.empty and df_gps.empty:
        print("No sensor data available.")
        return pd.DataFrame()
    
    if fps <= 0:
        print("Invalid frame rate. Cannot establish frame timeline.")
        return pd.DataFrame()

    cmd_duration = [str(exiftool_path), "-s3", "-ee", "-n", "-QuickTime:Duration", str(video_path)]
    proc_duration = subprocess.run(cmd_duration, capture_output=True, text=True)
    try:
        video_duration_s = float(proc_duration.stdout.strip())
        video_duration_ms = video_duration_s * 1000

    except Exception:
        video_duration_ms = max(len(df_accel) * 5.0 if not df_accel.empty else 0,
                               len(df_gyro) * 5.0 if not df_gyro.empty else 0,
                               df_gps['Timestamp_ms_relative'].max() if not df_gps.empty and 'Timestamp_ms_relative' in df_gps else 0)
        print(f"Video duration extraction failed. Using max sensor duration: {video_duration_ms:.1f} ms")

    t0_ms = float('inf')
    if not df_accel.empty:
        t0_ms = min(t0_ms, df_accel['Timestamp_ms_relative'].min())
    if not df_gyro.empty:
        t0_ms = min(t0_ms, df_gyro['Timestamp_ms_relative'].min())
    if not df_gps.empty and 'Timestamp_ms_relative' in df_gps:
        t0_ms = min(t0_ms, df_gps['Timestamp_ms_relative'].min())
    t0_ms = 0 if t0_ms == float('inf') else t0_ms

    if not df_accel.empty:
        df_accel['Timestamp_ms_relative'] = (df_accel['Timestamp_ms_relative'] - t0_ms).round(3)
    if not df_gyro.empty:
        df_gyro['Timestamp_ms_relative'] = (df_gyro['Timestamp_ms_relative'] - t0_ms).round(3)
    if not df_gps.empty and 'Timestamp_ms_relative' in df_gps:
        df_gps['Timestamp_ms_relative'] = (df_gps['Timestamp_ms_relative'] - t0_ms).round(3)

    max_duration_ms = max(len(df_accel) * 5.0 if not df_accel.empty else 0,
                          len(df_gyro) * 5.0 if not df_gyro.empty else 0,
                          df_gps['Timestamp_ms_relative'].max() if not df_gps.empty and 'Timestamp_ms_relative' in df_gps else 0)
    if max_duration_ms > video_duration_ms:
        print(f"Sensor data duration ({max_duration_ms:.1f} ms) exceeds video duration ({video_duration_ms:.1f} ms). Truncating to video duration.")
        video_duration_ms = min(video_duration_ms, max_duration_ms)

    frame_duration_ms = 1000 / fps
    total_frames = int(np.ceil(video_duration_ms / frame_duration_ms))
    strided_frames = np.arange(0, total_frames, vid_stride)
    strided_timestamps = (strided_frames * frame_duration_ms).round(3)
    
    master_df = pd.DataFrame({
        'FrameNumber': strided_frames,
        'Timestamp_ms_relative': strided_timestamps
    }).set_index('Timestamp_ms_relative')

    def merge_and_interpolate(df_source, df_target, time_col='Timestamp_ms_relative'):
        if df_source.empty:
            print("Source DataFrame is empty, skipping interpolation.")
            return df_target
        df_source = df_source[df_source[time_col].notna()].set_index(time_col).sort_index()
        numeric_cols = df_source.select_dtypes(include=[np.number]).columns
        if not numeric_cols.size:
            print("No numeric columns to interpolate.")
            return df_target
        df_source_reset = df_source[numeric_cols].reset_index()
        df_target_reset = df_target.reset_index()
        df_merged = pd.merge_asof(
            df_target_reset.sort_values('Timestamp_ms_relative'),
            df_source_reset.sort_values(time_col),
            on='Timestamp_ms_relative',
            direction='backward',
            tolerance=frame_duration_ms * vid_stride
        )
        df_merged = df_merged.set_index('Timestamp_ms_relative')
        if not df_merged[numeric_cols].empty:
            df_merged[numeric_cols] = df_merged[numeric_cols].interpolate(method='index', limit_direction='both')
        return df_merged

    df_final = master_df.copy()
    df_final = merge_and_interpolate(df_accel, df_final)
    df_final = merge_and_interpolate(df_gyro, df_final)
    if not df_gps.empty:
        df_final = merge_and_interpolate(df_gps, df_final)
    else:
        print("No GPS data available to interpolate.")
        
    df_final = df_final.reset_index().rename(columns={'Timestamp_ms_relative': 'Timestamp_ms_frame'})
    df_final.set_index('FrameNumber', inplace=True)
    
    df_final = df_final.drop(columns=['Timestamp_ms_absolute', 'GPSDateTime'], errors='ignore')
    print(f"Combined DataFrame shape: {df_final.shape}. All data aligned to {fps:.2f} FPS frame rate with stride {vid_stride}.")
    
    return df_final

def extract_and_push_video_metadata(video_path: Path, exiftool_path: str, static_tags: list, vid_stride: int, db_conn_str: str, db_schema: str, inspection_round: str) -> bool:
    """
    Per-video: Extract EXIF/GPS, serialize DataFrame to Parquet, push to DB table {schema}.video_metadata.
    """
    video_source = video_path.stem
    print(f"Processing metadata for {video_source}...")

    # Extract static metadata
    static_data = extract_static_metadata(str(video_path), exiftool_path, static_tags, inspection_round)

    # Align data to video frames
    df_video = align_data_to_video_frames(str(video_path), exiftool_path, vid_stride)

    # Serialize DataFrame to Parquet
    parquet_buffer = io.BytesIO()
    if not df_video.empty:
        table = pa.Table.from_pandas(df_video)
        pq.write_table(table, parquet_buffer)
        parquet_data = parquet_buffer.getvalue()
        gps_points_count = len(df_video)
    else:
        parquet_data = b""
        gps_points_count = 0

    # Prepare parameters
    params = {
        'video_source': video_source,
        'gps_datetime': static_data.get('gps_datetime'),
        'frame_rate': static_data.get('frame_rate'),
        'created_at': static_data.get('created_at'),
        'inspection_round': static_data.get('inspection_round'),
        'parquet_data': parquet_data,
        'gps_points_count': gps_points_count,
        'created_timestamp': datetime.now()
    }

    # Build schema-qualified table name
    table_name = f"{db_schema}.video_metadata" if db_schema else "video_metadata"

    # Push to DB with retry
    max_retries = 3
    success = False
    for attempt in range(max_retries):
        try:
            engine = create_engine(db_conn_str)
            with engine.connect() as conn:
                result = conn.execute(text(f"""
                    INSERT INTO {table_name} 
                    (video_source, gps_datetime, frame_rate, created_at, inspection_round, parquet_data, gps_points_count, created_timestamp)
                    VALUES (:video_source, :gps_datetime, :frame_rate, :created_at, :inspection_round, :parquet_data, :gps_points_count, :created_timestamp)
                    ON CONFLICT (video_source) DO UPDATE SET 
                        gps_datetime = EXCLUDED.gps_datetime,
                        frame_rate = EXCLUDED.frame_rate, 
                        created_at = EXCLUDED.created_at, 
                        inspection_round = EXCLUDED.inspection_round, 
                        parquet_data = EXCLUDED.parquet_data, 
                        gps_points_count = EXCLUDED.gps_points_count, 
                        created_timestamp = EXCLUDED.created_timestamp
                """), params)
                conn.commit()
            print(f"Pushed metadata for {video_source} (FPS: {params['frame_rate']}, {params['gps_points_count']} GPS points, round: {params['inspection_round']}) to {table_name}.")
            success = True
            break
        except Exception as e:
            print(f"DB push attempt {attempt+1} failed for {video_source}: {e}")
            if attempt == max_retries - 1:
                success = False
        finally:
            engine.dispose()

    # Optional verification
    if success:
        try:
            verify_engine = create_engine(db_conn_str)
            with verify_engine.connect() as vconn:
                verify = vconn.execute(text(f"""
                    SELECT frame_rate, created_at, inspection_round, gps_points_count 
                    FROM {table_name} 
                    WHERE video_source = :vs
                """), {'vs': video_source}).fetchone()
                print(f"DB verify for {video_source}: FPS={verify[0] if verify else 'MISSING'}, "
                      f"Created={verify[1] if verify else 'MISSING'}, "
                      f"Round={verify[2] if verify else 'MISSING'}, "
                      f"GPS Points={verify[3] if verify else 'MISSING'}")
        except Exception as ve:
            print(f"Verify failed for {video_source} (non-fatal): {ve}")
        finally:
            verify_engine.dispose()

    return success

# DB pulls Here:
def extract_fps_from_db(db_conn_str: str, db_schema: str, video_source: str) -> Optional[float]:
    """
    Retrieve FPS (frame_rate) from DB for a given video_source.
    
    Args:
        db_conn_str: Database connection string
        db_schema: Schema name (e.g. 'public', 'wip_current')
        video_source: Video stem (e.g., 'GX010023')
    
    Returns:
        FPS as float, or None if not found or error
    """
    try:
        engine = create_engine(db_conn_str)
        with engine.connect() as conn:
            table = f"{db_schema}.video_metadata" if db_schema else "video_metadata"
            result = conn.execute(
                text(f"SELECT frame_rate FROM {table} WHERE video_source = :video_source"),
                {"video_source": video_source}
            )
            row = result.fetchone()
            return row[0] if row else None
    except Exception as e:
        print(f"Error fetching FPS for {video_source}: {e}")
        return None
    finally:
        engine.dispose()

def extract_start_timestamp_from_db(db_conn_str: str, db_schema: str, video_source: str) -> Optional[datetime]:
    """
    Retrieve start timestamp (gps_datetime) from DB for a given video_source.
    
    Args:
        db_conn_str: Database connection string
        db_schema: Schema name (e.g. 'public', 'wip_current')
        video_source: Video stem (e.g., 'GX010023')
    
    Returns:
        Start timestamp as datetime, or None if not found or error
    """
    try:
        engine = create_engine(db_conn_str)
        with engine.connect() as conn:
            table = f"{db_schema}.video_metadata" if db_schema else "video_metadata"
            result = conn.execute(
                text(f"SELECT gps_datetime FROM {table} WHERE video_source = :video_source"),
                {"video_source": video_source}
            )
            row = result.fetchone()
            return row[0] if row else None
    except Exception as e:
        print(f"Error fetching start timestamp for {video_source}: {e}")
        return None
    finally:
        engine.dispose()

def get_video_gps_df(db_conn_str: str, db_schema: str, video_source: str, ) -> pd.DataFrame:
    """
    Retrieve GPS data as DataFrame from DB parquet_data for a given video_source.
    
    Args:
        db_conn_str: Database connection string
        db_schema: Schema name (e.g. 'public', 'wip_current')
        video_source: Video stem (e.g., 'GX010023')
    
    Returns:
        DataFrame with GPS points, or empty DataFrame if not found or error
    """
    try:
        engine = create_engine(db_conn_str)
        with engine.connect() as conn:
            table = f"{db_schema}.video_metadata" if db_schema else "video_metadata"
            result = conn.execute(
                text(f"SELECT parquet_data FROM {table} WHERE video_source = :video_source"),
                {"video_source": video_source}
            )
            row = result.fetchone()
            if not row:
                print(f"No parquet_data found for {video_source}")
                return pd.DataFrame()

            parquet_data = row[0]
            if not parquet_data:
                print(f"Empty parquet_data for {video_source}")
                return pd.DataFrame()

            parquet_buffer = io.BytesIO(parquet_data)
            table = pq.read_table(parquet_buffer)
            df = table.to_pandas()

            if df.empty:
                print(f"No GPS data in parquet for {video_source}")
                return pd.DataFrame()
            
            return df

    except Exception as e:
        print(f"Error fetching GPS DF for {video_source}: {e}")
        return pd.DataFrame()
    finally:
        engine.dispose()
    