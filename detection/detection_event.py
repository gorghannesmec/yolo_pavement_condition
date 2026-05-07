import gc
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional,Tuple
import pandas as pd
from dataclasses import dataclass
from typing import Optional
import cv2
import numpy as np
import math
import video.video_metadata as vmeta

@dataclass
class DetectionEvent:
    video_source: str
    frame_number: int
    track_id: int
    defect_class_id: int
    class_name: str
    confidence_detect: float
    frame_x_min: int
    frame_y_min: int
    frame_x_max: int
    frame_y_max: int
    degree_classification: str = "NotRated"

    # After GPS data.
    timestamp: Optional[float] = None
    gps_latitude: Optional[float] = None            
    gps_longitude: Optional[float] = None
    gps_altitude_m: Optional[float] = None
    gps_accel_x: Optional[float] = None             #Need to check DB placement
    gps_accel_y: Optional[float] = None
    gps_accel_z: Optional[float] = None
    gps_gyro_x: Optional[float] = None
    gps_gyro_y: Optional[float] = None
    gps_gyro_z: Optional[float] = None
    world_x_len: Optional[float] = None
    world_y_len: Optional[float] = None
    area_world: Optional[float] = None

    @property
    def bbox(self) -> Tuple[int, int, int, int]:
        return self.x1, self.y1, self.x2, self.y2
    
    def assign_gps_metadata(self, gps_df) -> None:
        """
        Assign GPS metadata to this Event instance from a GPS DataFrame for its frame.
        Args:
            gps_df: DataFrame containing GPS metadata.
        """
        time, lat, lon, alt, accel_x, accel_y, accel_z, gyro_x, gyro_y, gyro_z = vmeta.get_frame_gps(gps_df, self.frame_number)
        self.timestamp = time
        self.gps_lat = lat
        self.gps_lon = lon
        self.gps_alt_m = alt
        self.gps_accel_x = accel_x
        self.gps_accel_y = accel_y
        self.gps_accel_z = accel_z
        self.gps_gyro_x = gyro_x
        self.gps_gyro_y = gyro_y
        self.gps_gyro_z = gyro_z

    def calculate_real_world_size(self, camera_height: float, camera_matrix: np.ndarray, dist_coeffs: np.ndarray) -> tuple:
        """
        Calculate real-world size (width, height in meters) of a defect.
        
        Args:
            camera_height: Camera height above road (meters, e.g., 1.0)
            camera_matrix: 3x3 camera matrix (focal length, principal point)
            dist_coeffs: Distortion coefficients (e.g., [-0.2583, 0.077, 0, 0, 0])
        
        Returns:
            Tuple (width_meters, height_meters) of defect
        """
        # Undistort bounding box
        points = np.array([[self.x1, self.y1], [self.x2, self.y2]], dtype=np.float32).reshape(-1, 1, 2)
        undistorted = cv2.undistortPoints(points, camera_matrix, dist_coeffs, P=camera_matrix).reshape(-1, 2)
        x1, y1 = undistorted[0]
        x2, y2 = undistorted[1]

        # Extract intrinsics
        focal_length = (camera_matrix[0, 0] + camera_matrix[1, 1]) / 2
        principal_point_y = camera_matrix[1, 2]

        # Estimate pitch (use gps_gyro_y or default 30°)
        pitch = math.radians(self.gps_gyro_y) if self.gps_gyro_y is not None else math.radians(30)

        # Calculate distance to defect (flat road assumption)
        y_avg = (y1 + y2) / 2
        distance = camera_height * focal_length / (y_avg - principal_point_y) / math.cos(pitch)

        # Calculate real-world size
        pixel_width = abs(x2 - x1)
        pixel_height = abs(y2 - y1)
        width_meters = pixel_width * distance / focal_length
        height_meters = pixel_height * distance / focal_length

        self.real_width = width_meters
        self.real_height = height_meters