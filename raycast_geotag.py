"""
Camera Intrinsics, 3D Coordinate Transforms, Ground Raycasting & WGS84 Projection.
"""

import math
import os
from typing import Optional, Tuple

import cv2
import numpy as np
import yaml

from cube_orange_mavlink import TelemetryState


class CameraModel:
    def __init__(
        self,
        width: int,
        height: int,
        hfov_deg: float = 56.8,
        calib_yaml: Optional[str] = None,
    ):
        self.width = width
        self.height = height
        self.D: Optional[np.ndarray] = None

        if calib_yaml and os.path.exists(calib_yaml):
            with open(calib_yaml, "r") as f:
                data = yaml.safe_load(f)
            self.K = np.array(data["camera_matrix"], dtype=np.float64).reshape(3, 3)
            self.D = np.array(data["dist_coeff"], dtype=np.float64).ravel()
        else:
            hfov_rad = math.radians(hfov_deg)
            fx = (width * 0.5) / math.tan(hfov_rad * 0.5)
            self.K = np.array(
                [[fx, 0.0, width * 0.5], [0.0, fx, height * 0.5], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )

    def pixel_to_ray(self, u: float, v: float) -> np.ndarray:
        if self.D is not None and np.any(self.D != 0):
            pts = np.array([[[u, v]]], dtype=np.float64)
            undist = cv2.undistortPoints(pts, self.K, self.D)
            x, y = float(undist[0, 0, 0]), float(undist[0, 0, 1])
        else:
            x = (u - self.K[0, 2]) / self.K[0, 0]
            y = (v - self.K[1, 2]) / self.K[1, 1]

        ray = np.array([x, y, 1.0], dtype=np.float64)
        return ray / np.linalg.norm(ray)


def _rot_x(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def camera_to_body_matrix(
    mount_pitch_deg: float, mount_roll_deg: float = 0.0, mount_yaw_deg: float = 0.0
) -> np.ndarray:
    # Camera (X right, Y down, Z forward) -> Body FRD (X forward, Y right, Z down)
    r_base = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    r_mount = (
        _rot_z(math.radians(mount_yaw_deg))
        @ _rot_y(math.radians(mount_pitch_deg))
        @ _rot_x(math.radians(mount_roll_deg))
    )
    return r_mount @ r_base


def body_to_ned_matrix(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    # Standard aeronautical sequence: Yaw (Z) -> Pitch (Y) -> Roll (X)
    return (
        _rot_z(math.radians(yaw_deg))
        @ _rot_y(math.radians(pitch_deg))
        @ _rot_x(math.radians(roll_deg))
    )


def metric_offsets_to_latlon(
    lat_deg: float, lon_deg: float, north_m: float, east_m: float
) -> Tuple[float, float]:
    earth_radius_m = 6371000.0
    lat_rad = math.radians(lat_deg)
    dlat = north_m / earth_radius_m
    dlon = east_m / (earth_radius_m * math.cos(lat_rad))
    return lat_deg + math.degrees(dlat), lon_deg + math.degrees(dlon)


class RayCastEngine:
    def __init__(
        self,
        camera: CameraModel,
        mount_pitch_deg: float = -30.0,
        mount_roll_deg: float = 0.0,
        mount_yaw_deg: float = 0.0,
        max_usable_range_m: float = 75.0,
        min_grazing_angle_deg: Optional[float] = None,
    ):
        self.camera = camera
        self.r_cam_to_body = camera_to_body_matrix(mount_pitch_deg, mount_roll_deg, mount_yaw_deg)
        self.max_usable_range_m = max_usable_range_m

        if min_grazing_angle_deg is not None:
            self.min_grazing_angle_deg = min_grazing_angle_deg
        elif mount_pitch_deg <= -75.0:
            self.min_grazing_angle_deg = 45.0
        elif mount_pitch_deg <= -45.0:
            self.min_grazing_angle_deg = 30.0
        else:
            self.min_grazing_angle_deg = 25.0

    def project_pixel_with_details(
        self, u: float, v: float, telem: TelemetryState
    ) -> Tuple[Optional[Tuple[float, float]], Optional[float]]:
        if not (telem.has_gps and telem.has_attitude) or telem.altitude_agl <= 0.5:
            return None, None

        ray_c = self.camera.pixel_to_ray(u, v)
        r_b2n = body_to_ned_matrix(telem.yaw_deg, telem.pitch_deg, telem.roll_deg)
        ray_ned = r_b2n @ (self.r_cam_to_body @ ray_c)

        if ray_ned[2] <= 1e-6:
            return None, None

        grazing_deg = math.degrees(math.asin(min(1.0, float(ray_ned[2] / np.linalg.norm(ray_ned)))))
        if grazing_deg < self.min_grazing_angle_deg:
            return None, grazing_deg

        t = telem.altitude_agl / float(ray_ned[2])
        north_m = t * float(ray_ned[0])
        east_m = t * float(ray_ned[1])

        if math.hypot(north_m, east_m) > self.max_usable_range_m:
            return None, grazing_deg

        return metric_offsets_to_latlon(telem.lat_deg, telem.lon_deg, north_m, east_m), grazing_deg

    def project_pixel(self, u: float, v: float, telem: TelemetryState) -> Optional[Tuple[float, float]]:
        coords, _ = self.project_pixel_with_details(u, v, telem)
        return coords
