#!/usr/bin/env python3
"""
Single-Picture Drone Human Detection & Geotagging Script.

Takes ONE picture (from camera or --image), reads live attitude, altitude,
and drone GPS from Cube Orange via MAVLink, detects humans with YOLO11n,
geotags each detection, prints "no human" if none are found, and saves
the record (with telemetry timestamps) as a JSON file in output/.
"""

import argparse
import json
import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import cv2

from cube_orange_mavlink import CubeOrangeMavlinkReader, TelemetryState
from raycast_geotag import CameraModel, RayCastEngine
from yolo11n_detector import Yolo11nPersonDetector


def capture_single_frame(camera: str, width: int, height: int, exposure_us: int) -> Any:
    src = int(camera) if camera.isdigit() else camera
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open camera/source: {camera}")
    try:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if exposure_us > 0:
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
            cap.set(cv2.CAP_PROP_EXPOSURE, exposure_us)

        # Discard a few warmup frames so camera buffer has a fresh image
        frame = None
        for _ in range(5):
            ok, f = cap.read()
            if ok:
                frame = f
            time.sleep(0.03)
        if frame is None:
            raise RuntimeError(f"Failed to capture a frame from: {camera}")
        return frame
    finally:
        cap.release()


def wait_for_valid_telemetry(mav: CubeOrangeMavlinkReader, timeout_s: float = 15.0) -> TelemetryState:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        telem = mav.get_state()
        if telem.has_gps and telem.has_attitude:
            return telem
        time.sleep(0.1)
    raise TimeoutError("Timed out waiting for Cube Orange GPS and ATTITUDE telemetry.")


def iso_utc(ts: float) -> Optional[str]:
    if ts <= 0.0:
        return None
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-Picture YOLO11n + Cube Orange Geotagging")
    parser.add_argument("--image", default=None, help="Optional path to a single image file instead of live camera")
    parser.add_argument("--camera", default="0", help="Camera index or stream (used if --image is not set)")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--exposure-us", type=int, default=2000)
    parser.add_argument("--ncnn-dir", default="models/yolo11n_ncnn_model")
    parser.add_argument("--onnx-path", default="models/yolo11n_640.onnx")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.15)
    parser.add_argument("--nms", type=float, default=0.45)
    parser.add_argument("--tiled", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--mavlink", default="udpin:127.0.0.1:14552", help="Cube Orange MAVLink connection")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--hfov", type=float, default=94.4)
    parser.add_argument("--calib", default=None, help="Optional camera_calibration.yaml")
    parser.add_argument("--mount-pitch", type=float, default=-30.0)
    parser.add_argument("--mount-roll", type=float, default=0.0)
    parser.add_argument("--mount-yaw", type=float, default=0.0)
    parser.add_argument("--output-dir", default="output", help="Folder to store JSON records")
    args = parser.parse_args()

    detector = Yolo11nPersonDetector(
        ncnn_dir=args.ncnn_dir,
        onnx_path=args.onnx_path,
        imgsz=args.imgsz,
        confidence_threshold=args.conf,
        nms_threshold=args.nms,
        tiled=args.tiled,
    )

    mav = CubeOrangeMavlinkReader(args.mavlink, baud=args.baud)
    if not mav.start(timeout=30.0):
        raise RuntimeError("No heartbeat received from Cube Orange.")

    try:
        telem = wait_for_valid_telemetry(mav, timeout_s=15.0)
        capture_ts = time.time()

        if args.image:
            frame = cv2.imread(args.image)
            if frame is None:
                raise RuntimeError(f"Could not read image: {args.image}")
        else:
            frame = capture_single_frame(args.camera, args.width, args.height, args.exposure_us)

        # Refresh telemetry snapshot right at capture time
        telem = mav.get_state()
    finally:
        mav.stop()

    img_h, img_w = frame.shape[:2]
    camera_model = CameraModel(img_w, img_h, hfov_deg=args.hfov, calib_yaml=args.calib)
    raycast = RayCastEngine(
        camera=camera_model,
        mount_pitch_deg=args.mount_pitch,
        mount_roll_deg=args.mount_roll,
        mount_yaw_deg=args.mount_yaw,
        max_usable_range_m=75.0,
    )

    detections = detector.detect(frame)
    results: List[Dict[str, Any]] = []

    if not detections:
        print(f"no human (max person conf={detector.last_max_score:.3f}, threshold={args.conf})")
    else:
        for idx, det in enumerate(detections, start=1):
            u, v = det.anchor(mode="auto", mount_pitch_deg=args.mount_pitch)
            coords = raycast.project_pixel(u, v, telem)
            geotag = (
                {"lat_deg": round(coords[0], 7), "lon_deg": round(coords[1], 7)}
                if coords is not None
                else None
            )
            results.append(
                {
                    "human_index": idx,
                    "confidence": round(det.confidence, 4),
                    "bbox_xyxy": [
                        round(det.xmin, 2),
                        round(det.ymin, 2),
                        round(det.xmax, 2),
                        round(det.ymax, 2),
                    ],
                    "anchor_px": [round(u, 2), round(v, 2)],
                    "geotag": geotag,
                }
            )
            if geotag is not None:
                print(
                    f"[HUMAN #{idx}] conf={det.confidence:.2f} -> "
                    f"lat={geotag['lat_deg']:.7f}, lon={geotag['lon_deg']:.7f}"
                )
            else:
                print(f"[HUMAN #{idx}] conf={det.confidence:.2f} -> geotag gated/out-of-range")

    os.makedirs(args.output_dir, exist_ok=True)
    file_stamp = datetime.fromtimestamp(capture_ts, tz=timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    out_path = os.path.join(args.output_dir, f"geotag_{file_stamp}.json")

    record = {
        "capture_timestamp": capture_ts,
        "capture_timestamp_utc": iso_utc(capture_ts),
        "human_detected": len(detections) > 0,
        "human_count": len(detections),
        "drone_telemetry": {
            "present_location": {
                "lat_deg": round(telem.lat_deg, 7),
                "lon_deg": round(telem.lon_deg, 7),
            },
            "altitude_agl_m": round(telem.altitude_agl, 3),
            "attitude": {
                "roll_deg": round(telem.roll_deg, 3),
                "pitch_deg": round(telem.pitch_deg, 3),
                "yaw_deg": round(telem.yaw_deg, 3),
            },
            "timestamps": {
                "gps_and_altitude_unix": telem.gps_timestamp,
                "gps_and_altitude_utc": iso_utc(telem.gps_timestamp),
                "attitude_unix": telem.attitude_timestamp,
                "attitude_utc": iso_utc(telem.attitude_timestamp),
                "last_telemetry_unix": telem.last_update,
                "last_telemetry_utc": iso_utc(telem.last_update),
            },
        },
        "detections": results,
    }

    with open(out_path, "w") as f:
        json.dump(record, f, indent=2)
    print(f"[INFO] Saved record to {out_path}")


if __name__ == "__main__":
    main()
