#!/usr/bin/env python3
"""
Single-Image YOLO11n Detection + Geotagging Script.

Modules used:
- yolo11n_detector.py: YOLO11n person detection (NCNN primary, ONNX fallback)
- cube_orange_mavlink.py: Cube Orange attitude, altitude, and present drone GPS
- raycast_geotag.py: Camera intrinsics, 3D raycast, and WGS84 projection

Behavior:
- Prints all runtime parameters (marking default values with "(default)").
- Captures one image (from IMX219/CSI via picamera2 or OpenCV --camera, or --image).
- Detects humans with YOLO11n.
- If no human is detected: prints "no human".
- If humans are detected:
  - Draws bounding boxes on the image and saves it to output/.
  - Prints predicted geo coordinates, attitude used, altitude, and present drone GPS.
  - Saves a JSON record in output/ with telemetry timestamps.
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import cv2
import yaml

from cube_orange_mavlink import CubeOrangeMavlinkReader, TelemetryState
from raycast_geotag import (
    CameraModel,
    RayCastEngine,
    load_calibration_yaml,
    undistort_and_center_crop,
)
from yolo11n_detector import Yolo11nPersonDetector

try:
    from libcamera import Transform
    from picamera2 import Picamera2
    HAS_PICAMERA2 = True
except ImportError:
    Transform = None  # type: ignore[assignment]
    HAS_PICAMERA2 = False


def capture_single_frame(
    camera: str, width: int, height: int, exposure_us: int, vflip: bool = False
) -> tuple[Any, Optional[int]]:
    # Use native 2x2 binned sensor mode directly (no ScalerCrop)
    if HAS_PICAMERA2 and camera == "0":
        picam2 = Picamera2()
        kwargs: Dict[str, Any] = {
            "main": {"size": (width, height), "format": "BGR888"},
        }
        sensor_modes = getattr(picam2, "sensor_modes", None) or []
        if any(m.get("size") == (width, height) for m in sensor_modes):
            kwargs["sensor"] = {"output_size": (width, height)}
        if vflip and Transform is not None:
            kwargs["transform"] = Transform(vflip=1)
        config = picam2.create_still_configuration(**kwargs)
        picam2.configure(config)
        picam2.start()
        try:
            controls: Dict[str, Any] = {}
            if exposure_us > 0:
                controls["AeEnable"] = False
                controls["ExposureTime"] = exposure_us
            else:
                controls["AeEnable"] = True
            picam2.set_controls(controls)
            time.sleep(0.5 if exposure_us == 0 else 0.3)

            req = picam2.capture_request()
            try:
                frame = req.make_array("main")
                meta = req.get_metadata() or {}
                actual_exposure_us = meta.get("ExposureTime")
            finally:
                req.release()

            # Picamera2 BGR888 delivers RGB byte order; reverse to OpenCV BGR
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

            if vflip and Transform is None:
                frame = cv2.flip(frame, 0)
            return frame, int(actual_exposure_us) if actual_exposure_us else None
        finally:
            picam2.stop()
            picam2.close()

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
        else:
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 3)

        frame = None
        for _ in range(5):
            ok, f = cap.read()
            if ok:
                frame = f
            time.sleep(0.03)
        if frame is None:
            raise RuntimeError(f"Failed to capture a frame from: {camera}")
        if vflip:
            frame = cv2.flip(frame, 0)
        cap_exp = cap.get(cv2.CAP_PROP_EXPOSURE)
        actual_exposure_us = int(cap_exp) if cap_exp and cap_exp > 0 else None
        return frame, actual_exposure_us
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


CALIB_CROP_WIDTH = 1920
CALIB_CROP_HEIGHT = 1080
CALIB_CROP_HFOV_DEG = 54.95
CALIB_CROP_VFOV_DEG = 32.61
KNOWN_CALIB_FILES = (
    "camera_calibration.yaml",
    "camera_calibration_fisheye.yaml",
    "camera_calibration_pinhole.yaml",
)


def resolve_calib_path(calib_arg: str) -> str:
    if os.path.isfile(calib_arg):
        return os.path.abspath(calib_arg)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(script_dir)
    for base in (os.getcwd(), script_dir, parent_dir):
        candidate = os.path.join(base, calib_arg)
        if os.path.isfile(candidate):
            return os.path.abspath(candidate)
    raise FileNotFoundError(f"Calibration file not found: {calib_arg}")


def discover_calib_files() -> List[str]:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(script_dir)
    search_dirs = [os.getcwd(), script_dir, parent_dir]
    found: List[str] = []
    seen = set()

    for name in KNOWN_CALIB_FILES:
        for d in search_dirs:
            path = os.path.abspath(os.path.join(d, name))
            if os.path.isfile(path) and path not in seen:
                found.append(path)
                seen.add(path)
                break

    for d in search_dirs:
        if not os.path.isdir(d):
            continue
        for fname in sorted(os.listdir(d)):
            if fname.endswith((".yaml", ".yml")) and "calib" in fname.lower():
                path = os.path.abspath(os.path.join(d, fname))
                if os.path.isfile(path) and path not in seen:
                    found.append(path)
                    seen.add(path)
    return found


def select_calib_interactively() -> Optional[str]:
    candidates = discover_calib_files()
    if not candidates:
        return None

    print("\nAvailable calibration YAML files:")
    for idx, path in enumerate(candidates, start=1):
        name = os.path.basename(path)
        try:
            meta = load_calibration_yaml(path)
            w, h = meta.get("image_width"), meta.get("image_height")
            mtype = meta.get("model_type", "pinhole")
            if w == 3280 and h == 2464:
                desc = f"{mtype}, capture 3280x2464 -> undistort -> crop 1920x1080 (HFOV={CALIB_CROP_HFOV_DEG}, VFOV={CALIB_CROP_VFOV_DEG})"
            else:
                desc = f"{mtype}, default capture ({w}x{h})"
        except Exception:
            desc = path
        print(f"  {idx}. {name} [{desc}]")
    print("  0. None (use default config hfov without calibration YAML)")

    while True:
        choice = input(f"Choose calibration file [0-{len(candidates)}] or enter path: ").strip()
        if choice == "" or choice == "0":
            return None
        if choice.isdigit():
            idx = int(choice)
            if 1 <= idx <= len(candidates):
                return candidates[idx - 1]
            print(f"Invalid selection: {choice}")
            continue
        try:
            return resolve_calib_path(choice)
        except FileNotFoundError as exc:
            print(exc)


def iso_utc(ts: float) -> Optional[str]:
    if ts <= 0.0:
        return None
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()


def load_config_defaults(config_path: str) -> Dict[str, Any]:
    if not config_path or not os.path.exists(config_path):
        return {}
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f) or {}
    cam = cfg.get("camera", {})
    mnt = cfg.get("mount", {})
    rc = cfg.get("raycast", {})
    yolo = cfg.get("yolo", {})
    mav = cfg.get("mavlink", {})
    mapping = {
        "camera": cam.get("source"),
        "width": cam.get("width"),
        "height": cam.get("height"),
        "vflip": cam.get("vflip"),
        "exposure_us": cam.get("exposure_us"),
        "hfov": cam.get("hfov"),
        "calib": cam.get("calib"),
        "mount_pitch": mnt.get("pitch_deg"),
        "mount_roll": mnt.get("roll_deg"),
        "mount_yaw": mnt.get("yaw_deg"),
        "min_grazing": rc.get("min_grazing_angle_deg"),
        "max_range": rc.get("max_usable_range_m"),
        "ncnn_dir": yolo.get("ncnn_dir"),
        "onnx_path": yolo.get("onnx_path"),
        "imgsz": yolo.get("imgsz"),
        "conf": yolo.get("conf"),
        "nms": yolo.get("nms"),
        "tiled": yolo.get("tiled"),
        "mavlink": mav.get("connection"),
        "baud": mav.get("baud"),
        "output_dir": cfg.get("output_dir"),
    }
    return {k: v for k, v in mapping.items() if v is not None or k in ("calib", "min_grazing")}


def main() -> None:
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", default="config.yaml", help="Path to YAML config file")
    pre_args, _ = pre_parser.parse_known_args()
    cfg_defaults = load_config_defaults(pre_args.config)

    parser = argparse.ArgumentParser(description="Single-Image YOLO11n Detection & Geotagging")
    parser.add_argument("--config", default="config.yaml", help="Path to YAML config file")
    parser.add_argument("--image", default=None, help="Optional image file path instead of live camera")
    parser.add_argument("--camera", default="0", help="Camera index or stream (used if --image is not set)")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--exposure-us", type=int, default=0, help="Shutter exposure in us (0 = auto)")
    parser.add_argument("--vflip", action=argparse.BooleanOptionalAction, default=False, help="Vertically flip IMX219 camera image")
    parser.add_argument("--ncnn-dir", default="models/yolo11n_ncnn_model")
    parser.add_argument("--onnx-path", default="models/yolo11n_640.onnx")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.15)
    parser.add_argument("--nms", type=float, default=0.45)
    parser.add_argument("--tiled", action=argparse.BooleanOptionalAction, default=True, help="Run overlapping 640x640 tiles in addition to full-frame pass")
    parser.add_argument("--mavlink", default="udpin:127.0.0.1:14552", help="Cube Orange MAVLink connection")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--hfov", type=float, default=94.4, help="HFOV deg (94.4 for 2x2 binned 1280x720 mode of IMX219 120 DFOV)")
    parser.add_argument("--calib", default=None, help="Optional camera_calibration.yaml (recommended for IMX219 fisheye)")
    parser.add_argument("--mount-pitch", type=float, default=-30.0)
    parser.add_argument("--mount-roll", type=float, default=0.0)
    parser.add_argument("--mount-yaw", type=float, default=0.0)
    parser.add_argument("--min-grazing", type=float, default=None, help="Minimum grazing angle in degrees")
    parser.add_argument("--max-range", type=float, default=75.0, help="Maximum usable ground range in meters")
    parser.add_argument("--output-dir", default="output", help="Folder to store annotated image and JSON")
    base_defaults = {a.dest: a.default for a in parser._actions if a.dest != "help"}
    if cfg_defaults:
        parser.set_defaults(**cfg_defaults)
    args = parser.parse_args()

    def fmt_val(key: str, val: Any) -> str:
        return f"{val} (default)" if val == base_defaults.get(key) else f"{val}"

    if args.calib and args.calib.lower() == "select":
        calib_path = select_calib_interactively()
    elif args.calib:
        calib_path = resolve_calib_path(args.calib)
    elif sys.stdin.isatty():
        calib_path = select_calib_interactively()
    else:
        calib_path = None

    calib_data: Optional[Dict[str, Any]] = None
    use_undistort_crop = False
    capture_width = args.width
    capture_height = args.height
    effective_hfov = args.hfov
    effective_vfov: Optional[float] = None

    if calib_path is not None:
        calib_data = load_calibration_yaml(calib_path)
        calib_w = calib_data.get("image_width")
        calib_h = calib_data.get("image_height")
        if calib_w == 3280 and calib_h == 2464:
            use_undistort_crop = True
            capture_width = calib_w
            capture_height = calib_h
            effective_hfov = CALIB_CROP_HFOV_DEG
            effective_vfov = CALIB_CROP_VFOV_DEG
            print(
                f"[CALIB] {os.path.basename(calib_path)} ({calib_data['model_type']}): "
                f"capture {capture_width}x{capture_height} -> undistort -> crop "
                f"{CALIB_CROP_WIDTH}x{CALIB_CROP_HEIGHT} (HFOV={effective_hfov}, VFOV={effective_vfov})"
            )
        else:
            print(
                f"[CALIB] {os.path.basename(calib_path)}: "
                f"default capture {capture_width}x{capture_height} with calibration YAML"
            )
    else:
        print(
            f"[CALIB] None: default capture {capture_width}x{capture_height} with HFOV={effective_hfov}"
        )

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
        wait_for_valid_telemetry(mav, timeout_s=15.0)
        capture_ts = time.time()

        actual_exposure_us: Optional[int] = None
        if args.image:
            frame = cv2.imread(args.image)
            if frame is None:
                raise RuntimeError(f"Could not read image: {args.image}")
        else:
            frame, actual_exposure_us = capture_single_frame(
                args.camera, capture_width, capture_height, args.exposure_us, vflip=args.vflip
            )

        if actual_exposure_us and actual_exposure_us > 0:
            shutter_denom = round(1_000_000 / actual_exposure_us)
            print(f"[CAMERA] Shutter speed: {actual_exposure_us} us (~1/{shutter_denom} s)")
        elif not args.image:
            print("[CAMERA] Shutter speed: auto (not reported by backend)")

        telem = mav.get_state()
    finally:
        mav.stop()

    if use_undistort_crop and calib_data is not None:
        raw_h, raw_w = frame.shape[:2]
        if (raw_w, raw_h) != (capture_width, capture_height):
            raise RuntimeError(
                f"Expected {capture_width}x{capture_height} frame for {os.path.basename(calib_path)}, "
                f"got {raw_w}x{raw_h}."
            )
        frame = undistort_and_center_crop(
            frame, calib_data, crop_width=CALIB_CROP_WIDTH, crop_height=CALIB_CROP_HEIGHT
        )

    img_h, img_w = frame.shape[:2]
    camera_model = CameraModel(
        img_w,
        img_h,
        hfov_deg=effective_hfov,
        calib_yaml=None if use_undistort_crop else calib_path,
        vfov_deg=effective_vfov,
    )
    raycast = RayCastEngine(
        camera=camera_model,
        mount_pitch_deg=args.mount_pitch,
        mount_roll_deg=args.mount_roll,
        mount_yaw_deg=args.mount_yaw,
        max_usable_range_m=args.max_range,
        min_grazing_angle_deg=args.min_grazing,
    )

    detections = detector.detect(frame)
    os.makedirs(args.output_dir, exist_ok=True)
    file_stamp = datetime.fromtimestamp(capture_ts, tz=timezone.utc).strftime("%Y%m%d_%H%M%S_%f")

    results: List[Dict[str, Any]] = []
    annotated_path: Optional[str] = None

    print(
        f"[DRONE TELEMETRY] Present GPS=({telem.lat_deg:.7f}, {telem.lon_deg:.7f}) | "
        f"Altitude={telem.altitude_agl:.2f}m | "
        f"Attitude=(roll={telem.roll_deg:+.2f} deg, pitch={telem.pitch_deg:+.2f} deg, yaw={telem.yaw_deg:+.2f} deg)"
    )

    if not detections:
        print(f"no human (max person conf={detector.last_max_score:.3f}, threshold={args.conf})")
    else:
        annotated = frame.copy()

        for idx, det in enumerate(detections, start=1):
            u, v = det.anchor(mode="auto", mount_pitch_deg=args.mount_pitch)
            coords, grazing_deg = raycast.project_pixel_with_details(u, v, telem)
            geotag = (
                {"lat_deg": round(coords[0], 7), "lon_deg": round(coords[1], 7)}
                if coords is not None
                else None
            )

            x1, y1, x2, y2 = int(round(det.xmin)), int(round(det.ymin)), int(round(det.xmax)), int(round(det.ymax))
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.circle(annotated, (int(round(u)), int(round(v))), 5, (0, 0, 255), -1)

            grazing_str = f"{grazing_deg:.2f} deg" if grazing_deg is not None else "N/A (above horizon/no telemetry)"
            min_grazing_str = fmt_val("min_grazing", raycast.min_grazing_angle_deg)
            if geotag is not None:
                label = f"Human #{idx} ({det.confidence:.2f}) {geotag['lat_deg']:.6f},{geotag['lon_deg']:.6f}"
                print(
                    f"[PREDICTED GEO #{idx}] lat={geotag['lat_deg']:.7f}, lon={geotag['lon_deg']:.7f} | "
                    f"grazing_angle={grazing_str} (min={min_grazing_str}) | conf={det.confidence:.2f}"
                )
            else:
                label = f"Human #{idx} ({det.confidence:.2f}) [gated]"
                print(
                    f"[PREDICTED GEO #{idx}] gated/out-of-range | "
                    f"grazing_angle={grazing_str} (min={min_grazing_str}) | conf={det.confidence:.2f}"
                )

            cv2.putText(
                annotated,
                label,
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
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
                    "grazing_angle_deg": round(grazing_deg, 3) if grazing_deg is not None else None,
                    "geotag": geotag,
                }
            )

        annotated_path = os.path.join(args.output_dir, f"geotag_{file_stamp}.jpg")
        cv2.imwrite(annotated_path, annotated)
        print(f"[INFO] Saved annotated image to {annotated_path}")

    json_path = os.path.join(args.output_dir, f"geotag_{file_stamp}.json")
    record = {
        "capture_timestamp": capture_ts,
        "capture_timestamp_utc": iso_utc(capture_ts),
        "calibration_file": calib_path,
        "image_size": [img_w, img_h],
        "undistort_and_crop": use_undistort_crop,
        "shutter_speed_us": actual_exposure_us,
        "annotated_image": annotated_path,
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

    with open(json_path, "w") as f:
        json.dump(record, f, indent=2)
    print(f"[INFO] Saved JSON record to {json_path}")
    print("[JSON RECORD]")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
