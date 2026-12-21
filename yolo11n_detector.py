"""
YOLO11n Person Detection Model (NCNN primary, ONNX Runtime fallback).

Raw anchor head [84, N] filtered for COCO class 0 (person),
confidence_threshold = 0.25, nms_threshold = 0.45.
"""

import os
from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np

try:
    import ncnn
    HAS_NCNN = True
except ImportError:
    HAS_NCNN = False

try:
    import onnxruntime as ort
    HAS_ONNX = True
except ImportError:
    HAS_ONNX = False


@dataclass
class Detection:
    xmin: float
    ymin: float
    xmax: float
    ymax: float
    confidence: float
    class_id: int = 0

    def anchor(self, mode: str = "auto", mount_pitch_deg: float = -30.0) -> Tuple[float, float]:
        use_center = mode == "center" or (mode == "auto" and mount_pitch_deg <= -75.0)
        u = (self.xmin + self.xmax) * 0.5
        v = (self.ymin + self.ymax) * 0.5 if use_center else self.ymax
        return u, v


class Yolo11nPersonDetector:
    def __init__(
        self,
        ncnn_dir: str = "models/yolo11n_ncnn_model",
        onnx_path: str = "models/yolo11n_640.onnx",
        imgsz: int = 640,
        confidence_threshold: float = 0.25,
        nms_threshold: float = 0.45,
        num_threads: int = 4,
    ):
        self.imgsz = imgsz
        self.conf_thresh = confidence_threshold
        self.nms_thresh = nms_threshold
        self.backend = None

        param_path = os.path.join(ncnn_dir, "model.ncnn.param")
        bin_path = os.path.join(ncnn_dir, "model.ncnn.bin")

        if HAS_NCNN and os.path.exists(param_path) and os.path.exists(bin_path):
            self.net = ncnn.Net()
            self.net.opt.use_vulkan_compute = False
            self.net.opt.num_threads = num_threads
            self.net.load_param(param_path)
            self.net.load_model(bin_path)
            self.backend = "ncnn"
        elif HAS_ONNX and os.path.exists(onnx_path):
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = num_threads
            self.session = ort.InferenceSession(
                onnx_path, sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self.input_name = self.session.get_inputs()[0].name
            self.backend = "onnx"
        else:
            raise RuntimeError(
                f"No usable YOLO11n model found. Checked NCNN ({param_path}) and ONNX ({onnx_path})."
            )

    @staticmethod
    def _letterbox(img: np.ndarray, imgsz: int) -> Tuple[np.ndarray, float, float, float]:
        orig_h, orig_w = img.shape[:2]
        ratio = min(imgsz / orig_h, imgsz / orig_w)
        new_w = int(round(orig_w * ratio))
        new_h = int(round(orig_h * ratio))
        dw = (imgsz - new_w) * 0.5
        dh = (imgsz - new_h) * 0.5

        if (orig_w, orig_h) != (new_w, new_h):
            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        padded = cv2.copyMakeBorder(
            img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )
        return padded, ratio, dw, dh

    def _preprocess(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, float, float, float]:
        padded, ratio, dw, dh = self._letterbox(frame_bgr, self.imgsz)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        chw = np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0
        return np.ascontiguousarray(chw), ratio, dw, dh

    def detect(self, frame_bgr: np.ndarray) -> List[Detection]:
        orig_h, orig_w = frame_bgr.shape[:2]
        chw, ratio, dw, dh = self._preprocess(frame_bgr)

        if self.backend == "ncnn":
            mat_in = ncnn.Mat(chw)
            ex = self.net.create_extractor()
            ex.input("in0", mat_in)
            _, mat_out = ex.extract("out0")
            raw = np.array(mat_out)
        else:
            raw = self.session.run(None, {self.input_name: chw[None, ...]})[0]

        return self._postprocess_yolo11(raw, ratio, dw, dh, orig_w, orig_h)

    def _postprocess_yolo11(
        self,
        raw: np.ndarray,
        ratio: float,
        dw: float,
        dh: float,
        orig_w: int,
        orig_h: int,
    ) -> List[Detection]:
        if raw.ndim == 3:
            raw = raw[0]
        if raw.shape[0] == 84:
            raw = raw.T  # [N_anchors, 84]

        # Column 4 is COCO class 0 (person)
        scores = raw[:, 4]
        mask = scores >= self.conf_thresh
        if not np.any(mask):
            return []

        filtered = raw[mask]
        scores = scores[mask]

        cx = filtered[:, 0]
        cy = filtered[:, 1]
        w = filtered[:, 2]
        h = filtered[:, 3]

        x1 = np.clip((cx - w * 0.5 - dw) / ratio, 0.0, float(orig_w))
        y1 = np.clip((cy - h * 0.5 - dh) / ratio, 0.0, float(orig_h))
        x2 = np.clip((cx + w * 0.5 - dw) / ratio, 0.0, float(orig_w))
        y2 = np.clip((cy + h * 0.5 - dh) / ratio, 0.0, float(orig_h))

        boxes_xywh = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1).tolist()
        indices = cv2.dnn.NMSBoxes(boxes_xywh, scores.tolist(), self.conf_thresh, self.nms_thresh)
        if len(indices) == 0:
            return []

        detections: List[Detection] = []
        for idx in np.array(indices).flatten():
            detections.append(
                Detection(
                    xmin=float(x1[idx]),
                    ymin=float(y1[idx]),
                    xmax=float(x2[idx]),
                    ymax=float(y2[idx]),
                    confidence=float(scores[idx]),
                    class_id=0,
                )
            )
        return detections
