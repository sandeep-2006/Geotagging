"""
YOLO11n Person Detection Model (NCNN primary, ONNX Runtime fallback).

Raw anchor head [84, N] filtered for COCO class 0 (person),
with optional tiled inference for small/aerial person detection.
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
        confidence_threshold: float = 0.15,
        nms_threshold: float = 0.45,
        num_threads: int = 4,
        tiled: bool = True,
        tile_overlap: float = 0.25,
    ):
        self.imgsz = imgsz
        self.conf_thresh = confidence_threshold
        self.nms_thresh = nms_threshold
        self.tiled = tiled
        self.tile_overlap = tile_overlap
        self.last_max_score: float = 0.0
        self.backend = None

        script_dir = os.path.dirname(os.path.abspath(__file__))
        if not os.path.exists(ncnn_dir):
            alt_ncnn = os.path.join(script_dir, ncnn_dir)
            if os.path.exists(alt_ncnn):
                ncnn_dir = alt_ncnn
        if not os.path.exists(onnx_path):
            alt_onnx = os.path.join(script_dir, onnx_path)
            if os.path.exists(alt_onnx):
                onnx_path = alt_onnx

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

    def _infer_single(self, frame_bgr: np.ndarray) -> List[Detection]:
        orig_h, orig_w = frame_bgr.shape[:2]
        chw, ratio, dw, dh = self._preprocess(frame_bgr)

        if self.backend == "ncnn":
            mat_in = ncnn.Mat(chw).clone()
            ex = self.net.create_extractor()
            ex.input("in0", mat_in)
            _, mat_out = ex.extract("out0")
            raw = np.array(mat_out)
        else:
            raw = self.session.run(None, {self.input_name: chw[None, ...]})[0]

        return self._postprocess_yolo11(raw, ratio, dw, dh, orig_w, orig_h)

    @staticmethod
    def _tile_starts(length: int, tile_size: int, stride: int) -> List[int]:
        if length <= tile_size:
            return [0]
        starts = list(range(0, length - tile_size, stride))
        if starts[-1] != length - tile_size:
            starts.append(length - tile_size)
        return starts

    def detect(self, frame_bgr: np.ndarray) -> List[Detection]:
        self.last_max_score = 0.0
        orig_h, orig_w = frame_bgr.shape[:2]
        all_dets = self._infer_single(frame_bgr)

        if self.tiled and (orig_w > self.imgsz or orig_h > self.imgsz):
            stride = max(1, int(round(self.imgsz * (1.0 - self.tile_overlap))))
            tile_w = min(self.imgsz, orig_w)
            tile_h = min(self.imgsz, orig_h)
            xs = self._tile_starts(orig_w, tile_w, stride)
            ys = self._tile_starts(orig_h, tile_h, stride)

            for y0 in ys:
                for x0 in xs:
                    tile = frame_bgr[y0 : y0 + tile_h, x0 : x0 + tile_w]
                    for det in self._infer_single(tile):
                        all_dets.append(
                            Detection(
                                xmin=det.xmin + x0,
                                ymin=det.ymin + y0,
                                xmax=det.xmax + x0,
                                ymax=det.ymax + y0,
                                confidence=det.confidence,
                                class_id=det.class_id,
                            )
                        )

        if not all_dets:
            return []

        boxes_xywh = [
            [d.xmin, d.ymin, d.xmax - d.xmin, d.ymax - d.ymin] for d in all_dets
        ]
        scores = [d.confidence for d in all_dets]
        indices = cv2.dnn.NMSBoxes(boxes_xywh, scores, self.conf_thresh, self.nms_thresh)
        if len(indices) == 0:
            return []
        return [all_dets[int(idx)] for idx in np.array(indices).flatten()]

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
        if scores.size > 0:
            self.last_max_score = max(self.last_max_score, float(np.max(scores)))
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

        valid = (x2 - x1 > 2.0) & (y2 - y1 > 2.0)
        if not np.any(valid):
            return []
        x1, y1, x2, y2, scores = x1[valid], y1[valid], x2[valid], y2[valid], scores[valid]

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
