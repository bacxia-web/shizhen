"""Standalone ONNX portrait vision module mirroring PortraitVision.java.

Reads the existing bundled models from `人像/app/src/main/assets/portrait_models`
without touching any Android app source files.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import av
import numpy as np
import onnxruntime as ort

VISION_SCHEMA_VERSION = 1

DETECTOR_SIZE = 640
ALIGNED_SIZE = 112
EXPRESSION_LABELS = (
    "angry",
    "disgust",
    "fearful",
    "happy",
    "neutral",
    "sad",
    "surprised",
)

# Five reference points used in Progressive Teacher's alignment.
TEMPLATE = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)
_TEMPLATE_MEAN = TEMPLATE.mean(axis=0)
_TEMPLATE_CENTERED = TEMPLATE - _TEMPLATE_MEAN
_TEMPLATE_ENERGY = float(np.sum(_TEMPLATE_CENTERED ** 2))

_GRID_Y, _GRID_X = np.mgrid[0:ALIGNED_SIZE, 0:ALIGNED_SIZE].astype(np.float32)
_DETAIL_YS = 39 + np.arange(8, dtype=np.int32) * 8
_DETAIL_XS = 25 + np.arange(8, dtype=np.int32) * 9

DEFAULT_MODELS_DIR = (
    Path(__file__).resolve().parent.parent
    / "人像"
    / "app"
    / "src"
    / "main"
    / "assets"
    / "portrait_models"
)


@dataclass
class FaceBox:
    x: float
    y: float
    width: float
    height: float
    confidence: float
    points: Tuple[float, ...]  # 10 floats: 5 (x, y) keypoints

    def contains(self, tx: float, ty: float) -> bool:
        return self.x <= tx <= self.x + self.width and self.y <= ty <= self.y + self.height

    def iou(self, other: "FaceBox") -> float:
        w = max(0.0, min(self.x + self.width, other.x + other.width) - max(self.x, other.x))
        h = max(0.0, min(self.y + self.height, other.y + other.height) - max(self.y, other.y))
        inter = w * h
        union = self.width * self.height + other.width * other.height - inter
        return inter / max(1.0, union)


@dataclass
class ExpressionFeatures:
    logits: np.ndarray  # (7,) float32 raw logits
    probabilities: np.ndarray  # (7,) float32 temperature-smoothed probabilities
    detail: np.ndarray  # (64,) float32 aligned luminance detail vector
    yaw: float
    roll: float
    pitch: float
    eye_spread: float
    mouth_width: float
    light: float
    clarity: float


def clamp01(value: float) -> float:
    return 0.0 if value < 0.0 else (1.0 if value > 1.0 else float(value))


def rgb_to_gray(rgb: np.ndarray) -> np.ndarray:
    """Exact match to PortraitVision.gray(): (R*77 + G*150 + B*29) / 256."""
    return (
        rgb[..., 0].astype(np.float32) * 77.0
        + rgb[..., 1].astype(np.float32) * 150.0
        + rgb[..., 2].astype(np.float32) * 29.0
    ) / 256.0


def softmax_temperature(logits: np.ndarray, temperature: float = 2.0) -> np.ndarray:
    shifted = (logits.astype(np.float32) - float(np.max(logits))) / float(temperature)
    exps = np.exp(shifted)
    return (exps / np.sum(exps)).astype(np.float32)


def resize_rgb_bilinear(rgb: np.ndarray, width: int, height: int) -> np.ndarray:
    if rgb.shape[1] == width and rgb.shape[0] == height:
        return rgb
    frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb), format="rgb24")
    resized = frame.reformat(width=width, height=height, format="rgb24", interpolation="BILINEAR")
    return resized.to_ndarray(format="rgb24")


def picture_signature(rgb: np.ndarray) -> np.ndarray:
    """Exact match to PortraitAnalyzer.picture(): 8x8 center-sampled grayscale in [0, 1]."""
    h, w = rgb.shape[:2]
    xs = ((2 * np.arange(8, dtype=np.int32) + 1) * w) // 16
    ys = ((2 * np.arange(8, dtype=np.int32) + 1) * h) // 16
    xs = np.clip(xs, 0, w - 1)
    ys = np.clip(ys, 0, h - 1)
    patch = rgb[np.ix_(ys, xs)]
    return (rgb_to_gray(patch) / 255.0).reshape(-1).astype(np.float32)


def appearance_histogram(rgb: np.ndarray, face: FaceBox) -> np.ndarray:
    """Exact match to PortraitVision.appearance(): 54-bin face + torso RGB histogram."""
    h, w = rgb.shape[:2]
    hist = np.zeros(54, dtype=np.float32)
    grid = np.arange(8, dtype=np.float32) + 0.5
    for region in (0, 1):
        left = face.x + face.width * (0.1 if region == 0 else -0.2)
        top = face.y + face.height * (0.1 if region == 0 else 1.05)
        rw = face.width * (0.8 if region == 0 else 1.4)
        rh = face.height * (0.75 if region == 0 else 0.8)
        xs = np.clip(np.floor(left + grid * (rw / 8.0) + 0.5).astype(np.int32), 0, w - 1)
        ys = np.clip(np.floor(top + grid * (rh / 8.0) + 0.5).astype(np.int32), 0, h - 1)
        patch = rgb[np.ix_(ys, xs)].astype(np.int32)
        r = (patch[..., 0] * 3) // 256
        g = (patch[..., 1] * 3) // 256
        b = (patch[..., 2] * 3) // 256
        bins = (r * 9 + g * 3 + b).reshape(-1)
        counts = np.bincount(bins, minlength=27).astype(np.float32) / 64.0
        hist[27 * region : 27 * (region + 1)] = counts
    return hist


def appearance_similarity(a: np.ndarray, b: np.ndarray) -> float:
    prod = np.sqrt(np.maximum(0.0, a * b))
    return float(np.sum(prod[:27]) * 0.42 + np.sum(prod[27:]) * 0.58)


class PortraitVision:
    """Runs YuNet face detection and Progressive Teacher facial expression ONNX models."""

    def __init__(
        self,
        models_dir: Optional[Path] = None,
        intra_threads: int = 4,
    ) -> None:
        base = Path(models_dir) if models_dir else DEFAULT_MODELS_DIR
        yunet_path = base / "yunet.onnx"
        expr_path = base / "expression.onnx"
        if not yunet_path.exists() or not expr_path.exists():
            raise FileNotFoundError(f"ONNX models not found under {base}")

        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        opts.intra_op_num_threads = intra_threads
        opts.inter_op_num_threads = 1

        providers = ["CPUExecutionProvider"]
        self.detector = ort.InferenceSession(str(yunet_path), opts, providers=providers)
        self.expression = ort.InferenceSession(str(expr_path), opts, providers=providers)
        self._det_out_names = [o.name for o in self.detector.get_outputs()]

    def detect_faces(
        self,
        rgb: np.ndarray,
        score_threshold: float = 0.68,
        nms_iou: float = 0.34,
        max_faces: int = 12,
    ) -> List[FaceBox]:
        height, width = rgb.shape[:2]
        scale = float(DETECTOR_SIZE) / float(max(width, height))
        rw = max(1, int(round(width * scale)))
        rh = max(1, int(round(height * scale)))
        dx = (DETECTOR_SIZE - width * scale) / 2.0
        dy = (DETECTOR_SIZE - height * scale) / 2.0
        x0 = max(0, min(DETECTOR_SIZE - rw, int(round(dx))))
        y0 = max(0, min(DETECTOR_SIZE - rh, int(round(dy))))

        resized = resize_rgb_bilinear(rgb, rw, rh)
        canvas = np.zeros((DETECTOR_SIZE, DETECTOR_SIZE, 3), dtype=np.uint8)
        canvas[y0 : y0 + rh, x0 : x0 + rw] = resized

        # YuNet expects BGR float32 in [0, 255], NCHW.
        bgr = canvas[:, :, ::-1]
        tensor = np.ascontiguousarray(bgr.transpose(2, 0, 1)[None, ...], dtype=np.float32)
        outputs = self.detector.run(self._det_out_names, {"input": tensor})
        out_map = dict(zip(self._det_out_names, outputs))

        hits: List[FaceBox] = []
        for stride in (8, 16, 32):
            cols = DETECTOR_SIZE // stride
            cls = np.clip(out_map[f"cls_{stride}"].reshape(-1), 0.0, 1.0)
            obj = np.clip(out_map[f"obj_{stride}"].reshape(-1), 0.0, 1.0)
            scores = np.sqrt(cls * obj)
            indices = np.flatnonzero(scores >= score_threshold)
            if indices.size == 0:
                continue

            boxes = out_map[f"bbox_{stride}"].reshape(-1, 4)[indices]
            kps = out_map[f"kps_{stride}"].reshape(-1, 10)[indices]
            col = (indices % cols).astype(np.float32)
            row = (indices // cols).astype(np.float32)

            bw = np.exp(boxes[:, 2]) * stride / scale
            bh = np.exp(boxes[:, 3]) * stride / scale
            cx = ((col + boxes[:, 0]) * stride - dx) / scale
            cy = ((row + boxes[:, 1]) * stride - dy) / scale

            valid = (cx >= 0) & (cy >= 0) & (cx < width) & (cy < height) & (bw >= 7) & (bh >= 7)
            for idx_local in np.flatnonzero(valid):
                c_i = float(col[idx_local])
                r_i = float(row[idx_local])
                kp_raw = kps[idx_local]
                pts = []
                for j in range(0, 10, 2):
                    pts.append(float(((c_i + float(kp_raw[j])) * stride - dx) / scale))
                    pts.append(float(((r_i + float(kp_raw[j + 1])) * stride - dy) / scale))
                w_i = float(bw[idx_local])
                h_i = float(bh[idx_local])
                hits.append(
                    FaceBox(
                        x=float(cx[idx_local]) - w_i / 2.0,
                        y=float(cy[idx_local]) - h_i / 2.0,
                        width=w_i,
                        height=h_i,
                        confidence=float(scores[indices[idx_local]]),
                        points=tuple(pts),
                    )
                )

        hits.sort(key=lambda f: f.confidence, reverse=True)
        kept: List[FaceBox] = []
        for candidate in hits:
            if any(other.iou(candidate) > nms_iou for other in kept):
                continue
            kept.append(candidate)
            if len(kept) >= max_faces:
                break
        return kept

    def align_face(self, rgb: np.ndarray, face: FaceBox) -> np.ndarray:
        """Least-squares 5-point similarity warp to 112x112 RGB matching PortraitVision.inspect."""
        pts = np.asarray(face.points, dtype=np.float32).reshape(5, 2)
        src_mean = pts.mean(axis=0)
        centered = pts - src_mean
        dot = float(np.sum(_TEMPLATE_CENTERED * centered))
        cross = float(
            np.sum(
                _TEMPLATE_CENTERED[:, 0] * centered[:, 1]
                - _TEMPLATE_CENTERED[:, 1] * centered[:, 0]
            )
        )
        a = dot / _TEMPLATE_ENERGY
        b = cross / _TEMPLATE_ENERGY

        dx = _GRID_X - _TEMPLATE_MEAN[0]
        dy = _GRID_Y - _TEMPLATE_MEAN[1]
        src_x = src_mean[0] + a * dx - b * dy
        src_y = src_mean[1] + b * dx + a * dy

        h, w = rgb.shape[:2]
        x0 = np.floor(src_x).astype(np.int32)
        y0 = np.floor(src_y).astype(np.int32)
        fx = (src_x - x0)[..., None]
        fy = (src_y - y0)[..., None]

        x0c = np.clip(x0, 0, w - 1)
        x1c = np.clip(x0 + 1, 0, w - 1)
        y0c = np.clip(y0, 0, h - 1)
        y1c = np.clip(y0 + 1, 0, h - 1)

        p00 = rgb[y0c, x0c].astype(np.float32)
        p10 = rgb[y0c, x1c].astype(np.float32)
        p01 = rgb[y1c, x0c].astype(np.float32)
        p11 = rgb[y1c, x1c].astype(np.float32)

        top = p00 * (1.0 - fx) + p10 * fx
        bottom = p01 * (1.0 - fx) + p11 * fx
        sampled = np.floor(top * (1.0 - fy) + bottom * fy + 0.5)
        return np.clip(sampled, 0, 255).astype(np.uint8)

    def inspect_face(
        self,
        rgb: np.ndarray,
        face: FaceBox,
        temperature: float = 2.0,
    ) -> ExpressionFeatures:
        aligned = self.align_face(rgb, face)

        # Expression ONNX expects RGB float32 in [-1, 1], NCHW.
        expr_tensor = np.ascontiguousarray(
            (aligned.astype(np.float32) / 127.5 - 1.0).transpose(2, 0, 1)[None, ...],
            dtype=np.float32,
        )
        logits = self.expression.run(["label"], {"data": expr_tensor})[0].reshape(-1).astype(np.float32)
        probs = softmax_temperature(logits, temperature=temperature)

        gray = rgb_to_gray(aligned)
        grid = gray[np.ix_(_DETAIL_YS, _DETAIL_XS)]
        grid_r = gray[np.ix_(_DETAIL_YS, _DETAIL_XS + 3)]
        mean_lum = float(grid.mean())
        clarity = float(np.abs(grid - grid_r).mean())
        detail = ((grid - mean_lum) / 95.0).reshape(-1).astype(np.float32)

        k = face.points
        eyes = max(1.0, float(np.hypot(k[2] - k[0], k[3] - k[1])))
        eye_spread = clamp01(eyes / max(1.0, face.width))
        yaw_scale = max(eyes, face.width * 0.32)
        yaw = max(-1.0, min(1.0, (k[4] - (k[0] + k[2]) / 2.0) / yaw_scale))
        roll = float(np.arctan2(k[3] - k[1], k[2] - k[0]))
        mouth_width = float(np.hypot(k[8] - k[6], k[9] - k[7])) / yaw_scale

        ex = (k[0] + k[2]) / 2.0
        ey = (k[1] + k[3]) / 2.0
        ax = (k[6] + k[8]) / 2.0 - ex
        ay = (k[7] + k[9]) / 2.0 - ey
        axis = max(1.0, ax * ax + ay * ay)
        pitch = max(-0.35, min(0.35, ((k[4] - ex) * ax + (k[5] - ey) * ay) / axis - 0.555))

        return ExpressionFeatures(
            logits=logits,
            probabilities=probs,
            detail=detail,
            yaw=float(yaw),
            roll=float(roll),
            pitch=float(pitch),
            eye_spread=float(eye_spread),
            mouth_width=float(mouth_width),
            light=mean_lum,
            clarity=clarity,
        )
