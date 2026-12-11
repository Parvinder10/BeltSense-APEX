from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from calibration.geometry import CalibrationModel
from core.config import PerceptionConfig
from core.types import MetricDetection
from perception.classical import (
    HybridClassicalPerceiver,
    compute_appearance_hist,
    project_contour_to_metric,
)


class OnnxGenericPerceiver:
    """Optional class-agnostic ONNX object detector (YOLOv8/YOLO11-style output tensor)
    deployed on CUDA/TensorRT/CPU via ONNX Runtime, collapsing semantic labels to
    generic tracked objects while retaining optional metadata.
    """

    def __init__(self, calibration: CalibrationModel, cfg: PerceptionConfig) -> None:
        self.cal = calibration
        self.cfg = cfg
        self._det_seq = 0
        self._session = None
        self._input_name = ""
        self._active_provider = "none"

        if cfg.onnx_model_path and Path(cfg.onnx_model_path).exists():
            import onnxruntime as ort

            avail = ort.get_available_providers()
            if cfg.use_gpu and "CUDAExecutionProvider" in avail:
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            else:
                providers = ["CPUExecutionProvider"]
            self._session = ort.InferenceSession(cfg.onnx_model_path, providers=providers)
            self._input_name = self._session.get_inputs()[0].name
            self._active_provider = self._session.get_providers()[0]

    @property
    def is_ready(self) -> bool:
        return self._session is not None

    @property
    def active_provider(self) -> str:
        return self._active_provider

    def reset(self) -> None:
        pass

    def perceive(
        self,
        frame_bgr: np.ndarray,
        belt_mask: np.ndarray,
        belt_velocity_mps: np.ndarray | None = None,
        dt_s: float = 0.0,
    ) -> tuple[list[MetricDetection], np.ndarray]:
        h, w = frame_bgr.shape[:2]
        if self._session is None:
            return [], np.zeros((h, w), dtype=np.uint8)

        sz = self.cfg.onnx_input_size
        scale = min(sz / w, sz / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        resized = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((sz, sz, 3), 114, dtype=np.uint8)
        pad_x, pad_y = (sz - nw) // 2, (sz - nh) // 2
        canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized

        inp = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        inp = np.transpose(inp, (2, 0, 1))[None, ...]
        outputs = self._session.run(None, {self._input_name: inp})
        preds = outputs[0]
        if preds.ndim == 3:
            preds = preds[0]
        # Handle (4+C, N) -> transpose to (N, 4+C)
        if preds.shape[0] < preds.shape[1] and preds.shape[0] <= 128:
            preds = preds.T

        boxes_xywh = preds[:, :4]
        class_scores = preds[:, 4:]
        if class_scores.shape[1] == 0:
            return [], np.zeros((h, w), dtype=np.uint8)

        cls_ids = np.argmax(class_scores, axis=1)
        confs = class_scores[np.arange(len(preds)), cls_ids]
        keep = confs >= self.cfg.onnx_conf_threshold
        if not np.any(keep):
            return [], np.zeros((h, w), dtype=np.uint8)

        boxes_xywh = boxes_xywh[keep]
        confs = confs[keep]
        cls_ids = cls_ids[keep]

        # Convert center-xywh -> top-left xywh in original image coordinates
        x1 = (boxes_xywh[:, 0] - 0.5 * boxes_xywh[:, 2] - pad_x) / scale
        y1 = (boxes_xywh[:, 1] - 0.5 * boxes_xywh[:, 3] - pad_y) / scale
        bw = boxes_xywh[:, 2] / scale
        bh = boxes_xywh[:, 3] / scale

        nms_boxes = np.column_stack([x1, y1, bw, bh]).tolist()
        indices = cv2.dnn.NMSBoxes(
            nms_boxes, confs.tolist(), self.cfg.onnx_conf_threshold, self.cfg.onnx_iou_threshold
        )
        if len(indices) == 0:
            return [], np.zeros((h, w), dtype=np.uint8)

        detections: list[MetricDetection] = []
        union_mask = np.zeros((h, w), dtype=np.uint8)
        for idx in np.asarray(indices).ravel():
            bx = int(np.clip(round(x1[idx]), 0, w - 1))
            by = int(np.clip(round(y1[idx]), 0, h - 1))
            ibw = int(np.clip(round(bw[idx]), 1, w - bx))
            ibh = int(np.clip(round(bh[idx]), 1, h - by))
            cx_px, cy_px = int(bx + ibw * 0.5), int(by + ibh * 0.5)
            if belt_mask[cy_px, cx_px] == 0:
                continue

            cnt = np.array(
                [[bx, by], [bx + ibw, by], [bx + ibw, by + ibh], [bx, by + ibh]], dtype=np.int32
            )
            poly_c, centroid_c, obb_center_c, obb_size_m, yaw_rad, area_m2 = project_contour_to_metric(
                cnt, self.cal
            )
            if area_m2 < self.cfg.min_area_m2 or area_m2 > self.cfg.max_area_m2:
                continue

            obj_m = np.zeros((h, w), dtype=np.uint8)
            cv2.rectangle(obj_m, (bx, by), (bx + ibw, by + ibh), 255, -1)
            union_mask = cv2.bitwise_or(union_mask, obj_m)
            self._det_seq += 1
            detections.append(
                MetricDetection(
                    detection_id=self._det_seq,
                    contour_px=cnt,
                    bbox_px=(bx, by, ibw, ibh),
                    centroid_c=centroid_c,
                    base_polygon_c=poly_c,
                    obb_center_c=obb_center_c,
                    obb_size_m=obb_size_m,
                    obb_yaw_rad=yaw_rad,
                    confidence=float(confs[idx]),
                    source_method="onnx_generic",
                    category="generic_object",
                    appearance_hist=compute_appearance_hist(frame_bgr, obj_m),
                    metadata={"semantic_class_id": int(cls_ids[idx])},
                )
            )
        return detections, union_mask


class HybridFusedPerceiver:
    """Combines ONNX generic proposals with classical foreground discovery so unseen objects
    outside any detector training distribution are still detected and tracked.
    """

    def __init__(self, calibration: CalibrationModel, cfg: PerceptionConfig) -> None:
        self.classical = HybridClassicalPerceiver(calibration, cfg)
        self.onnx = OnnxGenericPerceiver(calibration, cfg)

    def reset(self) -> None:
        self.classical.reset()
        self.onnx.reset()

    def perceive(
        self,
        frame_bgr: np.ndarray,
        belt_mask: np.ndarray,
        belt_velocity_mps: np.ndarray | None = None,
        dt_s: float = 0.0,
    ) -> tuple[list[MetricDetection], np.ndarray]:
        cls_dets, cls_mask = self.classical.perceive(frame_bgr, belt_mask, belt_velocity_mps, dt_s)
        if not self.onnx.is_ready:
            return cls_dets, cls_mask

        onnx_dets, onnx_mask = self.onnx.perceive(frame_bgr, belt_mask, belt_velocity_mps, dt_s)
        merged: list[MetricDetection] = list(onnx_dets)
        # Keep classical detections that do not significantly overlap an ONNX detection
        for cd in cls_dets:
            cx, cy, cw, ch = cd.bbox_px
            overlapped = False
            for od in onnx_dets:
                ox, oy, ow, oh = od.bbox_px
                ix0, iy0 = max(cx, ox), max(cy, oy)
                ix1, iy1 = min(cx + cw, ox + ow), min(cy + ch, oy + oh)
                if ix1 > ix0 and iy1 > iy0:
                    inter = (ix1 - ix0) * (iy1 - iy0)
                    iou = inter / max(cw * ch + ow * oh - inter, 1)
                    if iou > 0.30:
                        overlapped = True
                        break
            if not overlapped:
                merged.append(cd)
        return merged, cv2.bitwise_or(cls_mask, onnx_mask)
