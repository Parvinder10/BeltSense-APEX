from __future__ import annotations

from calibration.geometry import CalibrationModel
from core.config import PerceptionConfig
from interfaces.protocols import ObjectPerceiverProtocol
from perception.classical import HybridClassicalPerceiver
from perception.onnx_detector import HybridFusedPerceiver, OnnxGenericPerceiver


def create_perceiver(
    calibration: CalibrationModel, cfg: PerceptionConfig
) -> ObjectPerceiverProtocol:
    if cfg.method == "onnx_generic":
        onnx_p = OnnxGenericPerceiver(calibration, cfg)
        if onnx_p.is_ready:
            return onnx_p
        # Graceful fallback if no ONNX model path is configured/present
        return HybridClassicalPerceiver(calibration, cfg)
    if cfg.method == "hybrid_fused":
        return HybridFusedPerceiver(calibration, cfg)
    return HybridClassicalPerceiver(calibration, cfg)
