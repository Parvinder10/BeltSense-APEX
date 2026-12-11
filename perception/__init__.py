"""Object-agnostic adaptive perception (classical hybrid + optional ONNX backend)."""

from perception.classical import HybridClassicalPerceiver, project_contour_to_metric
from perception.factory import create_perceiver
from perception.onnx_detector import OnnxGenericPerceiver

__all__ = [
    "HybridClassicalPerceiver",
    "OnnxGenericPerceiver",
    "create_perceiver",
    "project_contour_to_metric",
]
