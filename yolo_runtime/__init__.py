"""YOLO26s NPU object detection runtime for EA6530."""
from .detector import COCO_CLASSES, COMMERCIAL_CLASS_IDS, Yolo26Detector

__all__ = ["COCO_CLASSES", "COMMERCIAL_CLASS_IDS", "Yolo26Detector"]
