"""
O-Ring Detection Inference Package
==================================
Modules:
    infer   - Batch image / video inference with ellipse post-processing
    deploy  - Production deployment: TensorRT, triggered camera, robot interfaces, calibration
"""

from .infer import (
    process_image,
    process_directory,
    process_video,
    visualize_detections,
    save_results,
    SortTracker,
)

from .deploy import (
    DetectionStatus,
    RobotInterface,
    ModbusTCPInterface,
    TCPSocketInterface,
    ROS2TopicInterface,
    TriggeredCamera,
    TRTSegmentor,
    CalibrationPipeline,
    CalibrationData,
    ORingConfig,
    ORingPipeline,
)

__all__ = [
    "process_image",
    "process_directory",
    "process_video",
    "visualize_detections",
    "save_results",
    "SortTracker",
    "DetectionStatus",
    "RobotInterface",
    "ModbusTCPInterface",
    "TCPSocketInterface",
    "ROS2TopicInterface",
    "TriggeredCamera",
    "TRTSegmentor",
    "CalibrationPipeline",
    "CalibrationData",
    "ORingConfig",
    "ORingPipeline",
]
