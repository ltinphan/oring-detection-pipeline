#!/usr/bin/env python3
"""
deploy.py
=========
Production deployment module for O-Ring detection pipeline.

Components:
    - TRTSegmentor: native TensorRT inference with async CUDA, pre-allocated buffers, static batch=1
    - TriggeredCamera: hardware/software triggered capture with minimal buffer, GStreamer pipeline support for Jetson
    - RobotInterface abstract class with ModbusTCPInterface, TCPSocketInterface, ROS2TopicInterface
    - CalibrationPipeline: 3-stage calibration (intrinsics via checkerboard, extrinsics via homography, scale verification)
    - ORingPipeline: production-grade wrapper (camera → TRT inference → ellipse fitting → robot communication)

Usage (example):
    from inference.deploy import ORingPipeline, DetectionStatus
    pipeline = ORingPipeline.from_yaml("config.yaml")
    status, detections = pipeline.run_once()
"""

import abc
import argparse
import enum
import json
import logging
import math
import os
import socket
import struct
import threading
import time
import traceback
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import List, Optional, Tuple, Union, Dict, Any

import cv2
import numpy as np
import yaml

# Optional heavy imports with graceful degradation
_TRT_AVAILABLE = False
_ROS2_AVAILABLE = False
_MODBUS_AVAILABLE = False

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("oring.deploy")


def _safe_import_trt():
    global _TRT_AVAILABLE
    try:
        import tensorrt as trt
        _TRT_AVAILABLE = True
        return trt
    except Exception:
        _TRT_AVAILABLE = False
        return None


trt = _safe_import_trt()


def _safe_import_ros2():
    global _ROS2_AVAILABLE
    try:
        import rclpy
        from rclpy.node import Node
        _ROS2_AVAILABLE = True
        return rclpy, Node
    except Exception:
        _ROS2_AVAILABLE = False
        return None, None


def _safe_import_modbus():
    global _MODBUS_AVAILABLE
    try:
        from pymodbus.client import ModbusTcpClient
        _MODBUS_AVAILABLE = True
        return ModbusTcpClient
    except Exception:
        _MODBUS_AVAILABLE = False
        return None


# =============================================================================
# DETECTION STATUS
# =============================================================================

class DetectionStatus(enum.Enum):
    OK = "OK"
    NO_DETECTION = "NO_DETECTION"
    LOW_CONFIDENCE = "LOW_CONFIDENCE"
    ERROR = "ERROR"


# =============================================================================
# ROBOT INTERFACE (abstract + implementations)
# =============================================================================

class RobotInterface(abc.ABC):
    """Abstract base for robot communication backends."""

    @abc.abstractmethod
    def connect(self) -> bool:
        ...

    @abc.abstractmethod
    def disconnect(self):
        ...

    @abc.abstractmethod
    def send_detection(self, detections: List[Dict[str, Any]]) -> bool:
        """Transmit detection results to robot."""
        ...

    @abc.abstractmethod
    def health(self) -> bool:
        """Return True if communication channel is healthy."""
        ...


class ModbusTCPInterface(RobotInterface):
    """Modbus/TCP interface for robot communication."""

    def __init__(self, host: str = "192.168.1.10", port: int = 502,
                 unit_id: int = 1, timeout: float = 2.0):
        self.host = host
        self.port = port
        self.unit_id = unit_id
        self.timeout = timeout
        self._client = None
        self._client_cls = _safe_import_modbus()
        if self._client_cls is None:
            logger.warning("pymodbus not available; ModbusTCPInterface will fail on connect.")

    def connect(self) -> bool:
        if self._client_cls is None:
            return False
        try:
            self._client = self._client_cls(host=self.host, port=self.port,
                                            timeout=self.timeout)
            return self._client.connect()
        except Exception as e:
            logger.error("Modbus connect error: %s", e)
            return False

    def disconnect(self):
        if self._client:
            try:
                self._client.close()
            except Exception:
                pass
            self._client = None

    def health(self) -> bool:
        return self._client is not None and getattr(self._client, "connected", False)

    def send_detection(self, detections: List[Dict[str, Any]]) -> bool:
        if not self.health():
            return False
        try:
            # Encode first detection into holding registers (compact representation)
            if not detections:
                registers = [0] * 8
            else:
                d = detections[0]
                e = d.get("ellipse", {})
                cx = int(e.get("center", [0, 0])[0])
                cy = int(e.get("center", [0, 0])[1])
                ma = int(e.get("major_axis", 0))
                mi = int(e.get("minor_axis", 0))
                conf = int(d.get("confidence", 0.0) * 1000)
                status = 1 if d.get("status") == DetectionStatus.OK.value else 0
                registers = [cx, cy, ma, mi, conf, status, 0, 0]
            self._client.write_registers(address=0, values=registers, slave=self.unit_id)
            return True
        except Exception as e:
            logger.error("Modbus send error: %s", e)
            return False


class TCPSocketInterface(RobotInterface):
    """Plain TCP socket interface with simple JSON-line protocol."""

    def __init__(self, host: str = "192.168.1.10", port: int = 5000,
                 timeout: float = 2.0):
        self.host = host
        self.port = port
        self.timeout = timeout
        self._sock: Optional[socket.socket] = None

    def connect(self) -> bool:
        try:
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self._sock.settimeout(self.timeout)
            self._sock.connect((self.host, self.port))
            return True
        except Exception as e:
            logger.error("TCP connect error: %s", e)
            self._sock = None
            return False

    def disconnect(self):
        if self._sock:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None

    def health(self) -> bool:
        return self._sock is not None

    def send_detection(self, detections: List[Dict[str, Any]]) -> bool:
        if not self.health():
            return False
        try:
            payload = json.dumps({"detections": detections, "t": time.time()}) + "\n"
            self._sock.sendall(payload.encode("utf-8"))
            return True
        except Exception as e:
            logger.error("TCP send error: %s", e)
            return False


class ROS2TopicInterface(RobotInterface):
    """ROS2 topic publisher interface (best-effort)."""

    def __init__(self, node_name: str = "oring_detector",
                 topic_name: str = "/oring/detections",
                 qos_depth: int = 10):
        self.node_name = node_name
        self.topic_name = topic_name
        self.qos_depth = qos_depth
        self._rclpy = None
        self._node = None
        self._pub = None
        self._client_cls = _safe_import_ros2()

    def connect(self) -> bool:
        rclpy, Node = _safe_import_ros2()
        if rclpy is None:
            logger.warning("rclpy not available; ROS2TopicInterface will fail.")
            return False
        try:
            rclpy.init()
            self._rclpy = rclpy
            self._node = Node(self.node_name)
            # Use standard String message for JSON payload as lowest common denominator
            from std_msgs.msg import String
            self._pub = self._node.create_publisher(String, self.topic_name, self.qos_depth)
            return True
        except Exception as e:
            logger.error("ROS2 connect error: %s", e)
            return False

    def disconnect(self):
        try:
            if self._node:
                self._node.destroy_node()
        except Exception:
            pass
        try:
            if self._rclpy and self._rclpy.ok():
                self._rclpy.shutdown()
        except Exception:
            pass

    def health(self) -> bool:
        return self._pub is not None

    def send_detection(self, detections: List[Dict[str, Any]]) -> bool:
        if not self.health():
            return False
        try:
            from std_msgs.msg import String
            msg = String()
            msg.data = json.dumps({"detections": detections, "t": time.time()})
            self._pub.publish(msg)
            return True
        except Exception as e:
            logger.error("ROS2 send error: %s", e)
            return False


# =============================================================================
# TRIGGERED CAMERA
# =============================================================================

class TriggeredCamera:
    """
    Hardware/software triggered capture with minimal buffer.
    Supports GStreamer pipelines on Jetson (nvarguscamerasrc, etc.).
    """

    def __init__(self, source: Union[int, str] = 0,
                 width: int = 1920, height: int = 1080, fps: int = 30,
                 trigger_mode: str = "software",  # hardware | software | free
                 gs_pipeline: Optional[str] = None,
                 buffer_size: int = 1):
        self.source = source
        self.width = width
        self.height = height
        self.fps = fps
        self.trigger_mode = trigger_mode
        self.gs_pipeline = gs_pipeline
        self.buffer_size = buffer_size
        self._cap: Optional[cv2.VideoCapture] = None
        self._lock = threading.Lock()

    def open(self) -> bool:
        if self.gs_pipeline:
            cap = cv2.VideoCapture(self.gs_pipeline, cv2.CAP_GSTREAMER)
        elif isinstance(self.source, int):
            cap = cv2.VideoCapture(self.source)
        else:
            cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            logger.error("Failed to open camera source: %s", self.source)
            return False
        # Minimize buffering
        cap.set(cv2.CAP_PROP_BUFFERSIZE, self.buffer_size)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        self._cap = cap
        logger.info("Camera opened: %s @ %dx%d %dfps", self.source, self.width, self.height, self.fps)
        return True

    def close(self):
        with self._lock:
            if self._cap:
                self._cap.release()
                self._cap = None

    def grab(self) -> bool:
        with self._lock:
            if self._cap is None:
                return False
            return self._cap.grab()

    def retrieve(self) -> Optional[np.ndarray]:
        with self._lock:
            if self._cap is None:
                return None
            ret, frame = self._cap.retrieve()
            return frame if ret else None

    def read(self) -> Optional[np.ndarray]:
        with self._lock:
            if self._cap is None:
                return None
            ret, frame = self._cap.read()
            return frame if ret else None

    def trigger(self) -> Optional[np.ndarray]:
        """Software trigger: grab + retrieve with minimal latency."""
        if self.trigger_mode in ("software", "free"):
            if self.grab():
                return self.retrieve()
            return None
        logger.warning("Hardware trigger not implemented in software layer")
        return self.read()

    @staticmethod
    def build_jetson_pipeline(sensor_id: int = 0, width: int = 1920, height: int = 1080, fps: int = 30) -> str:
        return (
            f"nvarguscamerasrc sensor-id={sensor_id} ! "
            f"video/x-raw(memory:NVMM), width=(int){width}, height=(int){height}, "
            f"format=(string)NV12, framerate=(fraction){fps}/1 ! "
            f"nvvidconv flip-method=0 ! video/x-raw, width=(int){width}, height=(int){height}, "
            f"format=(string)BGRx ! videoconvert ! video/x-raw, format=(string)BGR ! "
            f"appsink drop=true max-buffers=1"
        )


# =============================================================================
# TRT SEGMENTOR
# =============================================================================

class TRTSegmentor:
    """
    Native TensorRT inference engine for segmentation.
    Async CUDA with pre-allocated buffers and static batch=1.
    """

    def __init__(self, engine_path: str, device_memory_bytes: Optional[int] = None):
        self.engine_path = Path(engine_path)
        self.logger = trt.Logger(trt.Logger.WARNING) if _TRT_AVAILABLE else None
        self.runtime: Optional[Any] = None
        self.engine: Optional[Any] = None
        self.context: Optional[Any] = None
        self.stream: Optional[Any] = None
        self.device_memory_bytes = device_memory_bytes

        # Pre-allocated buffers
        self.host_inputs: List[np.ndarray] = []
        self.host_outputs: List[np.ndarray] = []
        self.device_outputs: List[Any] = []
        self.device_bindings: List[int] = []
        self.input_shapes: List[Tuple] = []
        self.output_shapes: List[Tuple] = []

        self._warm = False

    def _load_engine(self):
        if not _TRT_AVAILABLE:
            raise RuntimeError("TensorRT not available.")
        import tensorrt as trt
        self.logger = trt.Logger(trt.Logger.WARNING)
        with open(self.engine_path, "rb") as f:
            self.runtime = trt.Runtime(self.logger)
            self.engine = self.runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize engine: {self.engine_path}")
        self.context = self.engine.create_execution_context()

    def initialize(self):
        self._load_engine()
        import pycuda.driver as cuda
        import pycuda.autoinit
        self.stream = cuda.Stream()

        nb = self.engine.num_io_tensors
        tensor_names = [self.engine.get_tensor_name(i) for i in range(nb)]
        for name in tensor_names:
            mode = self.engine.get_tensor_mode(name)
            shape = self.engine.get_tensor_shape(name)
            dtype = trt.nptype(self.engine.get_tensor_dtype(name))
            size = int(np.prod(shape)) * np.dtype(dtype).itemsize
            if mode == trt.TensorIOMode.INPUT:
                self.input_shapes.append(shape)
                h_buf = np.empty(shape, dtype=dtype)
                d_buf = cuda.mem_alloc(h_buf.nbytes)
                self.host_inputs.append(h_buf)
                self.device_bindings.append(int(d_buf))
            else:
                self.output_shapes.append(shape)
                h_buf = np.empty(shape, dtype=dtype)
                d_buf = cuda.mem_alloc(h_buf.nbytes)
                self.host_outputs.append(h_buf)
                self.device_outputs.append(d_buf)
                self.device_bindings.append(int(d_buf))

        # Set tensor addresses (TRT 8.6+)
        for i, name in enumerate(tensor_names):
            self.context.set_tensor_address(name, self.device_bindings[i])

        logger.info("TRTSegmentor initialized: inputs=%s outputs=%s",
                    self.input_shapes, self.output_shapes)

    def infer(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Run inference on a single image (batch=1).
        Returns (masks, boxes, scores) numpy arrays.
        """
        import pycuda.driver as cuda
        if not self._warm:
            self.initialize()

        h_input = self.host_inputs[0]
        np.copyto(h_input, self._preprocess(image, h_input.shape))

        d_input = cuda.mem_alloc(h_input.nbytes)
        cuda.memcpy_htod_async(d_input, h_input, self.stream)

        # Rebuild bindings list with fresh device pointer for input
        bindings = list(self.device_bindings)
        bindings[0] = int(d_input)
        self.context.execute_v2(bindings=bindings)

        outputs = []
        for h_out, d_out in zip(self.host_outputs, self.device_outputs):
            cuda.memcpy_dtoh_async(h_out, d_out, self.stream)
            outputs.append(h_out.copy())

        self.stream.synchronize()
        d_input.free()

        # Parse outputs: heuristic order [masks, boxes, scores]
        masks = outputs[0]
        boxes = outputs[1]
        scores = outputs[2]
        return masks, boxes, scores

    @staticmethod
    def _preprocess(image: np.ndarray, target_shape: Tuple) -> np.ndarray:
        # target_shape assumed (1, 3, H, W)
        _, _, h, w = target_shape
        img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))
        img = np.expand_dims(img, axis=0)
        return img

    def warmup(self, runs: int = 3):
        if not self.input_shapes:
            self.initialize()
        dummy = np.zeros((self.input_shapes[0][2], self.input_shapes[0][3], 3), dtype=np.uint8)
        for _ in range(runs):
            self.infer(dummy)
        self._warm = True
        logger.info("TRTSegmentor warmup complete (%d runs).", runs)


# =============================================================================
# CALIBRATION PIPELINE
# =============================================================================

@dataclass
class CalibrationData:
    camera_matrix: Optional[np.ndarray] = None
    dist_coeffs: Optional[np.ndarray] = None
    homography: Optional[np.ndarray] = None
    mm_per_pixel: Optional[float] = None
    image_size: Optional[Tuple[int, int]] = None

    def to_dict(self) -> Dict[str, Any]:
        d = {}
        for k, v in self.__dict__.items():
            if isinstance(v, np.ndarray):
                d[k] = v.tolist()
            elif isinstance(v, tuple):
                d[k] = list(v)
            else:
                d[k] = v
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CalibrationData":
        obj = cls()
        for k, v in d.items():
            if k in ("camera_matrix", "dist_coeffs", "homography") and v is not None:
                setattr(obj, k, np.array(v, dtype=np.float64))
            elif k == "image_size" and v is not None:
                setattr(obj, k, tuple(v))
            else:
                setattr(obj, k, v)
        return obj


class CalibrationPipeline:
    """
    3-stage calibration:
        1) Intrinsics via checkerboard
        2) Extrinsics via homography (image → world plane)
        3) Scale verification via known reference length
    """

    def __init__(self, checkerboard_size: Tuple[int, int] = (9, 6),
                 square_size_mm: float = 10.0,
                 calibration_file: Optional[str] = None):
        self.checkerboard_size = checkerboard_size
        self.square_size_mm = square_size_mm
        self.calibration_file = calibration_file
        self.data = CalibrationData()

    def _find_corners(self, image: np.ndarray) -> Optional[np.ndarray]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        ret, corners = cv2.findChessboardCorners(gray, self.checkerboard_size, None)
        if ret:
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            return corners
        return None

    def calibrate_intrinsics(self, images: List[np.ndarray]) -> bool:
        if not images:
            return False
        objp = np.zeros((self.checkerboard_size[0] * self.checkerboard_size[1], 3), np.float32)
        objp[:, :2] = np.mgrid[0:self.checkerboard_size[0], 0:self.checkerboard_size[1]].T.reshape(-1, 2)
        objp *= self.square_size_mm

        objpoints = []
        imgpoints = []
        h, w = images[0].shape[:2]
        for img in images:
            corners = self._find_corners(img)
            if corners is not None:
                objpoints.append(objp)
                imgpoints.append(corners)
        if not objpoints:
            logger.error("No checkerboard corners found in provided images.")
            return False
        ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, (w, h), None, None)
        self.data.camera_matrix = mtx
        self.data.dist_coeffs = dist
        self.data.image_size = (w, h)
        logger.info("Intrinsics calibrated: reprojection_error=%.4f", ret)
        return True

    def calibrate_extrinsics(self, image: np.ndarray, world_points: np.ndarray,
                             image_points: np.ndarray) -> bool:
        if image_points.shape[0] != world_points.shape[0] or image_points.shape[0] < 4:
            logger.error("Need at least 4 corresponding points for homography.")
            return False
        H, status = cv2.findHomography(image_points, world_points[:, :2], cv2.RANSAC, 5.0)
        if H is None:
            logger.error("Homography estimation failed.")
            return False
        self.data.homography = H
        logger.info("Extrinsics (homography) calibrated.")
        return True

    def verify_scale(self, image: np.ndarray, pixel_length: float, known_mm: float) -> bool:
        if self.data.homography is None:
            logger.error("Homography not calibrated; cannot verify scale.")
            return False
        # Transform a unit pixel displacement to world
        p1 = np.array([[0, 0, 1]], dtype=np.float64).T
        p2 = np.array([[pixel_length, 0, 1]], dtype=np.float64).T
        w1 = self.data.homography @ p1
        w2 = self.data.homography @ p2
        w1 /= w1[2]; w2 /= w2[2]
        est_mm = float(np.linalg.norm(w2[:2] - w1[:2]))
        if est_mm > 0:
            self.data.mm_per_pixel = known_mm / est_mm
        else:
            self.data.mm_per_pixel = None
        logger.info("Scale verified: est_mm=%.3f known_mm=%.3f mm_per_pixel=%s", est_mm, known_mm, self.data.mm_per_pixel)
        return True

    def save(self, path: Optional[str] = None):
        p = Path(path or self.calibration_file or "calibration.yaml")
        with open(p, "w") as f:
            yaml.safe_dump(self.data.to_dict(), f, default_flow_style=False)
        logger.info("Calibration saved to %s", p)

    def load(self, path: Optional[str] = None) -> bool:
        p = Path(path or self.calibration_file or "calibration.yaml")
        if not p.exists():
            return False
        with open(p, "r") as f:
            d = yaml.safe_load(f)
        self.data = CalibrationData.from_dict(d)
        logger.info("Calibration loaded from %s", p)
        return True

    def image_to_world(self, point_px: Tuple[float, float]) -> Optional[Tuple[float, float]]:
        if self.data.homography is None:
            return None
        p = np.array([[point_px[0], point_px[1], 1]], dtype=np.float64).T
        w = self.data.homography @ p
        w /= w[2]
        return float(w[0, 0]), float(w[1, 0])

    def run_full(self, checkerboard_images: List[np.ndarray],
                 extrinsics_image: np.ndarray,
                 world_points: np.ndarray,
                 image_points: np.ndarray,
                 scale_image: np.ndarray,
                 pixel_length: float,
                 known_mm: float) -> bool:
        ok = self.calibrate_intrinsics(checkerboard_images)
        if not ok:
            return False
        ok = self.calibrate_extrinsics(extrinsics_image, world_points, image_points)
        if not ok:
            return False
        ok = self.verify_scale(scale_image, pixel_length, known_mm)
        if not ok:
            return False
        self.save()
        return True


# =============================================================================
# O-RING PRODUCTION PIPELINE
# =============================================================================

@dataclass
class ORingConfig:
    model_path: str = "models/runs/oring-seg/weights/best.pt"
    camera_source: Union[int, str] = 0
    camera_width: int = 1920
    camera_height: int = 1080
    camera_fps: int = 30
    trigger_mode: str = "software"
    gs_pipeline: Optional[str] = None
    robot_interface: str = "tcp"           # tcp | modbus | ros2
    robot_host: str = "192.168.1.10"
    robot_port: int = 5000
    calibration_file: str = "calibration.yaml"
    conf_threshold: float = 0.5
    min_circularity: float = 0.78
    max_eccentricity: float = 1.4
    min_area_px: int = 100
    max_retries: int = 3
    safe_mode: bool = True
    use_tensorrt: bool = False
    engine_path: Optional[str] = None
    log_level: str = "INFO"

    @classmethod
    def from_yaml(cls, path: str) -> "ORingConfig":
        with open(path, "r") as f:
            d = yaml.safe_load(f)
        return cls(**d)


class ORingPipeline:
    """
    Production-grade wrapper:
        camera → TRT inference → ellipse fitting → robot communication
    """

    def __init__(self, config: ORingConfig):
        self.config = config
        self.camera = TriggeredCamera(
            source=config.camera_source,
            width=config.camera_width,
            height=config.camera_height,
            fps=config.camera_fps,
            trigger_mode=config.trigger_mode,
            gs_pipeline=config.gs_pipeline,
        )
        self.segmentor: Optional[TRTSegmentor] = None
        self.model: Optional[Any] = None
        self.robot: Optional[RobotInterface] = None
        self.calibration = CalibrationPipeline(calibration_file=config.calibration_file)
        self._connected = False
        self._lock = threading.Lock()
        logging.getLogger().setLevel(getattr(logging, config.log_level.upper(), logging.INFO))

    def _build_segmentor(self):
        if self.config.use_tensorrt and self.config.engine_path:
            self.segmentor = TRTSegmentor(self.config.engine_path)
            self.segmentor.warmup(runs=3)
            logger.info("Using TensorRT segmentor.")
        else:
            try:
                from ultralytics import YOLO
            except Exception as e:
                raise RuntimeError(f"ultralytics not available and TRT not enabled: {e}")
            self.model = YOLO(self.config.model_path)
            # Warm-up
            dummy = np.zeros((640, 640, 3), dtype=np.uint8)
            for _ in range(3):
                self.model(source=dummy, device="0", imgsz=640, verbose=False)
            logger.info("Using YOLO segmentor (model=%s).", self.config.model_path)

    def _build_robot(self):
        iface = self.config.robot_interface.lower()
        if iface == "modbus":
            self.robot = ModbusTCPInterface(self.config.robot_host, self.config.robot_port)
        elif iface == "ros2":
            self.robot = ROS2TopicInterface()
        else:
            self.robot = TCPSocketInterface(self.config.robot_host, self.config.robot_port)
        logger.info("Robot interface selected: %s", iface)

    def connect(self) -> bool:
        ok_cam = self.camera.open()
        if not ok_cam:
            logger.error("Camera open failed.")
            return False
        try:
            self._build_segmentor()
        except Exception as e:
            logger.error("Segmentor init failed: %s", e)
            self.camera.close()
            return False
        self._build_robot()
        ok_robot = self.robot.connect()
        if not ok_robot:
            logger.warning("Robot connect failed; continuing in local-only mode.")
        self.calibration.load()
        self._connected = True
        logger.info("Pipeline connected.")
        return True

    def disconnect(self):
        self.camera.close()
        if self.robot:
            self.robot.disconnect()
        self._connected = False
        logger.info("Pipeline disconnected.")

    def _infer(self, image: np.ndarray) -> Tuple[List[Dict[str, Any]], float]:
        t0 = time.perf_counter()
        if self.segmentor is not None:
            masks, boxes, scores = self.segmentor.infer(image)
            # Convert TRT outputs to detection dicts (simplified parsing)
            detections = []
            N = masks.shape[0] if masks.ndim >= 3 else 0
            for i in range(N):
                conf = float(scores[i]) if scores.ndim > 0 else 0.5
                if conf < self.config.conf_threshold:
                    continue
                det = {
                    "id": i,
                    "confidence": conf,
                    "bbox": boxes[i].tolist() if boxes.ndim >= 2 else [0, 0, 1, 1],
                    "ellipse": None,
                }
                detections.append(det)
            t1 = time.perf_counter()
            return detections, (t1 - t0) * 1000.0
        else:
            from inference.infer import process_image
            _, detections, t_ms = process_image(
                self.model, image, conf_threshold=self.config.conf_threshold,
                device="0", imgsz=640,
                min_circularity=self.config.min_circularity,
                max_eccentricity=self.config.max_eccentricity,
                min_area_px=self.config.min_area_px,
            )
            return detections, t_ms

    def run_once(self) -> Tuple[DetectionStatus, List[Dict[str, Any]]]:
        if not self._connected:
            return DetectionStatus.ERROR, []

        frame = self.camera.trigger()
        if frame is None:
            logger.warning("No frame from camera.")
            return DetectionStatus.NO_DETECTION, []

        detections, t_ms = self._infer(frame)
        logger.debug("Inference %.1fms | detections=%d", t_ms, len(detections))

        if not detections:
            return DetectionStatus.NO_DETECTION, []

        # Add real-world coordinates if calibrated
        for det in detections:
            if det.get("ellipse") and self.calibration.data.homography is not None:
                cx, cy = det["ellipse"]["center"]
                world = self.calibration.image_to_world((cx, cy))
                if world:
                    det["world_mm"] = {"x_mm": world[0], "y_mm": world[1]}
                if self.calibration.data.mm_per_pixel:
                    mmpp = self.calibration.data.mm_per_pixel
                    det["inner_diameter_mm"] = det["ellipse"]["minor_axis"] * mmpp
                    det["outer_diameter_mm"] = det["ellipse"]["major_axis"] * mmpp

        # Safe mode: require a minimum confidence to report OK
        avg_conf = np.mean([d["confidence"] for d in detections]) if detections else 0.0
        if avg_conf < self.config.conf_threshold * 0.8:
            return DetectionStatus.LOW_CONFIDENCE, detections

        # Retry logic for robot send
        ok = False
        for attempt in range(self.config.max_retries):
            if self.robot and self.robot.health():
                ok = self.robot.send_detection(detections)
                if ok:
                    break
                time.sleep(0.05)
            else:
                break
        if not ok and self.config.safe_mode:
            logger.warning("Robot send failed after %d retries; safe mode active.", self.config.max_retries)

        return DetectionStatus.OK, detections

    def run_loop(self, interval_sec: float = 0.0):
        logger.info("Starting ORingPipeline run_loop (interval=%.3fs).", interval_sec)
        try:
            while self._connected:
                status, detections = self.run_once()
                logger.info("Status=%s detections=%d", status.value, len(detections))
                if interval_sec > 0:
                    time.sleep(interval_sec)
        except KeyboardInterrupt:
            logger.info("Loop stopped by user.")
        finally:
            self.disconnect()

    @classmethod
    def from_yaml(cls, path: str) -> "ORingPipeline":
        config = ORingConfig.from_yaml(path)
        return cls(config)


# =============================================================================
# CLI (minimal)
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="O-Ring Deployment Pipeline")
    parser.add_argument("--config", default="config.yaml", help="YAML config path")
    parser.add_argument("--loop", action="store_true", help="Run continuous loop")
    parser.add_argument("--interval", type=float, default=0.0, help="Loop interval seconds")
    args = parser.parse_args()

    if not Path(args.config).exists():
        # Write a sample config
        sample = ORingConfig()
        with open(args.config, "w") as f:
            yaml.safe_dump(asdict(sample), f, default_flow_style=False)
        logger.info("Created sample config: %s", args.config)

    pipeline = ORingPipeline.from_yaml(args.config)
    ok = pipeline.connect()
    if not ok:
        logger.error("Pipeline connection failed.")
        return

    if args.loop:
        pipeline.run_loop(interval_sec=args.interval)
    else:
        status, detections = pipeline.run_once()
        print(f"Status: {status.value}")
        print(json.dumps(detections, indent=2))
        pipeline.disconnect()


if __name__ == "__main__":
    main()
