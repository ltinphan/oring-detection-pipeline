#!/usr/bin/env python3
"""
O-Ring Inference with Ellipse Post-Processing
==============================================
Runs YOLO segmentation on images/video and extracts precise ring geometry
via ellipse fitting on predicted masks.

Usage:
    # Single image
    python inference/infer.py --model models/runs/oring-seg/weights/best.pt --input test.jpg --output results/

    # Webcam / video
    python inference/infer.py --model best.pt --input 0 --output results/ --visualize

    # With TensorRT
    python inference/infer.py --model best.engine --input test.jpg --output results/

Features:
    - Instance segmentation (separates overlapping rings)
    - Ellipse fitting for center, major/minor axis, orientation
    - Circularity filtering to reject false positives
    - Batch processing of images
    - Real-time webcam support
    - Visualization with overlays
    - Temporal tracking (SORT) for consistent IDs across frames
    - Producer-consumer threading for real-time performance
    - Warm-up runs before timing
"""

import argparse
import cv2
import json
import numpy as np
import os
import time
import threading
import queue
from pathlib import Path
from ultralytics import YOLO
from collections import defaultdict

try:
    import torch
except Exception:
    torch = None


# =============================================================================
# CONFIGURATION
# =============================================================================

# Visualization colors
COLOR_MASK = (0, 255, 0)      # Green masks
COLOR_ELLIPSE = (0, 0, 255)   # Red ellipses
COLOR_CENTER = (255, 0, 0)    # Blue center dot
FONT = cv2.FONT_HERSHEY_SIMPLEX


# =============================================================================
# SORT TRACKER (lightweight, no heavy external deps)
# =============================================================================

try:
    from filterpy.kalman import KalmanFilter
    _FILTERPY = True
except Exception:
    _FILTERPY = False


class _SimpleKalman:
    """Minimal constant-velocity Kalman filter for 2D centroid tracking."""
    def __init__(self, dt=1.0):
        self.dt = dt
        self.x = np.zeros((4, 1), dtype=np.float32)   # [x, y, vx, vy]
        self.P = np.eye(4, dtype=np.float32) * 10.0
        self.F = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ], dtype=np.float32)
        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ], dtype=np.float32)
        self.Q = np.eye(4, dtype=np.float32) * 0.01
        self.R = np.eye(2, dtype=np.float32) * 1.0

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x[:2].reshape(-1)

    def update(self, z):
        z = np.asarray(z, dtype=np.float32).reshape(2, 1)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4, dtype=np.float32) - K @ self.H) @ self.P
        return self.x[:2].reshape(-1)


class SortTracker:
    """SORT-like multi-object tracker for O-ring centroids."""
    def __init__(self, max_age=5, min_hits=2, iou_threshold=0.3):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trackers = []
        self.frame_count = 0
        self._id_count = 0

    @staticmethod
    def _iou(bb1, bb2):
        x1 = max(bb1[0], bb2[0]); y1 = max(bb1[1], bb2[1])
        x2 = min(bb1[2], bb2[2]); y2 = min(bb1[3], bb2[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        a1 = (bb1[2] - bb1[0]) * (bb1[3] - bb1[1])
        a2 = (bb2[2] - bb2[0]) * (bb2[3] - bb2[1])
        union = a1 + a2 - inter
        return inter / union if union > 0 else 0.0

    def update(self, detections):
        """
        detections: list of dicts with 'bbox' [x1,y1,x2,y2]
        Returns: list of dicts with added 'track_id'
        """
        self.frame_count += 1
        # Predict existing trackers
        for trk in self.trackers:
            trk['kf'].predict()
            trk['age'] += 1

        # Match detections to trackers by IoU
        dets = detections
        trks = self.trackers
        if len(trks) == 0:
            matched = []
            unmatched_dets = list(range(len(dets)))
        else:
            iou_matrix = np.zeros((len(dets), len(trks)), dtype=np.float32)
            for i, det in enumerate(dets):
                for j, trk in enumerate(trks):
                    iou_matrix[i, j] = self._iou(det['bbox'], trk['bbox'])
            matched = []
            unmatched_dets = list(range(len(dets)))
            unmatched_trks = list(range(len(trks)))
            if iou_matrix.size > 0:
                # Greedy matching by IoU
                while True:
                    max_idx = np.unravel_index(np.argmax(iou_matrix), iou_matrix.shape)
                    if iou_matrix[max_idx] < self.iou_threshold:
                        break
                    i, j = max_idx
                    matched.append((i, j))
                    unmatched_dets.remove(i)
                    unmatched_trks.remove(j)
                    iou_matrix[i, :] = -1
                    iou_matrix[:, j] = -1

        # Update matched trackers
        for i, j in matched:
            det = dets[i]
            trk = trks[j]
            cx = (det['bbox'][0] + det['bbox'][2]) / 2.0
            cy = (det['bbox'][1] + det['bbox'][3]) / 2.0
            trk['kf'].update([cx, cy])
            trk['bbox'] = det['bbox']
            trk['hits'] += 1
            trk['age'] = 0
            det['track_id'] = trk['id']

        # Create new trackers for unmatched detections
        for i in unmatched_dets:
            det = dets[i]
            cx = (det['bbox'][0] + det['bbox'][2]) / 2.0
            cy = (det['bbox'][1] + det['bbox'][3]) / 2.0
            kf = KalmanFilter(dim_x=4, dim_z=2) if _FILTERPY else _SimpleKalman()
            if _FILTERPY:
                kf.F = np.array([
                    [1, 0, 1, 0],
                    [0, 1, 0, 1],
                    [0, 0, 1, 0],
                    [0, 0, 0, 1]
                ], dtype=np.float32)
                kf.H = np.array([
                    [1, 0, 0, 0],
                    [0, 1, 0, 0]
                ], dtype=np.float32)
                kf.x = np.array([[cx], [cy], [0], [0]], dtype=np.float32)
                kf.P *= 10.0
            else:
                kf.x = np.array([[cx], [cy], [0], [0]], dtype=np.float32)
            self._id_count += 1
            trk = {
                'id': self._id_count,
                'kf': kf,
                'bbox': det['bbox'],
                'hits': 1,
                'age': 0,
            }
            self.trackers.append(trk)
            det['track_id'] = trk['id']

        # Remove dead trackers
        self.trackers = [t for t in self.trackers if t['age'] <= self.max_age]

        # For unmatched detections after filtering by min_hits, keep IDs
        # (SORT typically only outputs after min_hits; here we keep IDs for all)
        return dets


# =============================================================================
# CORE FUNCTIONS
# =============================================================================

def fit_ellipse_from_mask(mask, min_area, min_circularity, max_eccentricity):
    """
    Fit ellipse to binary mask. Return geometry dict or None if invalid.
    """
    binary = (mask > 127).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(contour)
    if area < min_area:
        return None
    if len(contour) < 5:
        return None
    ellipse = cv2.fitEllipse(contour)
    (cx, cy), (MA, ma), angle = ellipse
    perimeter = cv2.arcLength(contour, True)
    circularity = (4 * np.pi * area) / (perimeter ** 2) if perimeter > 0 else 0
    eccentricity = MA / ma if ma > 0 else float('inf')
    if circularity < min_circularity:
        return None
    if eccentricity > max_eccentricity:
        return None
    return {
        'center': (float(cx), float(cy)),
        'center_int': (int(round(cx)), int(round(cy))),
        'major_axis': float(MA),
        'minor_axis': float(ma),
        'angle': float(angle),
        'circularity': float(circularity),
        'eccentricity': float(eccentricity),
        'area_px': float(area),
    }


def batch_fit_ellipses(masks, min_area, min_circularity, max_eccentricity):
    """
    Vectorized-style processing of multiple masks.
    masks: np.ndarray (N, H, W) uint8 or bool
    Returns: list of ellipse dicts or None per mask
    """
    results = []
    for mask in masks:
        results.append(fit_ellipse_from_mask(mask, min_area, min_circularity, max_eccentricity))
    return results


def process_image(model, image_path, conf_threshold=0.5, device='0', imgsz=640,
                  min_circularity=0.78, max_eccentricity=1.4, min_area_px=100,
                  tracker=None):
    """
    Run inference on a single image and extract ring geometries.

    Returns:
        result_img: annotated image (or original if no annotations)
        detections: list of detection dicts
        inference_time_ms: float
    """
    if isinstance(image_path, (str, Path)):
        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError(f"Cannot read image: {image_path}")
    else:
        img = image_path.copy()

    h, w = img.shape[:2]

    # Inference
    t0 = time.perf_counter()
    results = model(
        source=img,
        conf=conf_threshold,
        device=device,
        imgsz=imgsz,
        verbose=False,
    )
    t1 = time.perf_counter()
    inference_time_ms = (t1 - t0) * 1000

    result = results[0]
    detections = []

    if result.masks is None:
        return img.copy(), [], inference_time_ms

    # Pre-allocated, synchronous tensor transfer in one shot
    masks_tensor = result.masks.data          # (N, Hm, Wm)
    boxes_tensor = result.boxes.xyxy        # (N, 4)
    confs_tensor = result.boxes.conf        # (N,)

    # Move to CPU once
    masks_np = masks_tensor.cpu().numpy()
    boxes_np = boxes_tensor.cpu().numpy()
    confs_np = confs_tensor.cpu().numpy()

    # Batch resize masks with INTER_NEAREST to preserve hard boundaries
    N = masks_np.shape[0]
    if N > 0:
        # Vectorized resize using nearest-neighbor
        masks_resized = np.zeros((N, h, w), dtype=masks_np.dtype)
        for i in range(N):
            masks_resized[i] = cv2.resize(masks_np[i], (w, h), interpolation=cv2.INTER_NEAREST)
        masks_binary = (masks_resized > 0.5).astype(np.uint8) * 255
        ellipses = batch_fit_ellipses(masks_binary, min_area_px, min_circularity, max_eccentricity)
    else:
        ellipses = []

    for i, ellipse in enumerate(ellipses):
        if ellipse is None:
            continue
        detection = {
            'id': i,
            'confidence': float(confs_np[i]),
            'bbox': [float(v) for v in boxes_np[i]],
            'ellipse': ellipse,
            'inner_diameter_mm': None,
            'outer_diameter_mm': None,
        }
        detections.append(detection)

    if tracker is not None:
        detections = tracker.update(detections)
        for det in detections:
            det['id'] = det.get('track_id', det['id'])

    return img, detections, inference_time_ms


def visualize_detections(img, detections, draw_mask=True, draw_ellipse=True,
                          draw_center=True, draw_text=True):
    """
    Draw masks, ellipses, centers, and text labels on image.
    Returns annotated image.
    """
    vis = img.copy()
    for det in detections:
        center = det['ellipse']['center_int']
        if draw_ellipse:
            cv2.ellipse(
                vis,
                center,
                (int(det['ellipse']['major_axis'] / 2), int(det['ellipse']['minor_axis'] / 2)),
                det['ellipse']['angle'],
                0, 360,
                COLOR_ELLIPSE,
                2
            )
        if draw_center:
            cv2.circle(vis, center, 4, COLOR_CENTER, -1)
        if draw_text:
            label = f"#{det['id']} {det['confidence']:.2f}"
            cv2.putText(vis, label, (center[0] + 10, center[1] - 10),
                        FONT, 0.5, COLOR_ELLIPSE, 2)
    summary = f"Detected: {len(detections)} rings"
    cv2.putText(vis, summary, (10, 30), FONT, 0.7, (255, 255, 255), 2)
    return vis


def save_results(detections, output_dir, base_name):
    """Save detection results as JSON and text."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{base_name}.json"
    with open(json_path, 'w') as f:
        json.dump(detections, f, indent=2)
    txt_path = output_dir / f"{base_name}.txt"
    with open(txt_path, 'w') as f:
        f.write("id,cx,cy,major_axis,minor_axis,angle,circularity,confidence\n")
        for d in detections:
            e = d['ellipse']
            f.write(f"{d['id']},{e['center'][0]:.2f},{e['center'][1]:.2f},"
                    f"{e['major_axis']:.2f},{e['minor_axis']:.2f},"
                    f"{e['angle']:.2f},{e['circularity']:.4f},"
                    f"{d['confidence']:.4f}\n")
    return json_path, txt_path


def process_directory(model, input_dir, output_dir, conf=0.5, device='0', imgsz=640,
                      visualize=True, min_circularity=0.78, max_eccentricity=1.4,
                      min_area_px=100):
    """Process all images in a directory."""
    input_dir = Path(input_dir)
    image_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
    image_paths = [p for p in input_dir.iterdir() if p.suffix.lower() in image_exts]
    if not image_paths:
        print(f"No images found in {input_dir}")
        return
    print(f"Processing {len(image_paths)} images...")
    total_time = 0
    total_rings = 0
    for img_path in sorted(image_paths):
        print(f"  {img_path.name} ...", end=" ", flush=True)
        img, detections, t_ms = process_image(
            model, img_path, conf, device, imgsz,
            min_circularity, max_eccentricity, min_area_px
        )
        total_time += t_ms
        total_rings += len(detections)
        if visualize:
            vis = visualize_detections(img, detections)
            vis_path = Path(output_dir) / f"{img_path.stem}_vis.jpg"
            cv2.imwrite(str(vis_path), vis)
        save_results(detections, output_dir, img_path.stem)
        print(f"{len(detections)} rings, {t_ms:.1f}ms")
    avg_time = total_time / len(image_paths)
    print(f"\n{'='*50}")
    print(f"  Done! Processed {len(image_paths)} images")
    print(f"  Total rings detected: {total_rings}")
    print(f"  Avg inference time: {avg_time:.1f}ms ({1000/avg_time:.1f} FPS)")
    print(f"  Output: {output_dir}")
    print(f"{'='*50}")


def process_video(model, source, output_dir, conf=0.5, device='0', imgsz=640,
                  visualize=True, min_circularity=0.78, max_eccentricity=1.4,
                  min_area_px=100, use_threading=True):
    """Process webcam or video file with optional producer-consumer threading."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if source == '0' or source.isdigit():
        cap = cv2.VideoCapture(int(source))
        source_name = f"webcam_{source}"
    else:
        cap = cv2.VideoCapture(source)
        source_name = Path(source).stem

    if not cap.isOpened():
        raise ValueError(f"Cannot open video source: {source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_video = None
    if visualize:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out_video = cv2.VideoWriter(
            str(output_dir / f"{source_name}_output.mp4"),
            fourcc, fps, (w, h)
        )

    tracker = SortTracker(max_age=5, min_hits=2)
    frame_count = 0
    total_rings = 0
    total_time = 0

    if use_threading:
        # Producer-consumer threading: inference thread pushes results, vis thread consumes
        result_queue = queue.Queue(maxsize=2)
        stop_event = threading.Event()
        inference_thread_exception = []

        def inference_loop():
            try:
                while not stop_event.is_set():
                    ret, frame = cap.read()
                    if not ret:
                        result_queue.put((None, None, None))
                        break
                    img, detections, t_ms = process_image(
                        model, frame, conf, device, imgsz,
                        min_circularity, max_eccentricity, min_area_px,
                        tracker=tracker
                    )
                    try:
                        result_queue.put((img, detections, t_ms), timeout=0.5)
                    except queue.Full:
                        pass  # drop frame if consumer is behind
            except Exception as e:
                inference_thread_exception.append(e)
                result_queue.put((None, None, None))

        inf_thread = threading.Thread(target=inference_loop, daemon=True)
        inf_thread.start()
        print(f"Streaming (threaded)... Press 'q' to quit")
        while True:
            item = result_queue.get()
            if item[0] is None:
                break
            img, detections, t_ms = item
            frame_count += 1
            total_rings += len(detections)
            total_time += t_ms
            if visualize:
                vis = visualize_detections(img, detections)
                cv2.imshow("O-Ring Detection", vis)
                if out_video:
                    out_video.write(vis)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    stop_event.set()
                    break
        stop_event.set()
        inf_thread.join(timeout=2.0)
        cap.release()
        if out_video:
            out_video.release()
        cv2.destroyAllWindows()
        if inference_thread_exception:
            raise inference_thread_exception[0]
    else:
        print(f"Streaming... Press 'q' to quit")
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            img, detections, t_ms = process_image(
                model, frame, conf, device, imgsz,
                min_circularity, max_eccentricity, min_area_px,
                tracker=tracker
            )
            frame_count += 1
            total_rings += len(detections)
            total_time += t_ms
            if visualize:
                vis = visualize_detections(img, detections)
                cv2.imshow("O-Ring Detection", vis)
                if out_video:
                    out_video.write(vis)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        cap.release()
        if out_video:
            out_video.release()
        cv2.destroyAllWindows()

    if frame_count > 0:
        avg_time = total_time / frame_count
        print(f"\n{'='*50}")
        print(f"  Done! Processed {frame_count} frames")
        print(f"  Avg rings/frame: {total_rings/frame_count:.1f}")
        print(f"  Avg inference: {avg_time:.1f}ms ({1000/avg_time:.1f} FPS)")
        print(f"{'='*50}")


def warmup(model, device='0', imgsz=640, runs=3):
    """Run warm-up inferences to stabilize GPU clocks and caches."""
    dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
    for _ in range(runs):
        _ = model(source=dummy, device=device, imgsz=imgsz, verbose=False)
    if hasattr(torch, 'cuda') and torch.cuda.is_available():
        torch.cuda.synchronize()


def main():
    parser = argparse.ArgumentParser(description="O-Ring Detection Inference")
    parser.add_argument("--model", required=True, help="Path to YOLO .pt or .engine file")
    parser.add_argument("--input", required=True,
                        help="Input: image path, directory path, video path, or '0' for webcam")
    parser.add_argument("--output", default="inference/results", help="Output directory")
    parser.add_argument("--conf", type=float, default=0.5, help="Confidence threshold")
    parser.add_argument("--device", default="0", help="Device: 0, 1, ... or 'cpu'")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--no-visualize", action="store_true", help="Skip visualization")
    parser.add_argument("--min-circularity", type=float, default=0.78,
                        help="Minimum circularity threshold (default 0.78)")
    parser.add_argument("--max-eccentricity", type=float, default=1.4,
                        help="Maximum eccentricity threshold (default 1.4)")
    parser.add_argument("--min-area", type=int, default=100,
                        help="Minimum mask area in pixels (default 100)")
    parser.add_argument("--no-threading", action="store_true",
                        help="Disable producer-consumer threading for video/webcam")
    parser.add_argument("--warmup-runs", type=int, default=3,
                        help="Number of warm-up runs before timing (default 3)")
    args = parser.parse_args()

    print("=" * 60)
    print("  O-Ring Detection Inference")
    print(f"  Model: {args.model}")
    print(f"  Input: {args.input}")
    print(f"  Circularity >= {args.min_circularity}")
    print(f"  Eccentricity <= {args.max_eccentricity}")
    print("=" * 60)

    print("Loading model...")
    model = YOLO(args.model)
    print(f"  Model loaded: {args.model}")

    if args.warmup_runs > 0:
        print(f"Warm-up ({args.warmup_runs} runs)...")
        warmup(model, args.device, args.imgsz, args.warmup_runs)
        print("  Warm-up complete.")

    input_path = Path(args.input)
    visualize = not args.no_visualize
    use_threading = not args.no_threading

    if args.input == '0' or args.input.isdigit():
        process_video(model, args.input, args.output, args.conf, args.device, args.imgsz,
                      visualize, args.min_circularity, args.max_eccentricity, args.min_area,
                      use_threading=use_threading)
    elif input_path.is_dir():
        process_directory(model, input_path, args.output, args.conf, args.device, args.imgsz,
                          visualize, args.min_circularity, args.max_eccentricity, args.min_area)
    elif input_path.suffix.lower() in {'.mp4', '.avi', '.mov', '.mkv'}:
        process_video(model, str(input_path), args.output, args.conf, args.device, args.imgsz,
                      visualize, args.min_circularity, args.max_eccentricity, args.min_area,
                      use_threading=use_threading)
    else:
        print(f"Processing single image: {input_path}")
        img, detections, t_ms = process_image(
            model, input_path, args.conf, args.device, args.imgsz,
            args.min_circularity, args.max_eccentricity, args.min_area
        )
        if visualize:
            vis = visualize_detections(img, detections)
            vis_path = Path(args.output) / f"{input_path.stem}_vis.jpg"
            vis_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(vis_path), vis)
            print(f"  Visualization saved: {vis_path}")
        json_path, txt_path = save_results(detections, args.output, input_path.stem)
        print(f"  Results JSON: {json_path}")
        print(f"  Results TXT:  {txt_path}")
        print(f"  Detected: {len(detections)} rings, {t_ms:.1f}ms")


if __name__ == "__main__":
    main()
