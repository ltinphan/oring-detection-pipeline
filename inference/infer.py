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
"""

import argparse
import cv2
import json
import numpy as np
import os
import time
from pathlib import Path
from ultralytics import YOLO
from collections import defaultdict


# =============================================================================
# CONFIGURATION
# =============================================================================

# Quality filters
MIN_CIRCULARITY = 0.65      # Reject if too irregular
MAX_ECCENTRICITY = 2.0      # major/minor axis ratio threshold
MIN_AREA_PX = 100           # Minimum mask area in pixels

# Visualization colors
COLOR_MASK = (0, 255, 0)      # Green masks
COLOR_ELLIPSE = (0, 0, 255)   # Red ellipses
COLOR_CENTER = (255, 0, 0)    # Blue center dot
FONT = cv2.FONT_HERSHEY_SIMPLEX


# =============================================================================
# CORE FUNCTIONS
# =============================================================================

def fit_ellipse_from_mask(mask, min_area=MIN_AREA_PX):
    """
    Fit ellipse to binary mask. Return geometry dict or None if invalid.
    """
    # Ensure binary
    binary = (mask > 127).astype(np.uint8)
    
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    
    # Use largest contour
    contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(contour)
    
    if area < min_area:
        return None
    
    if len(contour) < 5:
        return None
    
    # Fit ellipse
    ellipse = cv2.fitEllipse(contour)
    (cx, cy), (MA, ma), angle = ellipse
    
    # Quality metrics
    perimeter = cv2.arcLength(contour, True)
    circularity = (4 * np.pi * area) / (perimeter ** 2) if perimeter > 0 else 0
    eccentricity = MA / ma if ma > 0 else float('inf')
    
    # Filter
    if circularity < MIN_CIRCULARITY:
        return None
    if eccentricity > MAX_ECCENTRICITY:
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


def process_image(model, image_path, conf_threshold=0.5, device='0', imgsz=640):
    """
    Run inference on a single image and extract ring geometries.
    
    Returns:
        result_img: annotated image (or original if no annotations)
        detections: list of detection dicts
        inference_time_ms: float
    """
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Cannot read image: {image_path}")
    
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
    
    result = results[0]  # Single image
    
    detections = []
    
    if result.masks is None:
        # No detections
        return img.copy(), [], inference_time_ms
    
    masks = result.masks.data.cpu().numpy()  # (N, H, W)
    boxes = result.boxes.xyxy.cpu().numpy()   # (N, 4)
    confs = result.boxes.conf.cpu().numpy()     # (N,)
    
    for i, mask in enumerate(masks):
        # Resize mask to original image size
        mask_resized = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
        
        # Threshold to binary
        mask_binary = (mask_resized > 0.5).astype(np.uint8) * 255
        
        # Ellipse fit
        ellipse = fit_ellipse_from_mask(mask_binary)
        if ellipse is None:
            continue
        
        detection = {
            'id': i,
            'confidence': float(confs[i]),
            'bbox': [float(v) for v in boxes[i]],
            'ellipse': ellipse,
            'inner_diameter_mm': None,  # Fill if calibrated
            'outer_diameter_mm': None,
        }
        detections.append(detection)
    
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
            # Fit ellipse from mask contour (redraw cleanly)
            # For visualization, use the ellipse params directly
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
    
    # Summary text
    summary = f"Detected: {len(detections)} rings"
    cv2.putText(vis, summary, (10, 30), FONT, 0.7, (255, 255, 255), 2)
    
    return vis


def save_results(detections, output_dir, base_name):
    """Save detection results as JSON and text."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # JSON
    json_path = output_dir / f"{base_name}.json"
    with open(json_path, 'w') as f:
        json.dump(detections, f, indent=2)
    
    # CSV-like text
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


def process_directory(model, input_dir, output_dir, conf=0.5, device='0', imgsz=640, visualize=True):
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
        
        img, detections, t_ms = process_image(model, img_path, conf, device, imgsz)
        
        total_time += t_ms
        total_rings += len(detections)
        
        # Save annotated image
        if visualize:
            vis = visualize_detections(img, detections)
            vis_path = Path(output_dir) / f"{img_path.stem}_vis.jpg"
            cv2.imwrite(str(vis_path), vis)
        
        # Save results
        save_results(detections, output_dir, img_path.stem)
        
        print(f"{len(detections)} rings, {t_ms:.1f}ms")
    
    avg_time = total_time / len(image_paths)
    print(f"\n{'='*50}")
    print(f"  Done! Processed {len(image_paths)} images")
    print(f"  Total rings detected: {total_rings}")
    print(f"  Avg inference time: {avg_time:.1f}ms ({1000/avg_time:.1f} FPS)")
    print(f"  Output: {output_dir}")
    print(f"{'='*50}")


def process_video(model, source, output_dir, conf=0.5, device='0', imgsz=640, visualize=True):
    """Process webcam or video file in real-time."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Open capture
    if source == '0' or source.isdigit():
        cap = cv2.VideoCapture(int(source))
        source_name = f"webcam_{source}"
    else:
        cap = cv2.VideoCapture(source)
        source_name = Path(source).stem
    
    if not cap.isOpened():
        raise ValueError(f"Cannot open video source: {source}")
    
    # Video writer (optional)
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
    
    frame_count = 0
    total_rings = 0
    total_time = 0
    
    print(f"Streaming... Press 'q' to quit")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        img, detections, t_ms = process_image(model, frame, conf, device, imgsz)
        
        total_time += t_ms
        total_rings += len(detections)
        frame_count += 1
        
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
    args = parser.parse_args()
    
    print("=" * 60)
    print("  O-Ring Detection Inference")
    print(f"  Model: {args.model}")
    print(f"  Input: {args.input}")
    print("=" * 60)
    
    # Load model
    print("Loading model...")
    model = YOLO(args.model)
    print(f"  Model loaded: {args.model}")
    
    input_path = Path(args.input)
    visualize = not args.no_visualize
    
    if args.input == '0' or args.input.isdigit():
        # Webcam
        process_video(model, args.input, args.output, args.conf, args.device, args.imgsz, visualize)
    elif input_path.is_dir():
        # Directory of images
        process_directory(model, input_path, args.output, args.conf, args.device, args.imgsz, visualize)
    elif input_path.suffix.lower() in {'.mp4', '.avi', '.mov', '.mkv'}:
        # Video file
        process_video(model, str(input_path), args.output, args.conf, args.device, args.imgsz, visualize)
    else:
        # Single image
        print(f"Processing single image: {input_path}")
        img, detections, t_ms = process_image(model, input_path, args.conf, args.device, args.imgsz)
        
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
