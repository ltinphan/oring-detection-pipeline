#!/usr/bin/env python3
"""
Synthetic Data → YOLO Segmentation Dataset Converter
======================================================
Converts Blender-generated instance masks into YOLO segmentation format.

Input:
    data/raw/scene_XXXXX.png          (RGB image)
    data/raw/scene_XXXXX_mask.png     (grayscale instance mask)
    data/raw/scene_XXXXX.json         (metadata)

Output:
    data/processed/
        dataset.yaml
        images/train/  images/val/
        labels/train/  labels/val/
        (each label .txt has: class_idx x1 y1 x2 y2 ... polygon)

Usage:
    python scripts/prepare_yolo_dataset.py --raw data/raw --output data/processed --split 0.8
"""

import argparse
import cv2
import json
import numpy as np
import os
import shutil
import sys
from pathlib import Path
from sklearn.model_selection import train_test_split


def parse_instance_mask(mask_path):
    """
    Parse a grayscale instance mask into individual binary masks.
    Returns list of (instance_id, binary_mask).
    """
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"Could not read mask: {mask_path}")

    # Round to nearest integer to handle antialiased edge intermediate values
    mask = np.rint(mask).astype(np.uint8)

    # Get unique instance IDs (excluding background=0)
    unique_ids = np.unique(mask)
    unique_ids = unique_ids[unique_ids != 0]

    # Collision guard: grayscale only leaves 254 non-zero IDs
    if len(unique_ids) > 254:
        raise ValueError(
            f"Mask contains {len(unique_ids)} instances (>254). "
            "Grayscale collision risk — use a multi-channel encoding."
        )

    masks = []
    for uid in unique_ids:
        binary = (mask == uid).astype(np.uint8) * 255
        masks.append((int(uid), binary))

    return masks, mask.shape


def resample_contour(contour, n_points=16):
    """Resample a closed contour to N evenly-spaced points."""
    pts = contour.reshape(-1, 2).astype(np.float32)
    n = len(pts)
    if n == 0:
        return None

    # Segment lengths (closed loop)
    next_pts = np.roll(pts, -1, axis=0)
    diffs = next_pts - pts
    dists = np.sqrt((diffs ** 2).sum(axis=1))
    cumdist = np.concatenate(([0.0], np.cumsum(dists)))
    total = cumdist[-1]
    if total < 1e-6:
        return None

    targets = np.linspace(0, total, n_points, endpoint=False)
    resampled = []
    for t in targets:
        idx = int(np.searchsorted(cumdist, t)) - 1
        idx = max(0, min(idx, n - 1))
        seg_len = dists[idx]
        if seg_len <= 0:
            resampled.append(pts[idx])
        else:
            alpha = (t - cumdist[idx]) / seg_len
            next_idx = (idx + 1) % n
            pt = pts[idx] * (1 - alpha) + pts[next_idx] * alpha
            resampled.append(pt)

    return np.array(resampled, dtype=np.float32).reshape(-1, 1, 2)


def is_self_intersecting(poly):
    """Check if a polygon self-intersects (simple O(n²) test)."""
    pts = np.array(poly)
    n = len(pts)
    if n < 4:
        return False

    EPS = 1e-9

    def orient(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def on_segment(a, b, c):
        return (min(a[0], b[0]) - EPS <= c[0] <= max(a[0], b[0]) + EPS and
                min(a[1], b[1]) - EPS <= c[1] <= max(a[1], b[1]) + EPS)

    def segments_intersect(p1, p2, q1, q2):
        o1 = orient(p1, p2, q1)
        o2 = orient(p1, p2, q2)
        o3 = orient(q1, q2, p1)
        o4 = orient(q1, q2, p2)
        if abs(o1) < EPS and on_segment(p1, p2, q1):
            return True
        if abs(o2) < EPS and on_segment(p1, p2, q2):
            return True
        if abs(o3) < EPS and on_segment(q1, q2, p1):
            return True
        if abs(o4) < EPS and on_segment(q1, q2, p2):
            return True
        return (o1 > EPS) != (o2 > EPS) and (o3 > EPS) != (o4 > EPS)

    for i in range(n):
        a1 = pts[i]
        a2 = pts[(i + 1) % n]
        for j in range(i + 2, n):
            if j == (i - 1 + n) % n:
                continue
            b1 = pts[j]
            b2 = pts[(j + 1) % n]
            if segments_intersect(a1, a2, b1, b2):
                return True
    return False


def mask_to_yolo_polygon(binary_mask, epsilon_factor=0.005, min_area=50):
    """
    Convert a binary mask into a YOLO polygon string.
    Uses contour approximation to reduce vertex count.
    Returns: list of (x_norm, y_norm) tuples or None if invalid.
    """
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    # Use largest contour
    contour = max(contours, key=cv2.contourArea)

    # Filter very small blobs (noise)
    area = cv2.contourArea(contour)
    h, w = binary_mask.shape
    min_area_pixels = min_area * h * w if (min_area is not None and min_area < 1) else min_area
    if area < min_area_pixels:
        return None

    # Approximate polygon
    epsilon = epsilon_factor * cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, epsilon, True)

    # Fallback: resample to 16 points if too few vertices
    if len(approx) < 8:
        approx = resample_contour(contour, n_points=16)
        if approx is None:
            return None

    # Fallback: convex hull if self-intersecting
    if is_self_intersecting(approx.reshape(-1, 2)):
        approx = cv2.convexHull(contour)

    # Ensure at least 3 points
    if len(approx) < 3:
        return None

    # Normalize to [0, 1]
    points = []
    for pt in approx.reshape(-1, 2):
        x_norm = pt[0] / w
        y_norm = pt[1] / h
        # Bounds check warning before clamping
        if x_norm < -0.001 or x_norm > 1.001 or y_norm < -0.001 or y_norm > 1.001:
            print(
                f"  Warning: polygon coordinate out of bounds: ({x_norm:.4f}, {y_norm:.4f})",
                file=sys.stderr,
            )
        # Clamp
        x_norm = max(0.0, min(1.0, x_norm))
        y_norm = max(0.0, min(1.0, y_norm))
        points.append((x_norm, y_norm))

    return points


def convert_scene(image_path, mask_path, output_label_path, min_area=50):
    """Convert one scene's mask to YOLO label file."""
    masks, (h, w) = parse_instance_mask(mask_path)

    lines = []
    class_id = 0  # Single class: O-Ring

    for instance_id, binary_mask in masks:
        polygon = mask_to_yolo_polygon(binary_mask, min_area=min_area)
        if polygon is None:
            continue

        # YOLO format: class_id x1 y1 x2 y2 ...
        coords = " ".join([f"{x:.6f} {y:.6f}" for x, y in polygon])
        lines.append(f"{class_id} {coords}")

    if lines:
        with open(output_label_path, "w") as f:
            f.write("\n".join(lines) + "\n")
        return len(lines)
    else:
        return 0


def count_instances_for_path(image_path, raw_dir):
    """Count rings in a scene for stratification."""
    base_name = image_path.stem
    mask_path = raw_dir / f"{base_name}_mask.png"
    if not mask_path.exists():
        return 0
    masks, _ = parse_instance_mask(mask_path)
    return len(masks)


def build_dataset(raw_dir, output_dir, train_split=0.8, seed=42, min_area=50):
    """Build complete YOLO dataset from raw synthetic data."""
    raw_dir = Path(raw_dir)
    output_dir = Path(output_dir)

    # Find all scenes
    image_paths = sorted(raw_dir.glob("scene_*.png"))
    # Exclude masks
    image_paths = [p for p in image_paths if not p.name.endswith("_mask.png")]

    print(f"Found {len(image_paths)} scenes in {raw_dir}")

    if len(image_paths) == 0:
        print("No scenes found. Did you run the Blender generator?")
        return

    # Stratified split by ring-count bucket
    def bucket_label(n):
        if n <= 5:
            return "sparse"
        elif n <= 15:
            return "medium"
        else:
            return "dense"

    buckets = [bucket_label(count_instances_for_path(p, raw_dir)) for p in image_paths]

    # Fallback to plain split if any bucket has <2 samples
    try:
        train_paths, val_paths = train_test_split(
            image_paths, train_size=train_split, random_state=seed, stratify=buckets
        )
    except ValueError as e:
        print(f"  Stratified split failed ({e}), falling back to random split.")
        train_paths, val_paths = train_test_split(
            image_paths, train_size=train_split, random_state=seed
        )

    # Prepare directories
    splits = {
        "train": train_paths,
        "val": val_paths,
    }

    (output_dir / "images" / "train").mkdir(parents=True, exist_ok=True)
    (output_dir / "images" / "val").mkdir(parents=True, exist_ok=True)
    (output_dir / "labels" / "train").mkdir(parents=True, exist_ok=True)
    (output_dir / "labels" / "val").mkdir(parents=True, exist_ok=True)

    total_objects = 0
    total_images = 0

    for split_name, paths in splits.items():
        split_objects = 0
        for img_path in paths:
            base_name = img_path.stem  # e.g., scene_00000
            mask_path = raw_dir / f"{base_name}_mask.png"

            if not mask_path.exists():
                print(f"  Warning: mask not found for {base_name}, skipping")
                continue

            # Copy image
            dst_img = output_dir / "images" / split_name / img_path.name
            shutil.copy2(img_path, dst_img)

            # Generate label
            dst_label = output_dir / "labels" / split_name / f"{base_name}.txt"
            num_objects = convert_scene(img_path, mask_path, dst_label, min_area=min_area)

            if num_objects == 0:
                # Remove empty image or label
                if dst_label.exists():
                    dst_label.unlink()
                print(f"  Warning: no valid objects in {base_name}")
            else:
                split_objects += num_objects
                total_images += 1

        print(f"  {split_name}: {len(paths)} images, {split_objects} objects")
        total_objects += split_objects

    # Write dataset.yaml
    yaml_path = output_dir / "dataset.yaml"
    abs_path = output_dir.resolve()
    yaml_content = f"""# YOLO Dataset Configuration
path: {abs_path}  # dataset root absolute path
train: images/train
val: images/val

# Classes
names:
  0: o-ring

# Optional: number of classes
nc: 1
"""
    with open(yaml_path, "w") as f:
        f.write(yaml_content)

    print(f"\n{'='*60}")
    print(f"Dataset prepared at: {output_dir}")
    print(f"  Total images: {total_images}")
    print(f"  Total objects: {total_objects}")
    print(f"  Train images: {len(train_paths)}")
    print(f"  Val images: {len(val_paths)}")
    print(f"  Config: {yaml_path}")
    print(f"{'='*60}")


def main():
    parser = argparse.ArgumentParser(description="Prepare YOLO dataset from synthetic data")
    parser.add_argument("--raw", default="data/raw", help="Raw synthetic data directory")
    parser.add_argument("--output", default="data/processed", help="Output dataset directory")
    parser.add_argument("--split", type=float, default=0.8, help="Train split ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--min-area",
        type=float,
        default=50,
        help="Minimum object area in pixels (absolute) or fraction of image area if <1",
    )
    args = parser.parse_args()

    build_dataset(args.raw, args.output, args.split, args.seed, min_area=args.min_area)


if __name__ == "__main__":
    main()
