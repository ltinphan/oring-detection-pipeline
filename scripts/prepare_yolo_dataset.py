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
    
    # Get unique instance IDs (excluding background=0)
    unique_ids = np.unique(mask)
    unique_ids = unique_ids[unique_ids != 0]
    
    masks = []
    for uid in unique_ids:
        binary = (mask == uid).astype(np.uint8) * 255
        masks.append((int(uid), binary))
    
    return masks, mask.shape


def mask_to_yolo_polygon(binary_mask, epsilon_factor=0.005):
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
    if area < 50:  # pixels
        return None
    
    # Approximate polygon
    epsilon = epsilon_factor * cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, epsilon, True)
    
    # Ensure at least 3 points
    if len(approx) < 3:
        return None
    
    # Normalize to [0, 1]
    points = []
    for pt in approx.reshape(-1, 2):
        x_norm = pt[0] / w
        y_norm = pt[1] / h
        # Clamp
        x_norm = max(0.0, min(1.0, x_norm))
        y_norm = max(0.0, min(1.0, y_norm))
        points.append((x_norm, y_norm))
    
    return points


def convert_scene(image_path, mask_path, output_label_path):
    """Convert one scene's mask to YOLO label file."""
    masks, (h, w) = parse_instance_mask(mask_path)
    
    lines = []
    class_id = 0  # Single class: O-Ring
    
    for instance_id, binary_mask in masks:
        polygon = mask_to_yolo_polygon(binary_mask)
        if polygon is None:
            continue
        
        # YOLO format: class_id x1 y1 x2 y2 ...
        coords = " ".join([f"{x:.6f} {y:.6f}" for x, y in polygon])
        lines.append(f"{class_id} {coords}")
    
    if lines:
        with open(output_label_path, 'w') as f:
            f.write("\n".join(lines) + "\n")
        return len(lines)
    else:
        return 0


def build_dataset(raw_dir, output_dir, train_split=0.8, seed=42):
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
    
    # Split
    train_paths, val_paths = train_test_split(
        image_paths, train_size=train_split, random_state=seed
    )
    
    # Prepare directories
    splits = {
        'train': train_paths,
        'val': val_paths,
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
            num_objects = convert_scene(img_path, mask_path, dst_label)
            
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
    with open(yaml_path, 'w') as f:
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
    args = parser.parse_args()
    
    build_dataset(args.raw, args.output, args.split, args.seed)


if __name__ == "__main__":
    main()
