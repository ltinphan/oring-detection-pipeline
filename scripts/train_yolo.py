#!/usr/bin/env python3
"""
YOLO Segmentation Training Launcher
====================================
Trains YOLOv8-seg or YOLO11-seg on the synthetic O-Ring dataset.

Usage:
    python scripts/train_yolo.py --model yolo11s-seg.pt --data data/processed/dataset.yaml --epochs 100

Requirements:
    pip install ultralytics
"""

import argparse
import os
import yaml
from pathlib import Path
from ultralytics import YOLO


def train(args):
    """Launch training."""
    print("=" * 60)
    print("  YOLO Segmentation Training")
    print(f"  Model: {args.model}")
    print(f"  Data: {args.data}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch: {args.batch}")
    print(f"  Image size: {args.imgsz}")
    print(f"  Output: {args.project}/{args.name}")
    print("=" * 60)
    
    # Validate dataset YAML exists
    data_path = Path(args.data)
    if not data_path.exists():
        print(f"ERROR: Dataset config not found: {data_path}")
        print("Run: python scripts/prepare_yolo_dataset.py first")
        return
    
    # Validate YAML
    with open(data_path) as f:
        ds = yaml.safe_load(f)
    print(f"  Classes: {ds.get('names', {})}")
    print(f"  Num classes: {ds.get('nc', 'unknown')}")
    
    # Load model
    model = YOLO(args.model)
    
    # Train
    results = model.train(
        data=str(data_path),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        project=args.project,
        name=args.name,
        device=args.device,
        workers=args.workers,
        # Augmentation for robustness
        hsv_h=0.02,           # Slight hue shift
        hsv_s=0.3,            # Saturation
        hsv_v=0.3,            # Value (brightness)
        degrees=10.0,         # Rotation
        translate=0.1,        # Translation
        scale=0.2,            # Scale
        shear=2.0,            # Shear
        perspective=0.0,      # Perspective
        flipud=0.1,           # Vertical flip
        fliplr=0.5,           # Horizontal flip
        mosaic=1.0,           # Mosaic augmentation
        mixup=0.1,            # Mixup
        copy_paste=0.1,       # Copy-paste (for segmentation)
        # Optimization
        lr0=0.01,             # Initial LR
        lrf=0.01,             # Final LR factor
        momentum=0.937,
        weight_decay=0.0005,
        # Save best, resume support
        save=True,
        save_period=10,       # Checkpoint every 10 epochs
        pretrained=True,
        # Logging
        verbose=True,
    )
    
    print(f"\n{'=' * 60}")
    print(f"Training complete!")
    print(f"Best model: {results.best}")
    print(f"Results saved to: {args.project}/{args.name}")
    print(f"{'=' * 60}")
    
    # Export to ONNX and TensorRT for deployment
    if args.export:
        print("\n--- Exporting models ---")
        best_path = Path(results.best)
        best_model = YOLO(str(best_path))
        
        # ONNX
        print("Exporting to ONNX...")
        best_model.export(format="onnx", imgsz=args.imgsz)
        
        # TensorRT (requires TensorRT + GPU)
        if args.device != "cpu":
            try:
                print("Exporting to TensorRT...")
                best_model.export(format="engine", imgsz=args.imgsz, half=True)
            except Exception as e:
                print(f"TensorRT export failed (normal if not installed): {e}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Train YOLO segmentation for O-Ring detection")
    parser.add_argument("--model", default="yolo11s-seg.pt",
                        help="Model checkpoint (yolo11n-seg, yolo11s-seg, yolo11m-seg, etc.)")
    parser.add_argument("--data", default="data/processed/dataset.yaml",
                        help="Path to dataset.yaml")
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--device", default="0", help="Device: 0, 1, ... or 'cpu'")
    parser.add_argument("--workers", type=int, default=8, help="DataLoader workers")
    parser.add_argument("--project", default="models/runs", help="Project directory")
    parser.add_argument("--name", default="oring-seg", help="Run name")
    parser.add_argument("--export", action="store_true", default=True,
                        help="Export to ONNX/TensorRT after training")
    args = parser.parse_args()
    
    train(args)


if __name__ == "__main__":
    main()
