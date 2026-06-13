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
    print(f"  Mode: {args.mode}")
    print(f"  Optimizer: {args.optimizer}")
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

    # Mode-specific overrides
    lr0 = args.lr0
    freeze = 0
    if args.mode == "finetune":
        lr0 = args.lr0 * 0.1  # Lower LR for fine-tuning
        freeze = args.freeze_epochs
        print(f"  [finetune] Lowered lr0 to {lr0}, freezing backbone for {freeze} epochs")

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
        shear=args.shear,     # Shear (configurable)
        perspective=0.0,      # Perspective
        flipud=0.1,           # Vertical flip
        fliplr=0.5,           # Horizontal flip
        mosaic=1.0,           # Mosaic augmentation
        mixup=0.1,            # Mixup
        copy_paste=0.1,       # Copy-paste (for segmentation)
        blur=0.1,             # Gaussian blur (sim-to-real robustness)
        gray=0.1,             # Grayscale conversion (sim-to-real robustness)
        # LR schedule
        cos_lr=True,          # Cosine annealing LR
        warmup_epochs=args.warmup_epochs,
        # Optimization
        lr0=lr0,              # Initial LR (mode-aware)
        lrf=0.01,             # Final LR factor
        momentum=0.937,
        weight_decay=0.0005,
        optimizer=args.optimizer,  # SGD or AdamW
        # Early stopping & checkpoints
        patience=args.patience,
        save=True,
        save_period=args.save_period,
        pretrained=True,
        # Domain adaptation (freeze backbone first N epochs)
        freeze=freeze,
        # Resume
        resume=args.resume,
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
        # Use existing model instance (already loaded) instead of reloading
        # ONNX
        print("Exporting to ONNX...")
        model.export(format="onnx", imgsz=args.imgsz)

        # TensorRT (requires TensorRT + GPU)
        if args.device != "cpu":
            try:
                print("Exporting to TensorRT...")
                trt_kwargs = {"format": "engine", "imgsz": args.imgsz, "half": True}
                if args.int8:
                    trt_kwargs["int8"] = True
                    print("  Using INT8 calibration (--int8)")
                model.export(**trt_kwargs)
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
    parser.add_argument("--export", action="store_true", default=False,
                        help="Export to ONNX/TensorRT after training")
    parser.add_argument("--shear", type=float, default=0.5, help="Shear augmentation")
    parser.add_argument("--patience", type=int, default=15, help="Early stopping patience")
    parser.add_argument("--save-period", type=int, default=5, help="Checkpoint frequency (epochs)")
    parser.add_argument("--warmup-epochs", type=int, default=5, help="Warmup epochs")
    parser.add_argument("--lr0", type=float, default=0.01, help="Initial learning rate")
    parser.add_argument("--resume", action="store_true", help="Resume training from last checkpoint")
    parser.add_argument("--mode", default="pretrain", choices=["pretrain", "finetune"],
                        help="Training mode: pretrain (synthetic, full LR) or finetune (real, frozen backbone, lower LR)")
    parser.add_argument("--freeze-epochs", type=int, default=10,
                        help="Freeze backbone for first N epochs in finetune mode")
    parser.add_argument("--optimizer", default="sgd", choices=["sgd", "adamw"],
                        help="Optimizer choice")
    parser.add_argument("--int8", action="store_true",
                        help="Enable INT8 calibration for TensorRT export")
    args = parser.parse_args()

    train(args)


if __name__ == "__main__":
    main()
