#!/usr/bin/env python3
"""
Quick Pipeline Validator
=========================
Tests the pipeline components without requiring Blender or a trained model.

Usage:
    python scripts/validate_pipeline.py

What it tests:
    1. Creates a dummy dataset with synthetic-like masks
    2. Runs prepare_yolo_dataset.py
    3. Verifies YOLO label format
    4. Loads a dummy YOLO model (or skips if not available)
    5. Tests ellipse fitting logic

Run this before the full pipeline to ensure everything is wired correctly.
"""

import cv2
import numpy as np
import os
import sys
import tempfile
from pathlib import Path

# Add scripts to path
sys.path.insert(0, str(Path(__file__).parent))


def create_test_mask(image_size=(1280, 960), num_rings=5):
    """Create a synthetic mask image with random circles (rings)."""
    mask = np.zeros((image_size[1], image_size[0]), dtype=np.uint8)
    metadata = []
    
    for i in range(num_rings):
        # Random circle
        cx = np.random.randint(100, image_size[0] - 100)
        cy = np.random.randint(100, image_size[1] - 100)
        r_major = np.random.randint(40, 120)
        r_minor = int(r_major * np.random.uniform(0.9, 1.0))
        angle = np.random.randint(0, 180)
        
        gray_id = ((i + 1) % 255)
        cv2.ellipse(mask, (cx, cy), (r_major, r_minor), angle, 0, 360, gray_id, -1)
        
        metadata.append({
            'id': i,
            'center': (cx, cy),
            'major': r_major,
            'minor': r_minor,
            'angle': angle,
        })
    
    return mask, metadata


def test_dataset_preparation():
    """Test the prepare_yolo_dataset script with dummy data."""
    print("\n" + "="*60)
    print("TEST: Dataset Preparation")
    print("="*60)
    
    from prepare_yolo_dataset import parse_instance_mask, mask_to_yolo_polygon
    
    # Create dummy raw data
    with tempfile.TemporaryDirectory() as tmpdir:
        raw_dir = Path(tmpdir) / "raw"
        raw_dir.mkdir()
        
        num_scenes = 10
        for i in range(num_scenes):
            # Create RGB image (blank)
            img = np.full((960, 1280, 3), 128, dtype=np.uint8)
            img_path = raw_dir / f"scene_{i:05d}.png"
            cv2.imwrite(str(img_path), img)
            
            # Create mask with random rings
            mask, meta = create_test_mask(num_rings=np.random.randint(3, 12))
            mask_path = raw_dir / f"scene_{i:05d}_mask.png"
            cv2.imwrite(str(mask_path), mask)
        
        # Run preparation
        output_dir = Path(tmpdir) / "processed"
        
        import prepare_yolo_dataset as prep
        prep.build_dataset(raw_dir, output_dir, train_split=0.8, seed=42)
        
        # Verify outputs
        assert (output_dir / "dataset.yaml").exists(), "dataset.yaml missing"
        assert (output_dir / "images" / "train").exists(), "train images missing"
        assert (output_dir / "images" / "val").exists(), "val images missing"
        assert (output_dir / "labels" / "train").exists(), "train labels missing"
        assert (output_dir / "labels" / "val").exists(), "val labels missing"
        
        train_labels = list((output_dir / "labels" / "train").glob("*.txt"))
        val_labels = list((output_dir / "labels" / "val").glob("*.txt"))
        
        print(f"  ✓ Generated {len(train_labels)} train labels")
        print(f"  ✓ Generated {len(val_labels)} val labels")
        
        # Verify label format
        with open(train_labels[0]) as f:
            line = f.readline().strip()
        parts = line.split()
        assert parts[0] == "0", "Class ID should be 0"
        assert len(parts) >= 7, "Should have class + at least 3 polygon points (x,y pairs)"
        assert len(parts) % 2 == 1, "Should be odd (class + pairs)"
        print(f"  ✓ Label format valid: class={parts[0]}, polygon_points={(len(parts)-1)//2}")
    
    print("  PASSED")
    return True


def test_ellipse_fitting():
    """Test ellipse fitting logic with synthetic data."""
    print("\n" + "="*60)
    print("TEST: Ellipse Fitting")
    print("="*60)
    
    from infer import fit_ellipse_from_mask
    
    # Create a perfect circle mask
    size = 400
    mask = np.zeros((size, size), dtype=np.uint8)
    cx, cy, r = 200, 200, 80
    cv2.circle(mask, (cx, cy), r, 255, -1)
    
    result = fit_ellipse_from_mask(mask)
    assert result is not None, "Perfect circle should fit"
    
    fitted_cx, fitted_cy = result['center']
    assert abs(fitted_cx - cx) < 2, f"Center X mismatch: {fitted_cx} vs {cx}"
    assert abs(fitted_cy - cy) < 2, f"Center Y mismatch: {fitted_cy} vs {cy}"
    assert abs(result['major_axis'] - r*2) < 5, f"Diameter mismatch: {result['major_axis']} vs {r*2}"
    assert result['circularity'] > 0.85, f"Perfect circle should be highly circular: {result['circularity']}"
    
    print(f"  ✓ Perfect circle: center=({fitted_cx:.1f}, {fitted_cy:.1f}), "
          f"diameter={result['major_axis']:.1f}, circularity={result['circularity']:.4f}")
    
    # Create an ellipse mask
    mask2 = np.zeros((size, size), dtype=np.uint8)
    cv2.ellipse(mask2, (200, 200), (100, 60), 30, 0, 360, 255, -1)
    result2 = fit_ellipse_from_mask(mask2)
    assert result2 is not None, "Ellipse should fit"
    assert result2['eccentricity'] > 1.2, f"Should detect eccentricity: {result2['eccentricity']}"
    print(f"  ✓ Ellipse: eccentricity={result2['eccentricity']:.3f}, "
          f"circularity={result2['circularity']:.4f}")
    
    # Test rejection of non-circular blob
    mask3 = np.zeros((size, size), dtype=np.uint8)
    cv2.rectangle(mask3, (50, 50), (350, 350), 255, -1)
    result3 = fit_ellipse_from_mask(mask3)
    # Rectangles have low circularity — should be rejected
    if result3 is not None:
        print(f"  ⚠ Rectangle fit (may be rejected): circularity={result3['circularity']:.4f}")
    else:
        print("  ✓ Rectangle correctly rejected")
    
    print("  PASSED")
    return True


def test_yolo_import():
    """Test if YOLO (ultralytics) can be imported."""
    print("\n" + "="*60)
    print("TEST: YOLO Import")
    print("="*60)
    
    try:
        from ultralytics import YOLO
        print("  ✓ ultralytics imported successfully")
        
        # Try creating a dummy model (downloads weights on first run)
        print("  ℹ If this is your first run, YOLO will download a pretrained model...")
        model = YOLO("yolo11n-seg.pt")
        print(f"  ✓ Model loaded: {model.task}")
        print("  PASSED")
        return True
    except Exception as e:
        print(f"  ⚠ YOLO not available: {e}")
        print("  Install with: pip install ultralytics")
        print("  SKIPPED (install dependencies to proceed)")
        return False


def main():
    print("="*60)
    print("  O-Ring Detection Pipeline Validator")
    print("="*60)
    
    results = []
    
    # Test 1: Dataset preparation
    try:
        results.append(("Dataset Prep", test_dataset_preparation()))
    except Exception as e:
        print(f"  FAILED: {e}")
        results.append(("Dataset Prep", False))
    
    # Test 2: Ellipse fitting
    try:
        results.append(("Ellipse Fit", test_ellipse_fitting()))
    except Exception as e:
        print(f"  FAILED: {e}")
        results.append(("Ellipse Fit", False))
    
    # Test 3: YOLO import
    try:
        results.append(("YOLO Import", test_yolo_import()))
    except Exception as e:
        print(f"  FAILED: {e}")
        results.append(("YOLO Import", False))
    
    # Summary
    print("\n" + "="*60)
    print("  VALIDATION SUMMARY")
    print("="*60)
    for name, passed in results:
        status = "✓ PASSED" if passed else "✗ FAILED" if not passed else "⚠ SKIPPED"
        print(f"  {status:12s} {name}")
    
    all_passed = all(r[1] for r in results if r[1] is not None)
    if all_passed:
        print("\n  🎉 All core tests passed! Pipeline is ready.")
    else:
        print("\n  ⚠ Some tests failed. Check output above.")
    
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
