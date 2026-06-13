# O-Ring Detection Pipeline

Synthetic data generation + YOLO instance segmentation + ellipse post-processing for camera-based group O-Ring detection under variable lighting and overlapping conditions.

```
Pipeline Overview:

┌─────────────────┐     ┌──────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│ Blender Synth   │────▶│ YOLO Dataset Prep  │────▶│ YOLO Seg Train   │────▶│ Inference +     │
│ (Domain Random) │     │ (Mask → Polygons)  │     │ (YOLO11-seg)     │     │ Ellipse Fit     │
└─────────────────┘     └──────────────────┘     └──────────────────┘     └─────────────────┘
```

## Project Structure

```
oring-detection-pipeline/
├── blender/
│   └── generate_synthetic_data.py    # Blender Python script
├── data/
│   ├── raw/                          # Blender output (images + masks + json)
│   └── processed/                    # YOLO-format dataset
│       ├── dataset.yaml
│       ├── images/train/, images/val/
│       └── labels/train/, labels/val/
├── models/
│   └── runs/                         # Training outputs (weights, logs)
├── scripts/
│   ├── prepare_yolo_dataset.py       # Convert masks → YOLO segmentation labels
│   └── train_yolo.py                 # Launch training
├── inference/
│   └── infer.py                      # Inference + ellipse post-processing
└── README.md
```

---

## Prerequisites

### 1. Blender (for synthetic data)
- Download: https://www.blender.org/download/
- Version: 3.6+ (tested on 4.x)
- Can run headless: `blender --background --python blender/generate_synthetic_data.py`

### 2. Python Environment (for training & inference)

```bash
# Create environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install ultralytics opencv-python-headless numpy scikit-learn pyyaml

# Optional: TensorRT for deployment (requires NVIDIA GPU + TensorRT)
# pip install tensorrt
```

---

## Usage

### Step 1: Generate Synthetic Data (Blender)

Edit `blender/generate_synthetic_data.py` to configure:
```python
OUTPUT_DIR = "/output/oring-detection-pipeline/data/raw"
NUM_SCENES = 500              # How many scenes
RINGS_PER_SCENE_MIN = 3
RINGS_PER_SCENE_MAX = 30      # More rings = more overlap
RING_MAJOR_RADIUS = 0.05      # Your actual ring size in meters
RING_MINOR_RADIUS = 0.003     # Ring thickness
```

Run:
```bash
blender --background --python blender/generate_synthetic_data.py
```

Or inside Blender GUI: **Scripting tab** → Open script → **Run Script**.

**Outputs per scene:**
- `scene_XXXXX.png` — RGB image
- `scene_XXXXX_mask.png` — Grayscale instance mask (each ring = unique ID)
- `scene_XXXXX.json` — Ring parameters (location, size, rotation)

**Generation time:** ~5-30 seconds/scene depending on GPU. 500 scenes ≈ 1-4 hours.

---

### Step 2: Prepare YOLO Dataset

Convert Blender masks to YOLO segmentation format:

```bash
python scripts/prepare_yolo_dataset.py \
    --raw data/raw \
    --output data/processed \
    --split 0.8 \
    --seed 42
```

**What it does:**
- Parses grayscale instance masks
- Extracts contours → polygon approximation
- Normalizes to YOLO format: `class_id x1 y1 x2 y2 ... xN yN`
- Splits into train/val (80/20 default)
- Generates `dataset.yaml`

---

### Step 3: Train YOLO Segmentation

```bash
python scripts/train_yolo.py \
    --model yolo11s-seg.pt \
    --data data/processed/dataset.yaml \
    --epochs 100 \
    --batch 16 \
    --imgsz 640 \
    --device 0
```

**Model choices:**
| Model | Speed | Accuracy | VRAM |
|-------|-------|----------|------|
| `yolo11n-seg.pt` | Fastest | Lower | ~2GB |
| `yolo11s-seg.pt` | Fast | Good | ~4GB |
| `yolo11m-seg.pt` | Medium | Better | ~8GB |
| `yolo11l-seg.pt` | Slow | Best | ~12GB |

**Auto-export:** After training, ONNX and TensorRT models are exported automatically.

**Resume training:**
```bash
yolo resume model=models/runs/oring-seg/weights/last.pt
```

---

### Step 4: Inference

#### Single Image
```bash
python inference/infer.py \
    --model models/runs/oring-seg/weights/best.pt \
    --input test_images/oring_group_01.jpg \
    --output inference/results \
    --conf 0.5
```

#### Batch Directory
```bash
python inference/infer.py \
    --model best.pt \
    --input test_images/ \
    --output inference/results \
    --conf 0.5
```

#### Webcam (Real-Time)
```bash
python inference/infer.py \
    --model best.pt \
    --input 0 \
    --output inference/results \
    --conf 0.5
```

**Output per image:**
- `*_vis.jpg` — Annotated image with ellipses + centers
- `*.json` — Full detection data (centers, axes, angles, circularity)
- `*.txt` — CSV summary

**Ellipse Post-Processing:**
- Filters detections by circularity (> 0.65) and eccentricity (< 2.0)
- Fits precise ellipse to each predicted mask
- Computes center point, major/minor axes, orientation angle

---

## Key Design Decisions

### Why Instance Segmentation over Detection?
- **Overlapping rings:** Bounding boxes overlap → can't pick individual rings
- **Masks → contours → ellipses:** Precise center for robot pick-and-place
- **Separation:** Instance masks naturally separate touching rings

### Why Synthetic Data?
- **No manual labeling:** 500 scenes × 15 rings avg = 7,500 annotations generated automatically
- **Domain randomization:** Lighting, backgrounds, camera angles, pile configurations
- **Controlled overlap:** Physics simulation in Blender creates realistic touching/stacked rings

### Variable Lighting Strategy
- **Training:** Heavy augmentation (brightness, contrast, hue, blur, noise)
- **Synthetic generation:** Random key/fill/ambient lights per scene
- **Runtime:** Model learns lighting-invariant features

### Performance Targets
- **YOLO11s-seg @ 640px:** ~5-10ms inference (100-200 FPS) on RTX 3060
- **Ellipse fitting:** ~1ms per detection
- **End-to-end:** Suitable for real-time conveyor/pick-and-place

---

## Fine-Tuning on Real Data

After synthetic pre-training, fine-tune on real images:

1. Capture 100-200 real images under varying lighting
2. Label with [Label Studio](https://labelstud.io/) or [CVAT](https://cvat.ai/)
   - Use **polygon** tool to trace ring contours
   - Export as YOLO segmentation format
3. Merge with synthetic data and train from synthetic checkpoint:

```bash
# Update dataset.yaml to include real images
# Then:
python scripts/train_yolo.py \
    --model models/runs/oring-seg/weights/best.pt \
    --data data/processed_real/dataset.yaml \
    --epochs 50 \
    --batch 16 \
    --device 0
```

---

## Calibration (Optional)

To convert pixel measurements to millimeters:

```python
# Add to inference pipeline
pixel_size_mm = known_ring_diameter_mm / detected_diameter_px
# Then:
real_major_mm = ellipse['major_axis'] * pixel_size_mm
real_minor_mm = ellipse['minor_axis'] * pixel_size_mm
```

Or use camera calibration (checkerboard) + known camera height for full 3D positioning.

---

## Troubleshooting

| Issue | Fix |
|-------|-----|
| Blender won't run headless | Use `--background` flag; ensure no display needed |
| Masks are all same color | Instance mask uses grayscale IDs; view with histogram stretch |
| No detections in inference | Lower `--conf` threshold; check model trained on correct class |
| False positives (non-rings) | Increase `MIN_CIRCULARITY` in `infer.py`; collect negative examples |
| Overlapping rings merge | Increase image resolution (`--imgsz 1024`); use larger model |
| Slow inference | Export to TensorRT (`best.engine`); use `yolo11n-seg` for speed |

---

## Next Steps

1. [ ] Run Blender synthetic generation
2. [ ] Prepare YOLO dataset
3. [ ] Train baseline model (yolo11s-seg)
4. [ ] Evaluate on synthetic validation set
5. [ ] Capture real images and fine-tune
6. [ ] Deploy TensorRT model to edge device (Jetson / NUC)
7. [ ] Integrate with robot pick-and-place via TCP/Modbus

---

## References

- [YOLO by Ultralytics](https://docs.ultralytics.com/)
- [YOLO Segmentation Training](https://docs.ultralytics.com/tasks/segment/)
- [Blender Python API](https://docs.blender.org/api/current/)
- [Label Studio](https://labelstud.io/)

---

## License

MIT — Free for commercial and research use.
