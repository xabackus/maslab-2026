# ML Can Detection for MASLAB - Complete Guide

This guide walks you through training a custom YOLOv8 model to detect your mini Pringles cans.

## Overview

```
Your Pi (capture) ──WiFi──► Your MacBook (inference)
                   ◄──────  JSON detections
```

**Timeline estimate:**
- Data collection: 30-60 min
- Labeling in Roboflow: 1-2 hours  
- Training on Colab: 30-60 min
- Testing: 30 min

---

## Step 1: Collect Training Images (on Pi)

Run the collection script:
```bash
python collect_training_data.py
```

**Goal: 150-300 images** with variety:
- [ ] Different distances (0.2m to 2m)
- [ ] Different angles (front, side, above)
- [ ] Single cans, multiple cans
- [ ] All three colors (red, green, yellow)
- [ ] Empty frames (no cans) - about 10-20 images
- [ ] "Hard negatives" - red/green/yellow objects that AREN'T cans
- [ ] Various backgrounds from competition area
- [ ] Different lighting if possible

Transfer images to your laptop:
```bash
# From your laptop
scp -r pi@<pi-ip>:~/training_images ./training_images
```

---

## Step 2: Label Images in Roboflow

1. Go to https://roboflow.com and create a free account

2. Create new project:
   - Project name: "maslab-cans"
   - Project type: **Object Detection**
   - License: Private

3. Upload your images:
   - Drag and drop the `training_images` folder
   - Wait for upload to complete

4. Label each image:
   - Click an image to open labeling interface
   - Draw bounding box around each can
   - Assign class: `red`, `green`, or `yellow`
   - Press Enter or click Save, move to next image
   - **Tip:** Use keyboard shortcuts (1, 2, 3 for classes)

5. Generate dataset:
   - Click "Generate" in sidebar
   - Split: 70% train, 20% valid, 10% test (default is fine)
   - Preprocessing: Auto-Orient, Resize to 640x640
   - Augmentations (optional for v1, can add later):
     - Brightness: ±15%
     - Blur: up to 1px
   - Click "Generate"

6. Export for YOLOv8:
   - Click "Export Dataset"
   - Format: **YOLOv8**
   - Click "Show download code"
   - Copy the code snippet (you'll need it for Colab)

---

## Step 3: Train on Google Colab

1. Go to https://colab.research.google.com

2. Create new notebook

3. Copy and run these cells:

### Cell 1: Setup
```python
# Install dependencies
!pip install ultralytics roboflow

# Check GPU
!nvidia-smi
```

### Cell 2: Download Dataset
```python
# Paste your Roboflow export code here
# It will look something like:

from roboflow import Roboflow
rf = Roboflow(api_key="YOUR_API_KEY")
project = rf.workspace("your-workspace").project("maslab-cans")
version = project.version(1)
dataset = version.download("yolov8")
```

### Cell 3: Train Model
```python
from ultralytics import YOLO

# Load pretrained YOLOv8s (small - good balance of speed/accuracy)
model = YOLO('yolov8s.pt')

# Train on your dataset
results = model.train(
    data=f"{dataset.location}/data.yaml",
    epochs=100,           # 100 is usually enough for small datasets
    imgsz=640,
    batch=16,
    patience=20,          # Early stopping if no improvement for 20 epochs
    device=0,             # Use GPU
    workers=2,
    project='can_detection',
    name='run1'
)
```

### Cell 4: Evaluate
```python
# Validate on test set
metrics = model.val()
print(f"mAP50: {metrics.box.map50:.3f}")
print(f"mAP50-95: {metrics.box.map:.3f}")

# View training curves (in Colab's file browser, check can_detection/run1/)
```

### Cell 5: Test on sample images
```python
# Test on a few images
import glob
from IPython.display import Image, display

test_images = glob.glob(f"{dataset.location}/test/images/*.jpg")[:5]
results = model.predict(test_images, save=True, conf=0.5)

# Display results
for img_path in glob.glob("runs/detect/predict/*.jpg")[:5]:
    display(Image(filename=img_path, width=400))
```

### Cell 6: Download trained weights
```python
# The best weights are saved automatically
from google.colab import files
files.download('can_detection/run1/weights/best.pt')
```

---

## Step 4: Setup MacBook Server

1. Install dependencies:
```bash
pip install ultralytics flask numpy opencv-python
```

2. Move `best.pt` to a known location:
```bash
mkdir -p ~/maslab/models
mv ~/Downloads/best.pt ~/maslab/models/
```

3. Copy `detection_server.py` to your laptop

4. Run the server:
```bash
python detection_server.py --weights ~/maslab/models/best.pt --port 5000
```

5. Note your laptop's IP address:
```bash
# On Mac:
ipconfig getifaddr en0    # For WiFi
# or
ipconfig getifaddr en1    # For Ethernet
```

---

## Step 5: Setup Pi Client

1. Copy `remote_detection.py` to your Pi

2. Edit the SERVER_URL at the top of the file:
```python
SERVER_URL = "http://YOUR_LAPTOP_IP:5000"
```

3. Test it:
```bash
python remote_detection.py
```

You should see live detection with bounding boxes!

---

## Step 6: Integrate with Your Robot

Replace imports in your existing code:
```python
# Old (local HSV detection):
# from can_detection import find_cans, find_closest_can

# New (remote ML detection):
from remote_detection import find_cans, find_closest_can
```

The API is identical, so your `find_and_approach.py` should work without changes!

---

## Troubleshooting

### Server not responding
- Check laptop firewall allows port 5000
- Verify IP address is correct
- Test with: `curl http://LAPTOP_IP:5000/health`

### Low FPS
- Check WiFi signal strength
- Try Ethernet if possible (lower latency)
- Reduce JPEG_QUALITY in remote_detection.py

### Poor detection accuracy
- Add more training images
- Check for labeling errors
- Try more epochs
- Add augmentations in Roboflow

### Model confuses colors
- Make sure you have balanced classes (similar number of each color)
- Add more varied lighting in training data

---

## Quick Reference

**On Mac (laptop):**
```bash
python detection_server.py --weights best.pt
```

**On Pi:**
```bash
python remote_detection.py  # For testing
# Or just use find_closest_can() in your robot code
```

**Useful endpoints:**
- `GET http://laptop:5000/health` - Check server status
- `GET http://laptop:5000/stats` - See inference performance
