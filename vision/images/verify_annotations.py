"""
Verify annotations from NDJSON file by visualizing them on images.

Usage:
    python3 verify_annotations.py

Controls:
    A/D or LEFT/RIGHT : Previous/Next image
    S                 : Save current view
    Q/ESC             : Quit
"""

import cv2
import numpy as np
import json
import os
from pathlib import Path

# Class names and colors from the NDJSON
CLASS_NAMES = {
    0: "red_zone",
    1: "green_zone",
    2: "blue_boundary",
    3: "yellow_zone",
    4: "robot",
    5: "red_can",
    6: "green_can",
    7: "yellow_can",
}

CLASS_COLORS = {
    0: (0, 0, 200),      # red_zone - dark red
    1: (0, 200, 0),      # green_zone - dark green
    2: (200, 100, 0),    # blue_boundary - blue
    3: (0, 200, 200),    # yellow_zone - dark yellow
    4: (255, 0, 255),    # robot - magenta
    5: (0, 0, 255),      # red_can - red
    6: (0, 255, 0),      # green_can - green
    7: (0, 255, 255),    # yellow_can - yellow
}


def load_annotations(ndjson_path):
    """Load annotations from NDJSON file."""
    annotations = {}
    class_names = CLASS_NAMES.copy()

    with open(ndjson_path, 'r') as f:
        for line in f:
            data = json.loads(line.strip())

            # First line is dataset metadata
            if data.get('type') == 'dataset':
                if 'class_names' in data:
                    class_names = {int(k): v for k, v in data['class_names'].items()}
                continue

            # Image annotations
            if data.get('type') == 'image':
                filename = data.get('file', '')
                width = data.get('width', 640)
                height = data.get('height', 480)
                boxes = data.get('annotations', {}).get('boxes', [])

                annotations[filename] = {
                    'width': width,
                    'height': height,
                    'boxes': boxes,  # Each box: [class_id, cx, cy, w, h] normalized
                }

    return annotations, class_names


def draw_annotations(img, boxes, class_names):
    """Draw bounding boxes on image."""
    h, w = img.shape[:2]
    out = img.copy()

    for box in boxes:
        class_id = int(box[0])
        cx, cy, bw, bh = box[1], box[2], box[3], box[4]

        # Convert normalized to pixel coordinates
        x1 = int((cx - bw/2) * w)
        y1 = int((cy - bh/2) * h)
        x2 = int((cx + bw/2) * w)
        y2 = int((cy + bh/2) * h)

        color = CLASS_COLORS.get(class_id, (128, 128, 128))
        name = class_names.get(class_id, f"class_{class_id}")

        # Draw box
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

        # Draw label
        label = f"{name}"
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (x1, y1 - lh - 4), (x1 + lw + 2, y1), color, -1)
        cv2.putText(out, label, (x1 + 1, y1 - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    return out


def main():
    base_dir = Path(__file__).parent
    ndjson_path = base_dir / "images_annotation.ndjson"
    images_dir = base_dir / "images"

    print(f"Loading annotations from: {ndjson_path}")
    annotations, class_names = load_annotations(ndjson_path)
    print(f"Found {len(annotations)} annotated images")
    print(f"Classes: {class_names}")

    # Get list of annotated files
    files = sorted(annotations.keys())

    if not files:
        print("No annotations found!")
        return

    # Build image lookup table (search all subdirs recursively)
    print("Building image index...")
    image_lookup = {}
    for img_path in images_dir.rglob("*.png"):
        image_lookup[img_path.name] = img_path
    for img_path in images_dir.rglob("*.jpg"):
        image_lookup[img_path.name] = img_path
    print(f"Found {len(image_lookup)} images in subdirectories")

    def find_image(filename):
        # Direct lookup
        if filename in image_lookup:
            return image_lookup[filename]
        # Try different extension
        base = Path(filename).stem
        for ext in ['.png', '.jpg', '.jpeg']:
            if base + ext in image_lookup:
                return image_lookup[base + ext]
        return None

    current_idx = 0
    window_name = "Annotation Verifier - A/D to navigate, Q to quit"
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)

    # Stats
    missing_images = []

    while True:
        filename = files[current_idx]
        ann = annotations[filename]

        # Find image
        img_path = find_image(filename)

        if img_path is None:
            missing_images.append(filename)
            img = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(img, f"IMAGE NOT FOUND: {filename}", (20, 240),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        else:
            img = cv2.imread(str(img_path))
            if img is None:
                img = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(img, f"CANNOT READ: {filename}", (20, 240),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        # Draw annotations
        display = draw_annotations(img, ann['boxes'], class_names)

        # Draw UI
        h, w = display.shape[:2]

        # Top bar
        info = f"[{current_idx + 1}/{len(files)}] {filename} | Boxes: {len(ann['boxes'])}"
        cv2.rectangle(display, (0, 0), (w, 28), (40, 40, 40), -1)
        cv2.putText(display, info, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

        # Bottom bar - class legend
        y_pos = h - 8
        x_pos = 5
        for class_id, name in sorted(class_names.items()):
            color = CLASS_COLORS.get(class_id, (128, 128, 128))
            short_name = name.replace('_', '').replace('zone', 'z').replace('can', 'c').replace('boundary', 'b')[:6]
            text = f"{class_id}:{short_name}"
            cv2.putText(display, text, (x_pos, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
            x_pos += 70

        cv2.imshow(window_name, display)

        key = cv2.waitKey(0) & 0xFF

        if key == ord('q') or key == 27:
            break
        elif key == ord('a') or key == 81:  # A or LEFT
            current_idx = (current_idx - 1) % len(files)
        elif key == ord('d') or key == 83:  # D or RIGHT
            current_idx = (current_idx + 1) % len(files)
        elif key == ord('s'):
            save_path = f"verify_{current_idx:04d}.png"
            cv2.imwrite(save_path, display)
            print(f"Saved: {save_path}")

    cv2.destroyAllWindows()

    # Print summary
    if missing_images:
        print(f"\n{len(missing_images)} images not found:")
        for f in missing_images[:10]:
            print(f"  - {f}")
        if len(missing_images) > 10:
            print(f"  ... and {len(missing_images) - 10} more")


if __name__ == "__main__":
    main()
