"""
Can Detection Server (runs on MacBook)
Receives frames from Pi, runs YOLOv8 inference, returns detections.

Usage:
    pip install ultralytics flask numpy opencv-python
    python detection_server.py

The server will load your trained model and listen for frames from the Pi.
"""

from flask import Flask, request, jsonify
import numpy as np
import cv2
from ultralytics import YOLO
import time
import argparse

app = Flask(__name__)

# Global model reference
model = None
inference_times = []


def load_model(weights_path):
    """Load YOLOv8 model."""
    global model
    print(f"Loading model from {weights_path}...")
    model = YOLO(weights_path)
    
    # Warm up the model with a dummy inference
    dummy = np.zeros((480, 640, 3), dtype=np.uint8)
    model.predict(dummy, verbose=False)
    print("Model loaded and warmed up!")


@app.route('/detect', methods=['POST'])
def detect():
    """
    Receive JPEG image, run detection, return results.
    
    Expects: POST with JPEG image data in body
    Returns: JSON with detections
    """
    global inference_times
    
    try:
        # Decode JPEG from request body
        img_array = np.frombuffer(request.data, dtype=np.uint8)
        frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        
        if frame is None:
            return jsonify({'error': 'Failed to decode image'}), 400
        
        # Run inference
        start_time = time.time()
        results = model.predict(frame, verbose=False, conf=0.5)[0]
        inference_time = time.time() - start_time
        
        # Track timing
        inference_times.append(inference_time)
        if len(inference_times) > 100:
            inference_times.pop(0)
        
        # Parse results
        detections = []
        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            cls_name = model.names[cls_id]
            
            detections.append({
                'class': cls_name,
                'confidence': round(conf, 3),
                'bbox': {
                    'x1': int(x1),
                    'y1': int(y1),
                    'x2': int(x2),
                    'y2': int(y2),
                    'cx': int((x1 + x2) / 2),
                    'cy': int((y1 + y2) / 2),
                    'width': int(x2 - x1),
                    'height': int(y2 - y1)
                }
            })
        
        # Sort by confidence (highest first)
        detections.sort(key=lambda d: d['confidence'], reverse=True)
        
        return jsonify({
            'detections': detections,
            'count': len(detections),
            'inference_ms': round(inference_time * 1000, 1)
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint."""
    avg_time = np.mean(inference_times) * 1000 if inference_times else 0
    return jsonify({
        'status': 'ok',
        'model_loaded': model is not None,
        'avg_inference_ms': round(avg_time, 1)
    })


@app.route('/stats', methods=['GET'])
def stats():
    """Get performance statistics."""
    if not inference_times:
        return jsonify({'message': 'No inferences yet'})
    
    return jsonify({
        'total_inferences': len(inference_times),
        'avg_ms': round(np.mean(inference_times) * 1000, 1),
        'min_ms': round(min(inference_times) * 1000, 1),
        'max_ms': round(max(inference_times) * 1000, 1),
        'fps': round(1.0 / np.mean(inference_times), 1)
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Can Detection Server')
    parser.add_argument('--weights', type=str, default='best.pt',
                       help='Path to YOLOv8 weights file')
    parser.add_argument('--port', type=int, default=5000,
                       help='Port to listen on')
    parser.add_argument('--host', type=str, default='0.0.0.0',
                       help='Host to bind to')
    args = parser.parse_args()
    
    load_model(args.weights)
    
    print(f"\n{'='*50}")
    print(f"Detection server running on http://{args.host}:{args.port}")
    print(f"Endpoints:")
    print(f"  POST /detect  - Send JPEG, get detections")
    print(f"  GET  /health  - Health check")
    print(f"  GET  /stats   - Performance stats")
    print(f"{'='*50}\n")
    
    app.run(host=args.host, port=args.port, threaded=True)
