 #!/usr/bin/env python3
"""
Calibrate approach ratios by testing drift at different move distances.

This script helps you find:
1. Optimal move_ratio (how much of distance to move per step)
2. Optimal max_move_per_step (maximum inches per move before drift becomes problematic)
3. Drift rate (inches of drift per inch traveled)

Usage:
    python3 calibrate_approach_ratios.py
"""
import cv2
import time
import numpy as np
from config import FRAME_WIDTH
from depth import RealSenseCamera
from yolo import YOLODetector
from motor import Motor
from utils import get_best_can, get_horizontal_distance, get_bottom_midpoint_pixel

class ApproachCalibrator:
    def __init__(self):
        self.cam = RealSenseCamera()
        self.yolo = YOLODetector()
        self.motor = Motor()
        self.cam.start()
        
    def measure_can_position(self):
        """Get can's horizontal position in frame."""
        img, dets, _ = self.cam.get_frames(), self.yolo.detect(self.cam.get_frames()[0], self.cam.get_depth_at_box), []
        if img is None:
            return None, None, None
        
        t = get_best_can(dets)
        if not t:
            return None, None, None
        
        # Get center pixel and measure distance
        px, py = t.center[0], t.center[1]
        depth_m = self.cam.get_depth(px, py)
        if depth_m <= 0:
            return None, None, None
        
        horiz_cm = get_horizontal_distance(depth_m * 100)
        horiz_in = horiz_cm / 2.54
        
        return t.center[0], horiz_in, t
    
    def test_move_distance(self, move_inches):
        """Test moving a specific distance and measure drift."""
        print(f"\n--- Testing {move_inches:.1f} inch move ---")
        
        # Initial measurement
        print("1. Measuring initial position...")
        x1, dist1, det1 = self.measure_can_position()
        if x1 is None:
            print("   ✗ No can detected")
            return None
        
        center_x = FRAME_WIDTH // 2
        offset1 = x1 - center_x
        print(f"   Can at x={x1}, distance={dist1:.1f}in, offset={offset1:.1f}px")
        
        # Move
        print(f"2. Moving {move_inches:.1f} inches forward...")
        actual_move = self.motor.move(move_inches)
        time.sleep(0.6)  # Settle
        
        # Final measurement
        print("3. Measuring final position...")
        x2, dist2, det2 = self.measure_can_position()
        if x2 is None:
            print("   ✗ Lost can after move")
            return None
        
        offset2 = x2 - center_x
        drift_px = offset2 - offset1  # Positive = drifted right, negative = drifted left
        drift_inches = drift_px * (dist2 / FRAME_WIDTH) * 0.1  # Rough estimate: 1px ≈ 0.1in at typical distance
        
        print(f"   Can at x={x2}, distance={dist2:.1f}in, offset={offset2:.1f}px")
        print(f"   Drift: {drift_px:.1f}px ({drift_inches:.2f}in estimated)")
        print(f"   Actual move: {actual_move:.2f}in")
        
        return {
            'move_inches': move_inches,
            'actual_move': actual_move,
            'drift_px': drift_px,
            'drift_inches': drift_inches,
            'dist_before': dist1,
            'dist_after': dist2,
            'offset_before': offset1,
            'offset_after': offset2
        }
    
    def run_calibration(self):
        """Run calibration tests at different move distances."""
        print("=" * 60)
        print("APPROACH RATIO CALIBRATION")
        print("=" * 60)
        print("\nThis will test drift at different move distances.")
        print("Place a can in front of the robot and ensure it's detected.")
        print("\nPress ENTER when ready...")
        input()
        
        # Test different move distances
        test_distances = [4, 6, 8, 10, 12, 15, 18, 20]  # inches
        results = []
        
        for dist in test_distances:
            result = self.test_move_distance(dist)
            if result:
                results.append(result)
            else:
                print(f"   Skipping {dist}in test due to error")
            
            if dist < test_distances[-1]:
                input(f"\nPress ENTER to continue to next test ({test_distances[test_distances.index(dist)+1]}in)...")
        
        if not results:
            print("\n✗ No successful tests. Check can detection.")
            return
        
        # Analyze results
        print("\n" + "=" * 60)
        print("CALIBRATION RESULTS")
        print("=" * 60)
        
        print("\nDrift vs Move Distance:")
        print(f"{'Move (in)':<10} {'Drift (px)':<12} {'Drift/Inch':<12}")
        print("-" * 35)
        
        drift_rates = []
        for r in results:
            drift_rate = abs(r['drift_px']) / r['actual_move'] if r['actual_move'] > 0 else 0
            drift_rates.append(drift_rate)
            print(f"{r['move_inches']:<10.1f} {r['drift_px']:<12.1f} {drift_rate:<12.2f}")
        
        avg_drift_rate = np.mean(drift_rates) if drift_rates else 0
        print(f"\nAverage drift rate: {avg_drift_rate:.2f} px per inch")
        
        # Find optimal max_move_per_step
        # Look for where drift becomes problematic (>50px drift)
        problematic_distances = [r['move_inches'] for r in results if abs(r['drift_px']) > 50]
        if problematic_distances:
            max_safe_move = min(problematic_distances) - 2  # 2 inch safety margin
        else:
            max_safe_move = max([r['move_inches'] for r in results]) if results else 8.0
        
        print(f"\nRecommended max_move_per_step: {max_safe_move:.1f} inches")
        print("   (Based on keeping drift < 50px)")
        
        # Recommend move ratios
        print(f"\nRecommended move_ratio:")
        print(f"   First iteration: 0.6-0.7 (conservative)")
        print(f"   Subsequent: 0.8-0.9 (more aggressive)")
        print(f"   (Adjust based on how many iterations you want)")
        
        # Save results
        import json
        with open('approach_calibration.json', 'w') as f:
            json.dump({
                'results': results,
                'avg_drift_rate_px_per_inch': avg_drift_rate,
                'recommended_max_move': max_safe_move,
                'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
            }, f, indent=2)
        
        print(f"\nResults saved to approach_calibration.json")
        print("=" * 60)
    
    def cleanup(self):
        self.motor.stop()
        self.cam.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    cal = ApproachCalibrator()
    try:
        cal.run_calibration()
    finally:
        cal.cleanup()

