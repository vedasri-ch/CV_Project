"""
Quick test script to validate solution.py works correctly.
Usage:
    python test_solution.py --image path/to/test.jpg
    python test_solution.py --image path/to/test.jpg --model_dir ./models
"""

import argparse
import json
import time
from solution import TrafficViolationDetector


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="Path to test image")
    parser.add_argument("--model_dir", default="./models")
    args = parser.parse_args()

    print(f"[TEST] Loading models from: {args.model_dir}")
    t0 = time.time()
    detector = TrafficViolationDetector(model_dir=args.model_dir)
    load_time = time.time() - t0
    print(f"[TEST] Models loaded in {load_time:.2f}s")

    print(f"[TEST] Running predict on: {args.image}")
    t1 = time.time()
    result = detector.predict(args.image)
    infer_time = time.time() - t1
    print(f"[TEST] Inference completed in {infer_time:.2f}s")

    print("\n--- OUTPUT ---")
    print(json.dumps(result, indent=2))

    violations = result.get("violations", [])
    print(f"\n[SUMMARY] {len(violations)} violation(s) detected")
    for i, v in enumerate(violations):
        print(f"  [{i+1}] Riders: {v['num_riders']}, "
              f"Helmet violations: {v['helmet_violations']}, "
              f"Plate: {v['license_plate']}")

    if infer_time > 5.0:
        print(f"\n[WARN] Inference took {infer_time:.2f}s (limit: 5s)")
    else:
        print(f"\n[OK] Inference within time limit ({infer_time:.2f}s < 5s)")


if __name__ == "__main__":
    main()
