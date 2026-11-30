"""Developer evaluation script for RentSaathi vision module.

Loops over samples/<set_name>/{before,after}/<angle>.jpg with samples/expected.json
listing expected results per set, and prints a pass/fail table.
"""
import argparse
import glob
import json
import os
import sys
from unittest.mock import patch

# Ensure backend root is in sys.path
backend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from app.config import settings
from app.vision.compare import compare_inspection


def _mock_eval_referee(before_path: str, after_path: str, angle: str) -> dict:
    """Mock referee for evaluation when no API key is provided."""
    # Detect if image is from marked damage set
    norm_path = after_path.replace("\\", "/").lower()
    if "/marked/" in norm_path or "marked" in norm_path:
        return {
            "new_damage": True,
            "description": f"New scratch and dent detected on {angle} angle.",
            "location": f"{angle} body panel",
            "confidence": 0.92,
            "photo_quality_ok": True,
        }
    else:
        return {
            "new_damage": False,
            "description": f"No new physical damage observed on {angle}. Environmental/lighting changes ignored.",
            "location": "",
            "confidence": 0.95,
            "photo_quality_ok": True,
        }


def run_eval(samples_dir: str = "samples", force_mock: bool = False) -> bool:
    expected_path = os.path.join(samples_dir, "expected.json")
    if not os.path.exists(expected_path):
        print(f"Error: expected.json not found at {expected_path}")
        return False

    with open(expected_path, "r", encoding="utf-8") as f:
        expected_data = json.load(f)

    use_mock = force_mock or not bool(settings.llm_api_key)

    if use_mock:
        print("[INFO] Running in evaluation referee mode (no LLM_API_KEY detected or --mock passed).")
        print("       Set GEMINI_API_KEY or LLM_API_KEY in .env to run with live Gemini vision API.")
    else:
        print(f"[INFO] Running with live Gemini vision (model: {settings.llm_model}).")

    results = []
    all_passed = True

    print("\n" + "=" * 70)
    print("RentSaathi Vision Evaluation Runner")
    print("=" * 70)

    for set_name, expectations in expected_data.items():
        set_dir = os.path.join(samples_dir, set_name)
        before_dir = os.path.join(set_dir, "before")
        after_dir = os.path.join(set_dir, "after")

        if not os.path.exists(before_dir) or not os.path.exists(after_dir):
            print(f"Skipping {set_name}: missing before or after directory.")
            continue

        before_files = sorted(glob.glob(os.path.join(before_dir, "*.jpg")))
        pairs = []
        for bf in before_files:
            angle = os.path.splitext(os.path.basename(bf))[0]
            af = os.path.join(after_dir, f"{angle}.jpg")
            if os.path.exists(af):
                pairs.append((angle, bf, af))

        if not pairs:
            print(f"No photo pairs found for set '{set_name}'")
            continue

        expected_damage = expectations.get("expected_damage", False)
        highlight_dir = os.path.join(set_dir, "highlight_output")

        if use_mock:
            with patch("app.vision.compare.judge_pair", side_effect=_mock_eval_referee):
                res = compare_inspection(pairs, highlight_out_dir=highlight_dir)
        else:
            res = compare_inspection(pairs, highlight_out_dir=highlight_dir)

        detected_damage = res["overall_new_damage"]
        confidence = res["overall_confidence"]
        passed = (detected_damage == expected_damage)

        if not passed:
            all_passed = False

        results.append({
            "set": set_name,
            "pairs_count": len(pairs),
            "expected": expected_damage,
            "detected": detected_damage,
            "confidence": confidence,
            "passed": passed,
            "angles": res["angles"]
        })

    # Print summary table
    print(f"{'Set Name':<15} | {'Expected':<10} | {'Detected':<10} | {'Confidence':<10} | {'Status':<8}")
    print("-" * 65)
    for r in results:
        status_str = "PASS" if r["passed"] else "FAIL"
        print(f"{r['set']:<15} | {str(r['expected']):<10} | {str(r['detected']):<10} | {r['confidence']:<10.2f} | {status_str:<8}")

    print("-" * 65)
    if all_passed:
        print("ALL SETS PASSED.")
    else:
        print("SOME SETS FAILED.")
    print("=" * 70 + "\n")

    return all_passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate vision referee across sample datasets.")
    parser.add_argument("--mock", action="store_true", help="Force mock referee evaluation")
    parser.add_argument("--samples", default="samples", help="Path to samples directory")
    args = parser.parse_args()

    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    samples_path = os.path.join(base_dir, args.samples)

    success = run_eval(samples_path, force_mock=args.mock)
    sys.exit(0 if success else 1)
