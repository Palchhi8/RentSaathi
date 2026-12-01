"""Full inspection comparison pipeline across all vehicle photo angles."""
import os
from typing import Any, Dict, List, Optional, Tuple
from app.vision.judge import judge_pair
from app.vision.highlight import highlight_diff


def compare_inspection(
    pairs: List[Tuple[str, str, str]],
    highlight_out_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Compare photo pairs across angles for a vehicle inspection.
    
    Args:
        pairs: List of (angle, before_path, after_path).
        highlight_out_dir: Optional directory to save highlighted difference images.
        
    Returns:
        {
            "overall_new_damage": bool,
            "overall_confidence": float,
            "angles": List[Dict[str, Any]],
            "raw": List[Dict[str, Any]],
        }
    """
    angles_result = []
    raw_results = []
    damage_confidences = []
    all_confidences = []

    for angle, before_path, after_path in pairs:
        # 1. Judge pair with LLM vision
        judge_res = judge_pair(before_path, after_path, angle)
        raw_results.append(judge_res)

        new_damage = judge_res.get("new_damage", False)
        confidence = float(judge_res.get("confidence", 0.0))
        all_confidences.append(confidence)
        if new_damage:
            damage_confidences.append(confidence)

        # 2. Compute highlight diff
        if highlight_out_dir:
            os.makedirs(highlight_out_dir, exist_ok=True)
            out_path = os.path.join(highlight_out_dir, f"highlight_{angle}.jpg")
        else:
            base, ext = os.path.splitext(after_path)
            out_path = f"{base}_highlight{ext}"

        box = None
        try:
            box = highlight_diff(before_path, after_path, out_path)
        except Exception:
            # If highlight fails due to image corruption or OpenCV error, keep box=None
            box = None

        angle_entry: Dict[str, Any] = {
            "angle": angle,
            "new_damage": new_damage,
            "description": judge_res.get("description", ""),
            "location": judge_res.get("location", ""),
            "confidence": confidence,
            "photo_quality_ok": judge_res.get("photo_quality_ok", True),
            "box": box,
            "highlight_path": out_path if os.path.exists(out_path) else None,
        }
        if judge_res.get("llm_error"):
            angle_entry["llm_error"] = True
            if "retry_count" in judge_res:
                angle_entry["retry_count"] = judge_res["retry_count"]
        angles_result.append(angle_entry)

    overall_new_damage = any(a["new_damage"] for a in angles_result)
    
    if overall_new_damage:
        # Confidence based on damage-detected angles
        overall_confidence = (
            sum(damage_confidences) / len(damage_confidences)
            if damage_confidences
            else 0.0
        )
    else:
        # Confidence based on all non-damage checks
        overall_confidence = (
            sum(all_confidences) / len(all_confidences)
            if all_confidences
            else 1.0
        )

    return {
        "overall_new_damage": overall_new_damage,
        "overall_confidence": round(overall_confidence, 2),
        "angles": angles_result,
        "raw": raw_results,
    }
