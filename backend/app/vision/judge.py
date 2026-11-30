"""Damage referee module using LLM vision."""
import json
import re
from typing import Any, Dict, Optional
from PIL import Image
from app.config import settings


REFEREE_PROMPT = (
    "You are comparing two photos of the same vehicle taken at pickup and return. "
    "Report only NEW physical damage (scratches, dents, cracks, missing parts). "
    "Ignore lighting, shadows, dirt, reflections and camera angle differences. "
    "If unsure, say no new damage and explain. "
    "Output must be strictly valid JSON with this exact schema: "
    '{"new_damage": bool, "description": str, "location": str, "confidence": float, "photo_quality_ok": bool}'
)


def _strip_markdown_fences(text: str) -> str:
    """Strip markdown code block fences and whitespace from response."""
    text = text.strip()
    # Check if text is enclosed in ```...``` or ```json...```
    match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return text


def _parse_referee_json(raw_text: str) -> Optional[Dict[str, Any]]:
    """Parse JSON defensively, normalizing required fields."""
    cleaned = _strip_markdown_fences(raw_text)
    try:
        data = json.loads(cleaned)
    except Exception:
        # Try finding the first {...} block in case of surrounding text
        match = re.search(r"\{[\s\S]*\}", cleaned)
        if match:
            try:
                data = json.loads(match.group(0))
            except Exception:
                return None
        else:
            return None

    if not isinstance(data, dict):
        return None

    # Defensive type conversions and validations
    new_damage = bool(data.get("new_damage", False))
    description = str(data.get("description", "") or "")
    location = str(data.get("location", "") or "")
    
    try:
        confidence = float(data.get("confidence", 0.0))
        confidence = max(0.0, min(1.0, confidence))
    except (ValueError, TypeError):
        confidence = 0.0

    photo_quality_ok = bool(data.get("photo_quality_ok", True))

    return {
        "new_damage": new_damage,
        "description": description,
        "location": location,
        "confidence": confidence,
        "photo_quality_ok": photo_quality_ok,
    }


def _call_gemini_vision(before_path: str, after_path: str, angle: str, prompt: str) -> str:
    """Call Google Gemini vision API."""
    # Attempt using google-genai (new SDK)
    try:
        from google import genai
        client = genai.Client(api_key=settings.llm_api_key)
        img_before = Image.open(before_path)
        img_after = Image.open(after_path)
        contents = [
            prompt,
            f"Vehicle Angle: {angle}",
            "Image 1 (Pickup / Before):",
            img_before,
            "Image 2 (Return / After):",
            img_after,
        ]
        response = client.models.generate_content(
            model=settings.llm_model or "gemini-2.5-flash",
            contents=contents,
        )
        return response.text or ""
    except ImportError:
        # Fallback to google-generativeai
        import google.generativeai as gai
        gai.configure(api_key=settings.llm_api_key)
        model = gai.GenerativeModel(settings.llm_model or "gemini-1.5-flash")
        img_before = Image.open(before_path)
        img_after = Image.open(after_path)
        response = model.generate_content(
            [prompt, f"Vehicle Angle: {angle}", "Pickup / Before:", img_before, "Return / After:", img_after]
        )
        return response.text or ""


def judge_pair(before_path: str, after_path: str, angle: str) -> Dict[str, Any]:
    """
    Compare two photos of the vehicle at pickup and return.
    Reports new physical damage with defensive parsing and retry logic.
    """
    api_key = settings.llm_api_key
    if not api_key:
        return {
            "new_damage": False,
            "description": "LLM API key not configured",
            "location": "",
            "confidence": 0.0,
            "photo_quality_ok": False,
        }

    raw_response = ""
    # First attempt
    try:
        raw_response = _call_gemini_vision(before_path, after_path, angle, REFEREE_PROMPT)
        parsed = _parse_referee_json(raw_response)
        if parsed is not None:
            return parsed
    except Exception as e:
        raw_response = f"LLM call exception: {str(e)}"

    # Retry once on bad JSON or failure
    retry_prompt = (
        f"{REFEREE_PROMPT}\n"
        "IMPORTANT: Your previous response was not valid JSON. "
        "Output ONLY the raw JSON object and nothing else."
    )
    try:
        retry_response = _call_gemini_vision(before_path, after_path, angle, retry_prompt)
        parsed = _parse_referee_json(retry_response)
        if parsed is not None:
            return parsed
    except Exception as e:
        retry_response = f"Retry exception: {str(e)}"

    # Fallback to new_damage=false with error note
    return {
        "new_damage": False,
        "description": f"Failed to parse referee response (raw: {raw_response[:200]!r})",
        "location": "",
        "confidence": 0.0,
        "photo_quality_ok": False,
    }
